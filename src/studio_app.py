"""UTAScribe Studio v3.5.0 — Streamlined 2-Tab Local GPU Workbench.

Tab 1 (Studio): Drop Song -> Lyrics -> Run UTAScribe -> Listen in Browser (OpenUtau-Chiaki
    DiffSinger + Auto-Mix + Acoustic QA Diff) + Quiet Final Exports (.ustx, .ust, .svp).
Tab 2 (Tools): Standalone Auto-Mix (for external SynthV/OpenUTAU renders) + Optional
    Custom Pitch Style Variants & CVAE Trainer.
"""
from __future__ import annotations

import html
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import List, Optional, Tuple

import gradio as gr

from .audition_synth import render_audition_preview
from .config import (
    EXPRESSION_PRESETS,
    F0_BACKEND_PRESETS,
    LYRIC_ALIGNER_PRESETS,
    NOTE_EXTRACTOR_PRESETS,
    UTASCRIBE_VERSION,
    VOICE_RANGE_PRESETS,
    PipelineConfig,
)
from .gestalt_cvae import apply_pitch_style_to_ustx, train_gestalt_cvae
from .gestalt_ingestor import ingest_any_gestalt_folder
from .lrclib_fetch import search_lrclib_matches
from .openutau_cli import (
    DIFFSINGER_EN_PHONEMIZER,
    DIFFSINGER_PITCH_MODES,
    find_openutau_cli,
    list_openutau_singers,
    render_ustx_with_openutau_cli,
    run_acoustic_qa_diff,
)
from .pipeline import run_pipeline
from .stage4_svp import convert_ustx_to_svp
from .stage5_automix import AUTOMIX_PRESETS, run_automix

AUTOMIX_LABEL_TO_KEY = {preset.label: key for key, preset in AUTOMIX_PRESETS.items()}

GESTALT_DIR = Path("models") / "gestalt"
STATE_FILE = Path("studio_state.json")

PHONEMIZER_MAP = {
    "DiffSinger EN (OpenUTAU DiffSinger English)": "OpenUtau.Core.DiffSinger.DiffSingerEnglishPhonemizer",
    "EN to JA (Japanese CV/VCV/CVVC Banks)": "OpenUtau.Plugin.Builtin.ENtoJAPhonemizer",
    "EN VCCV (English VCCV)": "OpenUtau.Plugin.Builtin.EnglishVCCVPhonemizer",
    "EN ARPA (English Arpasing)": "OpenUtau.Plugin.Builtin.ArpasingPhonemizer",
    "JA VCV & CVVC (Japanese Songs)": "OpenUtau.Plugin.Builtin.JapanesePresampPhonemizer",
}

TEMPO_SCALE_MAP = {
    "Auto (85-170 BPM Safe)": (1.0, True),
    "1x (Exact Detected BPM)": (1.0, False),
    "0.5x (Half-Time)": (0.5, False),
    "2x (Double-Time)": (2.0, False),
}

VIBRATO_BLEND_MAP = {
    "Auto (No Phase Cancel)": "auto",
    "Keep Human Vibrato": "human",
    "Keep AI / Preset Vibrato": "ai",
    "Linear Blend (Legacy)": "linear",
}



def _detect_compute_device() -> Tuple[bool, str]:
    """Detect whether PyTorch CUDA GPU acceleration is active and return (is_gpu, label)."""
    try:
        import torch

        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)
            cuda_ver = getattr(torch.version, "cuda", None) or "CUDA"
            return True, f"GPU: {name} ({vram_gb:.1f} GB VRAM · CUDA {cuda_ver})"
    except Exception:
        pass
    return False, "CPU Mode — No CUDA GPU detected (slower)"


def _load_state() -> dict:
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def _save_state(**updates) -> None:
    st = _load_state()
    st.update({k: v for k, v in updates.items() if v is not None})
    try:
        STATE_FILE.write_text(json.dumps(st, indent=2), encoding="utf-8")
    except Exception:
        pass


def _default_output_dir(st: Optional[dict] = None) -> Path:
    data = st if st is not None else _load_state()
    saved = (data.get("output_dir") or "").strip()
    if saved:
        return Path(saved)
    return (Path.cwd() / "output").resolve()


def _list_gestalt_models() -> List[str]:
    GESTALT_DIR.mkdir(parents=True, exist_ok=True)
    return sorted(p.name for p in GESTALT_DIR.glob("*.pt"))


def _list_recent_ustx(output_dir: Optional[Path] = None) -> List[str]:
    out_dir = output_dir or _default_output_dir()
    if not out_dir.exists():
        return []
    files = sorted(
        (p for p in out_dir.rglob("*.ustx") if not p.name.endswith("_ds_render.ustx") and "UCache" not in p.parts),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return [str(p.resolve()) for p in files[:40]]


def _read_audio_tags_artist_title(filepath: Path) -> Tuple[str, str]:
    """Try reading embedded Artist & Title metadata via ffprobe (fast, zero extra deps)."""
    if not filepath.is_file():
        return "", ""
    try:
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_entries",
                "format_tags=artist,album_artist,title",
                str(filepath),
            ],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if proc.returncode == 0 and proc.stdout:
            tags = (json.loads(proc.stdout).get("format") or {}).get("tags") or {}
            low = {str(k).lower(): str(v).strip() for k, v in tags.items() if v}
            artist = low.get("artist") or low.get("album_artist") or ""
            title = low.get("title") or ""
            if title:
                title = re.sub(r"^[\s]*\d{1,3}[\s._\-]+", "", title).strip()
                title = re.sub(r"[\[(][^\])]*[\])]", " ", title)
                title = re.sub(r"\s+", " ", title).strip()
            if artist:
                artist = re.sub(r"\s+", " ", artist).strip()
            return artist, title
    except Exception:
        pass
    return "", ""


def _strip_track_num(part: str) -> str:
    """Strip leading track numbers like '07 ', '01.', '1-03 ', 'Track 07 - '."""
    s = part.strip()
    s = re.sub(r"^(?:track|cd|disc)\s*\d{1,3}[\s._\-]*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"^(?:\d{1,2}[-.])?\d{1,3}[\s._\-]+", "", s)
    return s.strip()


def clean_song_title_for_search(filepath: Optional[str]) -> str:
    """Turn a dropped audio file into a clean 'Artist - Song' LRCLIB query (no track numbers or album)."""
    if not filepath:
        return ""
    p = Path(filepath)

    # 1. Prefer embedded Artist + Title tags when present (cleanest for MP3/FLAC/M4A)
    tag_artist, tag_title = _read_audio_tags_artist_title(p)
    if tag_artist and tag_title:
        return f"{tag_artist} - {tag_title}"
    if tag_title:
        return tag_title

    # 2. Fallback: smart filename parser returning 'Artist - Song' (or 'Song') with no track numbers
    stem = p.stem
    stem = re.sub(r"[\[(][^\])]*[\])]", " ", stem)
    stem = stem.replace("_", " ")
    raw_parts = [re.sub(r"\s+", " ", seg).strip() for seg in re.split(r"\s+-\s+", stem)]
    # Drop pure track-number segments (e.g. '03' in '03 - Somebody That I Used To Know')
    parts = [seg for seg in raw_parts if seg and not re.fullmatch(r"(?:\d{1,2}[-.])?\d{1,3}", seg)]
    if not parts:
        return ""

    if len(parts) >= 3:
        # Typical 'Artist - Album - 07 Song Title' -> keep first (Artist) and last (Song Title)
        artist = _strip_track_num(parts[0])
        title = _strip_track_num(parts[-1])
        return f"{artist} - {title}" if (artist and title) else (title or artist)
    if len(parts) == 2:
        artist = _strip_track_num(parts[0])
        title = _strip_track_num(parts[1])
        return f"{artist} - {title}" if (artist and title) else (title or artist)

    return _strip_track_num(parts[0])


def find_latest_rendered_wav(ustx_path_str: str) -> Optional[Path]:
    """Auto-locate the newest rendered vocal WAV in the active project folder or Vocal/ subfolder."""
    clean = (ustx_path_str or "").strip().strip('"')
    if not clean:
        return None
    ustx = Path(clean)
    project_dir = ustx.parent if ustx.is_file() else (ustx if ustx.is_dir() else None)
    if project_dir is None or not project_dir.exists():
        return None

    ignore_tokens = ("off_vocal", "lead_dry", "lead_align", "raw_vocals", "_preview", "input_audio", "_automix")
    candidates: List[Path] = []
    for search_root in (project_dir / "Vocal", project_dir):
        if not search_root.exists():
            continue
        for wav in search_root.glob("*.wav"):
            lname = wav.name.lower()
            if any(tok in lname for tok in ignore_tokens):
                continue
            candidates.append(wav)
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0].resolve()


def _browse_folder_dialog(initial_dir: str, title: str, state_key: str) -> Tuple[str, str]:
    """Open a native Windows folder picker dialog and persist the chosen path."""
    start = Path((initial_dir or "").strip().strip('"'))
    if not start.exists():
        start = Path.cwd().resolve()
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        chosen = filedialog.askdirectory(initialdir=str(start), title=title)
        root.destroy()
        if chosen:
            resolved = str(Path(chosen).resolve())
            _save_state(**{state_key: resolved})
            return resolved, f"Selected folder: {resolved}"
        return str(start), "Folder selection canceled."
    except Exception as exc:
        return str(start), f"Folder picker unavailable ({exc}); paste path directly."


def _open_in_explorer(path_str: str) -> str:
    raw = (path_str or "").strip().strip('"')
    if not raw:
        target = _default_output_dir()
        target.mkdir(parents=True, exist_ok=True)
    else:
        target = Path(raw).resolve()
    try:
        if sys.platform == "win32":
            if target.is_file():
                subprocess.Popen(["explorer", "/select,", str(target)])
                return f"Opened File Explorer highlighting: {target.name}"
            if target.is_dir():
                os.startfile(str(target))
                return f"Opened folder: {target}"
            if target.parent.exists():
                os.startfile(str(target.parent))
                return f"Opened parent folder: {target.parent}"
        return f"Saved at: {target}"
    except Exception as exc:
        return f"Could not open Explorer: {exc}"


def _notify_banner_html(title: str, subtitle: str, tone: str = "success") -> str:
    """Compact status banner + soft 2-tone chime + optional desktop Notification."""
    ts = int(time.time() * 1000)
    bg = "#0f2e1f" if tone == "success" else "#33161a"
    border = "#22c55e" if tone == "success" else "#ef4444"
    accent = "#86efac" if tone == "success" else "#fca5a5"
    safe_t = html.escape(title)
    safe_s = html.escape(subtitle)
    js_t = json.dumps(title)
    js_s = json.dumps(subtitle)
    js = (
        "(function(){"
        "try{"
        "var AC=window.AudioContext||window.webkitAudioContext;"
        "if(AC){var c=new AC();var now=c.currentTime;"
        "[523.25,659.25].forEach(function(f,i){"
        "var o=c.createOscillator(),g=c.createGain();"
        "o.type='sine';o.frequency.value=f;"
        "g.gain.setValueAtTime(0.07,now+i*0.12);"
        "g.gain.exponentialRampToValueAtTime(0.0001,now+i*0.12+0.26);"
        "o.connect(g);g.connect(c.destination);o.start(now+i*0.12);o.stop(now+i*0.12+0.28);"
        "});}"
        "}catch(e){}"
        "try{"
        f"if('Notification' in window && Notification.permission==='granted'){{new Notification({js_t},{{body:{js_s}}});}}"
        "}catch(e){}"
        "})();"
    )
    return (
        f'<div style="padding:10px 14px;border-radius:10px;background:{bg};border:1px solid {border};'
        f'margin:4px 0;font-family:system-ui,sans-serif;">'
        f'<div style="font-weight:700;color:{accent};font-size:14.5px;">{safe_t}</div>'
        f'<div style="color:#e5e7eb;font-size:13px;margin-top:3px;">{safe_s}</div>'
        f'<img src="data:image/gif;base64,R0lGODlhAQABAAAAACw=" data-ts="{ts}" style="display:none" '
        f'onload="{html.escape(js)}" />'
        f'</div>'
    )


def _run_diffsinger_render_and_mix(
    ustx_path: Path,
    cli_path_str: str,
    singer: str,
    pitch_mode_label: str,
    steps: int,
    automix_preset_label: str,
) -> dict:
    """Headlessly render .ustx via OpenUtau-Chiaki CLI, Auto-Mix with off_vocal.wav, and run Acoustic QA Diff."""
    pitch_mode = DIFFSINGER_PITCH_MODES.get(pitch_mode_label, "original_f0")
    print(f"[Stage 5] Rendering DiffSinger vocal via OpenUtau-Chiaki (singer={singer}, steps={steps}, mode={pitch_mode})...", flush=True)
    res = render_ustx_with_openutau_cli(
        ustx_path=ustx_path,
        configured_cli_path=cli_path_str,
        singer=(singer or "Chiaki").strip(),
        phonemizer=DIFFSINGER_EN_PHONEMIZER,
        pitch_mode=pitch_mode,
        steps=int(steps),
        steps_variance=max(20, int(steps) * 2),
        steps_pitch=max(5, int(steps) // 2),
    )
    out = {
        "ok": res.ok,
        "vocal_wav": None,
        "mix_wav": None,
        "ref_wav": None,
        "qa_diff": "",
        "summary": "",
        "error": res.error,
        "elapsed_sec": res.elapsed_sec,
    }
    lead_dry = ustx_path.parent / "lead_dry.wav"
    if lead_dry.exists():
        out["ref_wav"] = str(lead_dry.resolve())

    if not res.ok or res.wav_path is None:
        return out

    vocal_wav = res.wav_path
    out["vocal_wav"] = str(vocal_wav)
    _save_state(last_rendered_wav=str(vocal_wav))

    off_voc = ustx_path.parent / "off_vocal.wav"
    mix_note = ""
    try:
        preset_key = AUTOMIX_LABEL_TO_KEY.get(automix_preset_label, "goth_rock")
        print(f"[Stage 6] Running Auto-Mix ({preset_key})...", flush=True)
        am_stats = run_automix(
            vocal_wav=vocal_wav,
            off_vocal_wav=off_voc if off_voc.exists() else None,
            out_dir=ustx_path.parent,
            preset_key=preset_key,
            vocal_boost_db=0.0,
        )
        out["mix_wav"] = am_stats.get("automix_wav") or am_stats.get("polished_vocal_wav")
        mix_note = f" | Auto-Mix: {am_stats['final_lufs']} LUFS"
    except Exception as am_exc:
        mix_note = f" | Auto-Mix skipped ({am_exc})"

    if lead_dry.exists():
        print("[Stage 7] Running Acoustic QA Diff vs. lead_dry.wav...", flush=True)
        out["qa_diff"] = run_acoustic_qa_diff(vocal_wav, lead_dry, ustx_path)
        print("[Stage 7] Done! Audio players & QA Diff ready in browser.", flush=True)
    else:
        out["qa_diff"] = "Acoustic QA Diff skipped (lead_dry.wav not found in project folder)."

    out["summary"] = f"DiffSinger ({singer}) rendered in {res.elapsed_sec:.1f}s{mix_note}"
    return out


def _ui_run_studio(
    song_file: Optional[str],
    lyrics_text: str,
    export_ust: bool,
    export_svp: bool,
    auto_render_ds: bool,
    output_dir_str: str,
    ds_cli_path: str,
    ds_singer: str,
    ds_pitch_mode: str,
    ds_steps: int,
    am_preset_label: str,
    voice_preset_label: str,
    phonemizer_label: str,
    constant_bpm: bool,
    tempo_scale_label: str,
    keep_backing: bool,
    enable_karaoke_lead: bool,
    keep_adlibs: bool,
    fmin_hz: float,
    fmax_hz: float,
    f0_backend_label: str,
    note_extractor_label: str,
    lyric_aligner_label: str,
    use_deecho: bool,
    enable_pcenter: bool,
    expr_strength: float,
    expr_preset_label: str,
):
    out_dir = Path((output_dir_str or "").strip().strip('"') or "output").resolve()
    recent = _list_recent_ustx(out_dir)

    def _empty_err(msg: str):
        return (
            msg,
            "",
            _notify_banner_html("Check Input", msg, tone="error"),
            None,
            None,
            None,
            "",
            gr.update(),
            gr.update(choices=recent),
            gr.update(),
            gr.update(),
        )

    if not song_file:
        return _empty_err("Drop or select a song file first.")
    if not lyrics_text or not lyrics_text.strip():
        return _empty_err("Paste English lyrics first (or click Search LRCLIB).")

    song_path = Path(song_file)
    work_dir = out_dir / song_path.stem
    work_dir.mkdir(parents=True, exist_ok=True)
    lyrics_path = work_dir / "input_lyrics.txt"
    lyrics_path.write_text(lyrics_text.strip(), encoding="utf-8")

    bpm_mult, auto_norm = TEMPO_SCALE_MAP.get(tempo_scale_label, (1.0, True))
    cfg = PipelineConfig(
        output_dir=out_dir,
        constant_bpm=bool(constant_bpm),
        bpm_multiplier=bpm_mult,
        auto_normalize_bpm=auto_norm,
        skip_karaoke=not bool(enable_karaoke_lead),
        keep_backing_in_off_vocal=bool(keep_backing),
        keep_adlibs=bool(keep_adlibs),
        fmin_hz=float(fmin_hz),
        fmax_hz=float(fmax_hz),
        phonemizer=PHONEMIZER_MAP.get(phonemizer_label, DIFFSINGER_EN_PHONEMIZER),
        export_svp=bool(export_svp),
        export_legacy_ust=bool(export_ust),
        f0_backend=F0_BACKEND_PRESETS.get(f0_backend_label, "auto"),
        note_extractor=NOTE_EXTRACTOR_PRESETS.get(note_extractor_label, "game_large"),
        lyric_aligner=LYRIC_ALIGNER_PRESETS.get(lyric_aligner_label, "mms_fa"),
        use_deecho_model=bool(use_deecho),
        enable_pcenter_snap=bool(enable_pcenter),
        enable_human_expression=float(expr_strength) > 0.0,
        expression_preset=EXPRESSION_PRESETS.get(expr_preset_label, "rock_punch"),
        expression_strength=float(expr_strength),
    )

    _save_state(
        output_dir=str(out_dir),
        export_ust=bool(export_ust),
        export_svp=bool(export_svp),
        auto_render_ds=bool(auto_render_ds),
        openutau_cli_path=(ds_cli_path or "").strip().strip('"'),
        last_ds_singer=ds_singer,
        last_ds_pitch_mode=ds_pitch_mode,
        last_ds_steps=int(ds_steps),
        last_automix_preset=am_preset_label,
        last_phonemizer=phonemizer_label,
        constant_bpm=bool(constant_bpm),
        last_tempo_scale=tempo_scale_label,
        last_voice_preset=voice_preset_label,
        keep_backing=bool(keep_backing),
        enable_karaoke_lead=bool(enable_karaoke_lead),
        keep_adlibs=bool(keep_adlibs),
        fmin_hz=float(fmin_hz),
        fmax_hz=float(fmax_hz),
        last_expr_preset=expr_preset_label,
        last_lyric_aligner=lyric_aligner_label,
    )

    try:
        ustx_path = run_pipeline(song_path, lyrics_path, cfg)
        resolved = str(ustx_path.resolve())
        lead_dry = ustx_path.parent / "lead_dry.wav"
        off_voc = ustx_path.parent / "off_vocal.wav"
        off_voc_str = str(off_voc.resolve()) if off_voc.exists() else ""
        _save_state(last_ustx_path=resolved)
        report_path = ustx_path.parent / "alignment_report.json"
        report_txt = report_path.read_text(encoding="utf-8") if report_path.exists() else "{}"
        updated_recent = _list_recent_ustx(out_dir)

        exported = [ustx_path.name]
        if export_ust and ustx_path.with_suffix(".ust").exists():
            exported.append(ustx_path.with_suffix(".ust").name)
        if export_svp and ustx_path.with_suffix(".svp").exists():
            exported.append(ustx_path.with_suffix(".svp").name)
        export_line = "Exported: " + " | ".join(exported)

        mix_audio_out = None
        voc_audio_out = None
        ref_audio_out = str(lead_dry.resolve()) if lead_dry.exists() else None
        qa_diff_txt = ""
        synced_wav_upd = gr.update()
        ds_line = ""

        if auto_render_ds:
            ds = _run_diffsinger_render_and_mix(
                ustx_path=ustx_path,
                cli_path_str=ds_cli_path,
                singer=ds_singer,
                pitch_mode_label=ds_pitch_mode,
                steps=int(ds_steps),
                automix_preset_label=am_preset_label,
            )
            if ds["ok"]:
                mix_audio_out = ds["mix_wav"]
                voc_audio_out = ds["vocal_wav"]
                qa_diff_txt = ds["qa_diff"]
                synced_wav_upd = ds["vocal_wav"]
                ds_line = f"\n{ds['summary']}"
                banner = _notify_banner_html(
                    f"Ready to Listen! ({ds_singer})",
                    f"{export_line} — Hit Play below or inspect the Acoustic QA Diff.",
                )
            else:
                ds_line = f"\n(DiffSinger render skipped: {ds['error']})"
                banner = _notify_banner_html(
                    "Project Exported (OpenUtau-Chiaki Not Found)",
                    f"{export_line} — Install OpenUtau-Chiaki from chiaki.ch/en/character/chiaki for 1-click browser renders.",
                    tone="error",
                )
        else:
            banner = _notify_banner_html(
                "Project Exported!",
                f"{export_line} — Click 'Re-Render DiffSinger' anytime to audition in browser.",
            )

        return (
            f"Done! {export_line}{ds_line}\nFolder: {ustx_path.parent.resolve()}",
            report_txt,
            banner,
            mix_audio_out,
            voc_audio_out,
            ref_audio_out,
            qa_diff_txt,
            resolved,
            gr.update(choices=updated_recent, value=resolved),
            off_voc_str,
            synced_wav_upd,
        )
    except Exception as exc:
        return (
            f"Pipeline error: {exc}",
            "",
            _notify_banner_html("Pipeline Error", str(exc), tone="error"),
            None,
            None,
            None,
            "",
            gr.update(),
            gr.update(choices=recent),
            gr.update(),
            gr.update(),
        )


def _ui_render_diffsinger_now(
    ustx_path_str: str,
    cli_path_str: str,
    ds_singer: str,
    ds_pitch_mode: str,
    ds_steps: int,
    am_preset_label: str,
):
    clean = (ustx_path_str or "").strip().strip('"')
    ustx_path = Path(clean) if clean else None
    if not ustx_path or not ustx_path.exists():
        return (
            "No active project yet — run UTAScribe first (or pick a recent project in Tab 2).",
            _notify_banner_html("No Active Project", "Run UTAScribe on a song first.", tone="error"),
            None,
            None,
            None,
            "",
            gr.update(),
        )
    _save_state(
        openutau_cli_path=(cli_path_str or "").strip().strip('"'),
        last_ds_singer=ds_singer,
        last_ds_pitch_mode=ds_pitch_mode,
        last_ds_steps=int(ds_steps),
    )
    ds = _run_diffsinger_render_and_mix(
        ustx_path=ustx_path,
        cli_path_str=cli_path_str,
        singer=ds_singer,
        pitch_mode_label=ds_pitch_mode,
        steps=int(ds_steps),
        automix_preset_label=am_preset_label,
    )
    if not ds["ok"]:
        return (
            f"DiffSinger Render Error: {ds['error']}",
            _notify_banner_html("DiffSinger Render Failed", ds["error"], tone="error"),
            None,
            None,
            ds["ref_wav"],
            "",
            gr.update(),
        )
    banner = _notify_banner_html(
        f"DiffSinger Render Ready! ({ds['summary']})",
        "Hit Play below to compare Auto-Mix, Solo Vocal, and Original Singer.",
    )
    return (
        f"Rendered & Auto-Mixed! {ds['summary']}\nVocal: {ds['vocal_wav']}",
        banner,
        ds["mix_wav"],
        ds["vocal_wav"],
        ds["ref_wav"],
        ds["qa_diff"],
        ds["vocal_wav"],
    )


def _ui_detect_openutau_cli(cli_path_str: str):
    exe = find_openutau_cli(cli_path_str)
    if exe is None:
        return (
            cli_path_str,
            gr.update(choices=["Chiaki"], value="Chiaki"),
            "OpenUtau-Chiaki not detected yet. Install from https://chiaki.ch/en/character/chiaki and click Detect again.",
        )
    singers = list_openutau_singers(cli_path=exe)
    _save_state(openutau_cli_path=str(exe.parent))
    return (
        str(exe.parent),
        gr.update(choices=singers, value=singers[0]),
        f"Detected OpenUtau.Cli at {exe} ({len(singers)} singer(s): {', '.join(singers[:5])})",
    )


def _ui_run_automix(
    ustx_path_str: str,
    vocal_file: Optional[str],
    vocal_path_str: str,
    off_file: Optional[str],
    off_path_str: str,
    preset_label: str,
    vocal_boost_db: float,
):
    voc_raw = vocal_file or (vocal_path_str or "").strip().strip('"')
    if not voc_raw:
        auto_v = find_latest_rendered_wav(ustx_path_str)
        voc_raw = str(auto_v) if auto_v else ""
    if not voc_raw or not Path(voc_raw).exists():
        return (
            "Drop a rendered vocal .wav (from OpenUTAU or SynthV) or click Auto-Find.",
            None,
            None,
            "",
        )

    voc_path = Path(voc_raw).resolve()
    off_raw = off_file or (off_path_str or "").strip().strip('"')
    if not off_raw and ustx_path_str:
        cand_off = Path(ustx_path_str.strip().strip('"')).parent / "off_vocal.wav"
        if cand_off.exists():
            off_raw = str(cand_off.resolve())
    off_path = Path(off_raw).resolve() if (off_raw and Path(off_raw).exists()) else None

    out_dir = voc_path.parent
    preset_key = AUTOMIX_LABEL_TO_KEY.get(preset_label, "goth_rock")
    _save_state(last_automix_preset=preset_label, last_rendered_wav=str(voc_path))

    try:
        stats = run_automix(
            vocal_wav=voc_path,
            off_vocal_wav=off_path,
            out_dir=out_dir,
            preset_key=preset_key,
            vocal_boost_db=float(vocal_boost_db),
        )
        mix_out = stats["automix_wav"] or None
        voc_out = stats["polished_vocal_wav"] or None
        msg = (
            f"Auto-Mix Complete! Preset: {stats['preset']} ({stats['dsp_backend']})\n"
            f"Vocal Crest: {stats['vocal_crest_before_db']} -> {stats['vocal_crest_after_db']} dB | "
            f"Body (<250 Hz): {stats['body_share_before_pct']}% (+{stats['body_boost_applied_db']} dB) | "
            f"Loudness: {stats['final_lufs']} LUFS (-1.0 dBTP)\n"
            f"Saved in: {out_dir}"
        )
        banner = _notify_banner_html("Auto-Mix Complete!", f"{stats['final_lufs']} LUFS (-1.0 dBTP) — Ready to play below.")
        return msg, mix_out, voc_out, banner
    except Exception as exc:
        return f"Auto-Mix error: {exc}", None, None, _notify_banner_html("Auto-Mix Error", str(exc), tone="error")


def _ui_scan_ust_folder(folder_str: str, min_rms: float) -> str:
    clean = folder_str.strip().strip('"')
    _save_state(last_ust_folder=clean)
    folder = Path(clean)
    if not folder.exists():
        return f"Folder not found: {folder}"
    _phrases, stats = ingest_any_gestalt_folder(folder, min_expressiveness_rms=float(min_rms))
    return json.dumps(stats, indent=2)


def _ui_train_gestalt(folder_str: str, model_name: str, epochs: int, min_rms: float):
    clean = folder_str.strip().strip('"')
    _save_state(last_ust_folder=clean)
    folder = Path(clean)
    if not folder.exists():
        return f"Folder not found: {folder}", gr.update(choices=_list_gestalt_models())

    phrases, stats = ingest_any_gestalt_folder(folder, min_expressiveness_rms=float(min_rms))
    if len(phrases) < 4:
        return (
            f"Only {len(phrases)} expressive phrases found (need >= 4).\n{json.dumps(stats, indent=2)}",
            gr.update(choices=_list_gestalt_models()),
        )

    safe_name = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in model_name.strip()) or "Gestalt_v1"
    save_path = GESTALT_DIR / f"{safe_name}.pt"
    result = train_gestalt_cvae(phrases, save_path=save_path, epochs=int(epochs))
    _save_state(last_gestalt_model=save_path.name)
    return (
        f"Training complete ({len(phrases)} phrases) -> {save_path.name}\n{json.dumps(result, indent=2)}",
        gr.update(choices=_list_gestalt_models(), value=save_path.name),
    )


def _ui_generate_variants(
    ustx_path_str: str,
    selected_presets: List[str],
    export_svp_variants: bool,
    gestalt_model_name: Optional[str],
    temperature: float,
    intensity: float,
    blend_original: float,
    vibrato_blend_label: str,
    preview_seconds: float,
):
    clean = (ustx_path_str or "").strip().strip('"')
    base_ustx = Path(clean)
    if not clean or not base_ustx.exists():
        return ("Active .ustx project not found.", None, None, None, None, "", gr.update(choices=_list_recent_ustx()))

    _save_state(
        last_ustx_path=str(base_ustx.resolve()),
        last_vib_blend=vibrato_blend_label,
        last_gestalt_model=gestalt_model_name or "",
    )

    song_dir = base_ustx.parent
    previews_dir = song_dir / "previews"
    previews_dir.mkdir(parents=True, exist_ok=True)
    off_vocal = song_dir / "off_vocal.wav"
    off_vocal_arg = off_vocal if off_vocal.exists() else None
    vib_mode = VIBRATO_BLEND_MAP.get(vibrato_blend_label, "auto")

    jobs = []
    if "Original Singer (Base F0)" in selected_presets:
        jobs.append(("Original_Singer", "Original Singer (Base F0)", "original", None, 42))
    if "Clean Pop (Smoothed)" in selected_presets:
        jobs.append(("Clean_Pop", "Clean Pop (Smoothed)", "clean_pop", None, 42))
    if "Expressive Rock Scoop" in selected_presets:
        jobs.append(("Rock_Scoop", "Expressive Rock Scoop", "rock_scoop", None, 42))
    if "Ballad Vibrato" in selected_presets:
        jobs.append(("Ballad_Vibrato", "Ballad Vibrato", "ballad_vibrato", None, 42))
    if "Custom Style Take 1" in selected_presets and gestalt_model_name:
        g_stem = Path(gestalt_model_name).stem
        jobs.append((f"Gestalt_{g_stem}_Take1", f"Gestalt AI ({g_stem}) — Take 1", "gestalt_cvae", GESTALT_DIR / gestalt_model_name, 101))
    if "Custom Style Take 2" in selected_presets and gestalt_model_name:
        g_stem = Path(gestalt_model_name).stem
        jobs.append((f"Gestalt_{g_stem}_Take2", f"Gestalt AI ({g_stem}) — Take 2", "gestalt_cvae", GESTALT_DIR / gestalt_model_name, 202))

    if not jobs:
        return (
            "Select at least one variant.",
            gr.update(value=None, visible=False),
            gr.update(value=None, visible=False),
            gr.update(value=None, visible=False),
            gr.update(value=None, visible=False),
            "",
            gr.update(choices=_list_recent_ustx()),
        )

    audio_updates = []
    manifest_lines: List[str] = []
    for tag, display_label, mode, mpath, seed in jobs[:4]:
        out_u = song_dir / f"{base_ustx.stem}_{tag}.ustx"
        out_w = previews_dir / f"{base_ustx.stem}_{tag}_preview.wav"
        apply_pitch_style_to_ustx(
            base_ustx=base_ustx,
            out_ustx=out_u,
            mode=mode,
            model_path=mpath,
            temperature=float(temperature),
            intensity=float(intensity),
            blend_original=float(blend_original),
            seed=seed,
            vibrato_source=vib_mode,
        )
        svp_tag = ""
        if export_svp_variants:
            out_s = convert_ustx_to_svp(out_u, out_u.with_suffix(".svp"), include_pitch_delta=True)
            svp_tag = f" + {out_s.name}"
        render_audition_preview(
            ustx_path=out_u,
            out_wav=out_w,
            off_vocal_wav=off_vocal_arg,
            max_seconds=float(preview_seconds),
        )
        audio_updates.append(gr.update(value=str(out_w), label=display_label, visible=True))
        manifest_lines.append(f"[{display_label}] -> {out_u.name}{svp_tag}")

    while len(audio_updates) < 4:
        audio_updates.append(gr.update(value=None, visible=False))

    return (
        f"Saved {len(manifest_lines)} variant(s) in {song_dir.resolve()}",
        audio_updates[0],
        audio_updates[1],
        audio_updates[2],
        audio_updates[3],
        "\n".join(manifest_lines),
        gr.update(choices=_list_recent_ustx()),
    )


def build_ui() -> gr.Blocks:
    st = _load_state()
    default_out_dir = _default_output_dir(st)
    default_out_dir.mkdir(parents=True, exist_ok=True)

    recent_files = _list_recent_ustx(default_out_dir)
    default_ustx = st.get("last_ustx_path") or (recent_files[0] if recent_files else "")
    if default_ustx and not Path(default_ustx).exists():
        default_ustx = recent_files[0] if recent_files else ""

    default_off_vocal = ""
    if default_ustx:
        cand_off = Path(default_ustx).parent / "off_vocal.wav"
        if cand_off.exists():
            default_off_vocal = str(cand_off.resolve())

    saved_cli_path = str(st.get("openutau_cli_path", "")).strip()
    detected_cli = find_openutau_cli(saved_cli_path)
    default_cli_path = saved_cli_path or (str(detected_cli.parent) if detected_cli else "")
    ds_singers = list_openutau_singers(cli_path=detected_cli)
    saved_ds_singer = str(st.get("last_ds_singer", "")).strip()
    default_ds_singer = saved_ds_singer if saved_ds_singer in ds_singers else ds_singers[0]
    default_auto_render_ds = bool(st.get("auto_render_ds", detected_cli is not None))
    default_ds_pitch_mode = str(st.get("last_ds_pitch_mode", next(iter(DIFFSINGER_PITCH_MODES.keys()))))
    if default_ds_pitch_mode not in DIFFSINGER_PITCH_MODES:
        default_ds_pitch_mode = next(iter(DIFFSINGER_PITCH_MODES.keys()))
    default_ds_steps = int(st.get("last_ds_steps", 20))

    default_automix_preset = st.get("last_automix_preset", AUTOMIX_PRESETS["goth_rock"].label)
    if default_automix_preset not in AUTOMIX_LABEL_TO_KEY:
        default_automix_preset = AUTOMIX_PRESETS["goth_rock"].label

    default_expr_preset = st.get("last_expr_preset", "Rock Punch (Default — Full Voicing, Low Breath)")
    if default_expr_preset not in EXPRESSION_PRESETS:
        default_expr_preset = "Rock Punch (Default — Full Voicing, Low Breath)"

    default_phon = st.get("last_phonemizer", "DiffSinger EN (OpenUTAU DiffSinger English)")
    if default_phon not in PHONEMIZER_MAP:
        default_phon = "DiffSinger EN (OpenUTAU DiffSinger English)"

    default_tempo = st.get("last_tempo_scale", "Auto (85-170 BPM Safe)")
    if default_tempo not in TEMPO_SCALE_MAP:
        default_tempo = "Auto (85-170 BPM Safe)"

    default_lyric_aligner = st.get("last_lyric_aligner", list(LYRIC_ALIGNER_PRESETS.keys())[0])
    if default_lyric_aligner not in LYRIC_ALIGNER_PRESETS:
        default_lyric_aligner = list(LYRIC_ALIGNER_PRESETS.keys())[0]

    default_voice = st.get("last_voice_preset", "Standard (Full Vocal: 65-1400 Hz)")
    if default_voice not in VOICE_RANGE_PRESETS:
        default_voice = "Standard (Full Vocal: 65-1400 Hz)"

    default_vib = st.get("last_vib_blend", "Auto (No Phase Cancel)")
    if default_vib not in VIBRATO_BLEND_MAP:
        default_vib = "Auto (No Phase Cancel)"

    default_export_ust = bool(st.get("export_ust", True))
    default_export_svp = bool(st.get("export_svp", True))
    default_const_bpm = bool(st.get("constant_bpm", True))
    default_keep_backing = bool(st.get("keep_backing", True))
    default_karaoke = bool(st.get("enable_karaoke_lead", False))
    default_keep_adlibs = bool(st.get("keep_adlibs", False))
    default_fmin = float(st.get("fmin_hz", 65.0))
    default_fmax = float(st.get("fmax_hz", 1400.0))

    default_ref_dir = (Path.cwd() / "ReferenceUSTs").resolve()
    default_ref_dir.mkdir(parents=True, exist_ok=True)
    saved_folder = (st.get("last_ust_folder") or "").strip()
    default_folder = saved_folder if (saved_folder and Path(saved_folder).exists()) else str(default_ref_dir)

    gestalt_models = _list_gestalt_models()
    saved_gestalt = st.get("last_gestalt_model", "")
    default_gestalt = saved_gestalt if saved_gestalt in gestalt_models else (gestalt_models[0] if gestalt_models else None)

    cli_badge = (
        f"OpenUtau-Chiaki ready ({detected_cli.parent})"
        if detected_cli is not None
        else "OpenUtau-Chiaki not installed yet — install from chiaki.ch/en/character/chiaki for 1-click browser renders"
    )

    is_gpu, hw_label = _detect_compute_device()
    print(f"[UTAScribe Studio v{UTASCRIBE_VERSION}] Compute device: {hw_label}")
    hw_bg = "#064e3b" if is_gpu else "#78350f"
    hw_border = "#10b981" if is_gpu else "#f59e0b"
    hw_dot = "#34d399" if is_gpu else "#fbbf24"
    hw_safe = html.escape(hw_label)

    with gr.Blocks(title=f"UTAScribe Studio v{UTASCRIBE_VERSION}") as demo:
        with gr.Row():
            gr.Markdown(f"# UTAScribe Studio v{UTASCRIBE_VERSION}")
            gr.HTML(
                '<div style="display:flex;justify-content:flex-end;align-items:center;gap:8px;padding-top:8px;flex-wrap:wrap;">'
                f'<span style="display:inline-flex;align-items:center;gap:6px;padding:4px 10px;border-radius:999px;'
                f'border:1px solid {hw_border};background:{hw_bg};color:#fff;font-size:12px;font-weight:500;">'
                f'<span style="width:7px;height:7px;border-radius:50%;background:{hw_dot};display:inline-block;"></span>'
                f'{hw_safe}</span>'
                '<button onclick="if(\'Notification\' in window){Notification.requestPermission();this.innerText=\'Alerts On\';}" '
                'style="padding:5px 11px;border-radius:8px;border:1px solid #3b82f6;background:#1e3a8a;color:#fff;cursor:pointer;font-size:12px;">'
                'Desktop Alerts</button></div>'
            )

        with gr.Tabs():
            # ===============================================================
            # TAB 1: STUDIO (Drop Song -> Run -> Listen & Export)
            # ===============================================================
            with gr.Tab("1. Studio"):
                with gr.Row():
                    song_in = gr.File(label="1. Drop Song (.mp3 / .wav / .flac)", type="filepath", scale=2)
                    with gr.Column(scale=3):
                        with gr.Row():
                            lrc_query = gr.Textbox(
                                label="2. Lyrics Search (Auto-filled from filename)",
                                placeholder="Artist + Song Title",
                                scale=3,
                            )
                            lrc_btn = gr.Button("Search LRCLIB", variant="secondary", scale=1)
                            lrc_clear_btn = gr.Button("Clear", scale=1)
                        lrc_matches_state = gr.State({})
                        lrc_picker = gr.Dropdown(choices=[], label="Matched Lyrics")

                lyrics_box = gr.Textbox(
                    label="English Lyrics",
                    lines=7,
                    placeholder="Paste lyrics or click Search LRCLIB above...",
                )

                with gr.Row():
                    run_btn = gr.Button("Run UTAScribe", variant="primary", scale=3)
                    t1_render_ds_btn = gr.Button("Re-Render DiffSinger", variant="secondary", scale=2)
                    t1_open_btn = gr.Button("Open Folder", scale=1)

                with gr.Row():
                    auto_render_ds_cb = gr.Checkbox(
                        value=default_auto_render_ds,
                        label="Auto-Render & Auto-Mix (OpenUtau-Chiaki)",
                    )
                    export_ust_cb = gr.Checkbox(
                        value=default_export_ust,
                        label="Export .ust (Classic UTAU)",
                    )
                    export_svp_cb = gr.Checkbox(
                        value=default_export_svp,
                        label="Export .svp (SynthV)",
                    )

                t1_notify = gr.HTML(value="")

                with gr.Group():
                    gr.Markdown(f"**In-Browser Audition** — _{cli_badge}_")
                    with gr.Row():
                        t1_mix_audio = gr.Audio(label="Auto-Mixed Full Song", type="filepath")
                        t1_vocal_audio = gr.Audio(label="DiffSinger Vocal (Solo)", type="filepath")
                        t1_ref_audio = gr.Audio(label="Original Singer (lead_dry.wav)", type="filepath")
                    t1_qa_diff = gr.Textbox(
                        label="Acoustic QA Diff (Top Bars to Check)",
                        lines=5,
                        interactive=False,
                        placeholder="Auto-fills after DiffSinger render with onset lag, early cutoffs, and dropouts per bar...",
                    )

                t1_status = gr.Textbox(label="Status", interactive=False, lines=2)
                active_ustx_state = gr.Textbox(value=default_ustx, visible=False)

                with gr.Accordion("Settings (Auto-Saved)", open=False):
                    with gr.Row():
                        ds_cli_in = gr.Textbox(
                            label="OpenUtau-Chiaki Folder or OpenUtau.Cli.exe",
                            value=default_cli_path,
                            placeholder=r"e.g. G:\OpenUtau-Chiaki or %LocalAppData%\OpenUtau.Chiaki\current",
                            scale=3,
                        )
                        ds_cli_browse_btn = gr.Button("Browse...", scale=1)
                        ds_cli_detect_btn = gr.Button("Detect & Refresh", scale=1)
                    with gr.Row():
                        ds_singer_dd = gr.Dropdown(
                            choices=ds_singers,
                            value=default_ds_singer,
                            allow_custom_value=True,
                            label="DiffSinger Voicebank",
                        )
                        ds_pitch_mode_dd = gr.Dropdown(
                            choices=list(DIFFSINGER_PITCH_MODES.keys()),
                            value=default_ds_pitch_mode,
                            label="DiffSinger Pitch Mode",
                        )
                        ds_steps_sl = gr.Slider(
                            10, 50, value=default_ds_steps, step=5,
                            label="Render Steps (20 = Recommended)",
                        )
                    with gr.Row():
                        out_dir_in = gr.Textbox(
                            label="Output Folder",
                            value=str(default_out_dir),
                            scale=3,
                        )
                        out_browse_btn = gr.Button("Browse...", scale=1)
                    with gr.Row():
                        studio_am_preset_dd = gr.Dropdown(
                            choices=list(AUTOMIX_LABEL_TO_KEY.keys()),
                            value=default_automix_preset,
                            label="Auto-Mix Preset",
                        )
                        voice_preset_dd = gr.Dropdown(
                            choices=list(VOICE_RANGE_PRESETS.keys()),
                            value=default_voice,
                            label="Voice Range Preset",
                        )

                    with gr.Accordion("Advanced Engine Options & Alignment Report", open=False):
                        with gr.Row():
                            phon_dd = gr.Dropdown(
                                choices=list(PHONEMIZER_MAP.keys()),
                                value=default_phon,
                                label="Default .ustx Phonemizer",
                            )
                            tempo_scale_dd = gr.Dropdown(
                                choices=list(TEMPO_SCALE_MAP.keys()),
                                value=default_tempo,
                                label="Tempo Scale",
                            )
                            note_extractor_dd = gr.Dropdown(
                                choices=list(NOTE_EXTRACTOR_PRESETS.keys()),
                                value=list(NOTE_EXTRACTOR_PRESETS.keys())[0],
                                label="Singing Note Extractor (Stage 2B — OpenVPI GAME)",
                                info="OpenVPI GAME v1.0.3 Large (neural singing MIDI) downloads once (~362 MB) to models/. Switch to Classic F0 to A/B compare.",
                            )
                            lyric_aligner_dd = gr.Dropdown(
                                choices=list(LYRIC_ALIGNER_PRESETS.keys()),
                                value=default_lyric_aligner,
                                label="Lyric Aligner (Stage 3)",
                                info="MMS_FA is the stable default. HubertFA (Experimental) saves to a separate <Song>_HubertFA folder so your main project stays untouched.",
                            )
                            f0_backend_dd = gr.Dropdown(
                                choices=list(F0_BACKEND_PRESETS.keys()),
                                value="Auto (FCPE CUDA -> SwiftF0 Fallback)",
                                label="F0 Pitch Engine",
                            )
                        with gr.Row():
                            const_bpm_cb = gr.Checkbox(value=default_const_bpm, label="Constant Median BPM")
                            keep_backing_cb = gr.Checkbox(value=default_keep_backing, label="Keep Backup Vocals in Off-Vocal")
                            karaoke_cb = gr.Checkbox(value=default_karaoke, label="Strip Backup from Lead")
                            keep_adlibs_cb = gr.Checkbox(value=default_keep_adlibs, label='Keep Ad-Libs ("a")')
                        with gr.Row():
                            fmin_sl = gr.Slider(55, 220, value=default_fmin, step=5, label="Min Vocal Hz")
                            fmax_sl = gr.Slider(600, 1600, value=default_fmax, step=25, label="Max Vocal Hz")
                        with gr.Row():
                            expr_preset_dd = gr.Dropdown(
                                choices=list(EXPRESSION_PRESETS.keys()),
                                value=default_expr_preset,
                                label="Expression Curve Preset",
                            )
                            expr_strength_sl = gr.Slider(0.0, 1.0, value=0.75, step=0.05, label="Expression Strength")
                        with gr.Row():
                            deecho_cb = gr.Checkbox(value=False, label="De-Echo RoFormer (Opt-in for Heavy Delay)")
                            pcenter_cb = gr.Checkbox(value=True, label="P-Center Vowel-Onset Snap")
                        t1_report = gr.Code(label="alignment_report.json", language="json")

            # ===============================================================
            # TAB 2: TOOLS (Standalone Auto-Mix + Optional Gestalt)
            # ===============================================================
            with gr.Tab("2. Tools"):
                gr.Markdown("### Standalone Auto-Mix & Vocal Polish")
                gr.Markdown(
                    "Polish any external vocal `.wav` (e.g., a final render from Synthesizer V or another OpenUTAU voicebank) "
                    "against your project's `off_vocal.wav`."
                )
                with gr.Row():
                    recent_dd = gr.Dropdown(
                        choices=recent_files,
                        value=default_ustx if default_ustx in recent_files else None,
                        label="Active Project (.ustx — Auto-Synced from Studio)",
                        scale=3,
                    )
                    refresh_btn = gr.Button("Refresh", scale=1)
                    am_autofind_btn = gr.Button("Auto-Find WAVs", variant="secondary", scale=1)
                    am_open_btn = gr.Button("Open Folder", scale=1)
                with gr.Row():
                    with gr.Column():
                        am_vocal_file = gr.File(label="Drop Vocal (.wav)", type="filepath")
                        am_vocal_path = gr.Textbox(
                            label="Vocal Path",
                            value=str(st.get("last_rendered_wav", "")),
                            placeholder="Auto-filled from Studio render or drop any vocal WAV",
                        )
                    with gr.Column():
                        am_off_file = gr.File(label="Drop Off-Vocal (.wav — Optional)", type="filepath")
                        am_off_path = gr.Textbox(
                            label="Off-Vocal Path",
                            value=default_off_vocal,
                            placeholder="Auto-filled from project folder",
                        )
                with gr.Row():
                    am_preset_dd = gr.Dropdown(
                        choices=list(AUTOMIX_LABEL_TO_KEY.keys()),
                        value=default_automix_preset,
                        label="Mix Preset",
                        scale=2,
                    )
                    am_boost_sl = gr.Slider(-4.0, 6.0, value=0.0, step=0.5, label="Vocal Offset (dB)", scale=1)
                    am_run_btn = gr.Button("Run Auto-Mix", variant="primary", scale=2)
                am_notify = gr.HTML(value="")
                am_status = gr.Textbox(label="Auto-Mix Diagnostics", interactive=False, lines=3)
                with gr.Row():
                    am_mix_audio = gr.Audio(label="Full Auto-Mix", type="filepath")
                    am_voc_audio = gr.Audio(label="Polished Solo Vocal", type="filepath")

                with gr.Accordion("Optional: Pitch Variants & Audition", open=False):
                    presets_cb = gr.CheckboxGroup(
                        choices=[
                            "Original Singer (Base F0)",
                            "Clean Pop (Smoothed)",
                            "Expressive Rock Scoop",
                            "Ballad Vibrato",
                            "Custom Style Take 1",
                            "Custom Style Take 2",
                        ],
                        value=["Original Singer (Base F0)", "Expressive Rock Scoop", "Ballad Vibrato"],
                        label="Select Up to 4 Pitch Variants",
                    )
                    with gr.Row():
                        t3_svp_cb = gr.Checkbox(value=default_export_svp, label="Also Export .svp Variants")
                        vib_blend_dd = gr.Dropdown(
                            choices=list(VIBRATO_BLEND_MAP.keys()),
                            value=default_vib,
                            label="Vibrato Blend",
                        )
                        gestalt_dd = gr.Dropdown(
                            choices=gestalt_models,
                            value=default_gestalt,
                            label="Gestalt Model (.pt)",
                        )
                    with gr.Row():
                        temp_sl = gr.Slider(0.2, 1.5, value=0.85, step=0.05, label="Creativity")
                        intens_sl = gr.Slider(0.3, 1.8, value=1.0, step=0.05, label="Intensity")
                        blend_sl = gr.Slider(0.0, 0.9, value=0.25, step=0.05, label="Blend w/ Original")
                        sec_sl = gr.Slider(15, 240, value=60, step=15, label="Preview Sec")
                    gen_var_btn = gr.Button("Generate Variants", variant="secondary")
                    t3_status = gr.Textbox(label="Status", interactive=False, lines=1)
                    with gr.Row():
                        aud1 = gr.Audio(label="Variant 1", type="filepath", visible=False)
                        aud2 = gr.Audio(label="Variant 2", type="filepath", visible=False)
                    with gr.Row():
                        aud3 = gr.Audio(label="Variant 3", type="filepath", visible=False)
                        aud4 = gr.Audio(label="Variant 4", type="filepath", visible=False)
                    t3_paths = gr.Textbox(label="Generated Files", lines=3, interactive=False)

                with gr.Accordion("Optional: Gestalt Pitch Trainer", open=False):
                    with gr.Row():
                        ust_folder_in = gr.Textbox(label="Reference .ust / .ustx / .svp Folder", value=default_folder, scale=3)
                        t2_browse_btn = gr.Button("Browse...", scale=1)
                    with gr.Row():
                        model_name_in = gr.Textbox(label="Model Name", value="MyGestalt_v1")
                        epochs_sl = gr.Slider(20, 200, value=80, step=10, label="Epochs")
                        min_rms_sl = gr.Slider(2, 25, value=8, step=1, label="Min Expressiveness (cents RMS)")
                    with gr.Row():
                        scan_btn = gr.Button("Scan Folder")
                        train_btn = gr.Button("Train Custom Pitch Style (CVAE)", variant="secondary")
                    t2_log = gr.Textbox(label="Trainer Output", lines=6, interactive=False)

        # --- Wire Callbacks ---
        def _on_song_drop(song_fp: Optional[str]):
            q = clean_song_title_for_search(song_fp)
            return q

        def _do_lrc_search(q: str):
            msg, matches = search_lrclib_matches(q)
            keys = list(matches.keys())
            first_key = keys[0] if keys else None
            first_lyrics = matches[first_key] if first_key else ""
            return matches, gr.update(choices=keys, value=first_key), first_lyrics, msg

        def _do_lrc_pick(choice: Optional[str], matches: dict):
            if choice and choice in matches:
                return matches[choice], f"Loaded lyrics: {choice}"
            return "", "Ready — paste lyrics or search again."

        def _do_lrc_clear():
            return {}, gr.update(choices=[], value=None), "", "Cleared lyrics."

        def _apply_voice_preset(preset_label: str):
            return VOICE_RANGE_PRESETS.get(preset_label, (65.0, 1400.0))

        def _on_recent_pick(p: Optional[str]):
            path_str = p or ""
            _save_state(last_ustx_path=path_str)
            off_str = ""
            if path_str:
                cand_off = Path(path_str).parent / "off_vocal.wav"
                if cand_off.exists():
                    off_str = str(cand_off.resolve())
            return path_str, off_str

        def _on_autofind_automix(ustx_str: str):
            found_v = find_latest_rendered_wav(ustx_str)
            v_str = str(found_v) if found_v else ""
            o_str = ""
            clean = (ustx_str or "").strip().strip('"')
            if clean:
                cand_off = Path(clean).parent / "off_vocal.wav"
                if cand_off.exists():
                    o_str = str(cand_off.resolve())
            if v_str and o_str:
                return v_str, o_str, f"Found vocal ({Path(v_str).name}) + off_vocal.wav!"
            if v_str:
                return v_str, o_str, f"Found vocal ({Path(v_str).name})."
            return v_str, o_str, "No rendered vocal .wav found yet in project folder."

        song_in.change(_on_song_drop, inputs=[song_in], outputs=[lrc_query])
        lrc_btn.click(_do_lrc_search, inputs=[lrc_query], outputs=[lrc_matches_state, lrc_picker, lyrics_box, t1_status])
        lrc_picker.change(_do_lrc_pick, inputs=[lrc_picker, lrc_matches_state], outputs=[lyrics_box, t1_status])
        lrc_clear_btn.click(_do_lrc_clear, inputs=[], outputs=[lrc_matches_state, lrc_picker, lyrics_box, t1_status])
        voice_preset_dd.change(_apply_voice_preset, inputs=[voice_preset_dd], outputs=[fmin_sl, fmax_sl])

        out_browse_btn.click(
            lambda d: _browse_folder_dialog(d, "Select Output Folder", "output_dir"),
            inputs=[out_dir_in],
            outputs=[out_dir_in, t1_status],
        )
        ds_cli_browse_btn.click(
            lambda d: _browse_folder_dialog(d, "Select OpenUtau-Chiaki Folder", "openutau_cli_path"),
            inputs=[ds_cli_in],
            outputs=[ds_cli_in, t1_status],
        )
        ds_cli_detect_btn.click(
            _ui_detect_openutau_cli,
            inputs=[ds_cli_in],
            outputs=[ds_cli_in, ds_singer_dd, t1_status],
        )

        run_btn.click(
            _ui_run_studio,
            inputs=[
                song_in,
                lyrics_box,
                export_ust_cb,
                export_svp_cb,
                auto_render_ds_cb,
                out_dir_in,
                ds_cli_in,
                ds_singer_dd,
                ds_pitch_mode_dd,
                ds_steps_sl,
                studio_am_preset_dd,
                voice_preset_dd,
                phon_dd,
                const_bpm_cb,
                tempo_scale_dd,
                keep_backing_cb,
                karaoke_cb,
                keep_adlibs_cb,
                fmin_sl,
                fmax_sl,
                f0_backend_dd,
                note_extractor_dd,
                lyric_aligner_dd,
                deecho_cb,
                pcenter_cb,
                expr_strength_sl,
                expr_preset_dd,
            ],
            outputs=[
                t1_status,
                t1_report,
                t1_notify,
                t1_mix_audio,
                t1_vocal_audio,
                t1_ref_audio,
                t1_qa_diff,
                active_ustx_state,
                recent_dd,
                am_off_path,
                am_vocal_path,
            ],
        )
        t1_render_ds_btn.click(
            _ui_render_diffsinger_now,
            inputs=[active_ustx_state, ds_cli_in, ds_singer_dd, ds_pitch_mode_dd, ds_steps_sl, studio_am_preset_dd],
            outputs=[
                t1_status,
                t1_notify,
                t1_mix_audio,
                t1_vocal_audio,
                t1_ref_audio,
                t1_qa_diff,
                am_vocal_path,
            ],
        )
        t1_open_btn.click(_open_in_explorer, inputs=[active_ustx_state], outputs=[t1_status])

        # Tab 2 callbacks
        recent_dd.change(_on_recent_pick, inputs=[recent_dd], outputs=[active_ustx_state, am_off_path])
        refresh_btn.click(
            lambda d: gr.update(choices=_list_recent_ustx(Path(d) if d else None)),
            inputs=[out_dir_in],
            outputs=[recent_dd],
        )
        am_autofind_btn.click(_on_autofind_automix, inputs=[active_ustx_state], outputs=[am_vocal_path, am_off_path, am_status])
        am_open_btn.click(_open_in_explorer, inputs=[active_ustx_state], outputs=[am_status])
        am_run_btn.click(
            _ui_run_automix,
            inputs=[active_ustx_state, am_vocal_file, am_vocal_path, am_off_file, am_off_path, am_preset_dd, am_boost_sl],
            outputs=[am_status, am_mix_audio, am_voc_audio, am_notify],
        )

        gen_var_btn.click(
            _ui_generate_variants,
            inputs=[active_ustx_state, presets_cb, t3_svp_cb, gestalt_dd, temp_sl, intens_sl, blend_sl, vib_blend_dd, sec_sl],
            outputs=[t3_status, aud1, aud2, aud3, aud4, t3_paths, recent_dd],
        )
        t2_browse_btn.click(
            lambda d: _browse_folder_dialog(d, "Select Reference UST / USTX Folder", "last_ust_folder"),
            inputs=[ust_folder_in],
            outputs=[ust_folder_in, t2_log],
        )
        scan_btn.click(_ui_scan_ust_folder, inputs=[ust_folder_in, min_rms_sl], outputs=[t2_log])
        train_btn.click(_ui_train_gestalt, inputs=[ust_folder_in, model_name_in, epochs_sl, min_rms_sl], outputs=[t2_log, gestalt_dd])

    return demo


if __name__ == "__main__":
    app = build_ui()
    try:
        app.launch(server_name="127.0.0.1", server_port=7860, inbrowser=True)
    except OSError:
        print("[UTAScribe Studio] Port 7860 is busy — launching on the next available port...")
        app.launch(server_name="127.0.0.1", server_port=None, inbrowser=True)
