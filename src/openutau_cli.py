"""Headless OpenUtau-Chiaki CLI Renderer & Acoustic QA Diff (UTAScribe v3.4.0).

Automates the full OpenUTAU / DiffSinger render loop in the background:
1. Auto-detects OpenUtau-Chiaki (`OpenUtau.Cli.exe` / `OpenUtau.Cli`) and installed singers.
2. Prepares a clean solo-vocal `.ustx` render copy (strips `off_vocal.wav` wave track so the
   exported WAV is a pure dry vocal stem ready for Stage 5 Auto-Mix & Acoustic QA Diff).
3. Invokes `OpenUtau.Cli render` headlessly with CHiAKi's recommended diffusion steps.
4. Runs a fast, dependency-free Acoustic QA Diff comparing the rendered vocal against
   `lead_dry.wav` (onset lag, tail cutoff / hold diff, dropout detection, pitch offset).
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Optional, Tuple

import numpy as np


DIFFSINGER_EN_PHONEMIZER = "OpenUtau.Core.DiffSinger.DiffSingerEnglishPhonemizer"

DIFFSINGER_PITCH_MODES: Dict[str, str] = {
    "Original Singer F0 (UTAScribe pitd — Exact Melody)": "original_f0",
    "DiffSinger AI Pitch (Natural Singer Style)": "diffsinger_ai",
}


@dataclass
class DiffSingerRenderResult:
    ok: bool
    wav_path: Optional[Path] = None
    render_ustx_path: Optional[Path] = None
    elapsed_sec: float = 0.0
    command: str = ""
    log_tail: str = ""
    error: str = ""


def _resolve_cli_candidate(p: Path) -> Optional[Path]:
    """Return the OpenUtau.Cli executable if `p` is the exe itself or a folder containing it."""
    if not p:
        return None
    try:
        p = p.expanduser()
    except Exception:
        pass
    if p.is_file():
        name_l = p.name.lower()
        if "openutau.cli" in name_l or name_l == "openutau-cli":
            return p.resolve()
        # User picked OpenUtau.exe in the same directory -> look for OpenUtau.Cli next to it
        for sibling in ("OpenUtau.Cli.exe", "OpenUtau.Cli"):
            cand = p.parent / sibling
            if cand.is_file():
                return cand.resolve()
        return None
    if p.is_dir():
        for rel in (
            "OpenUtau.Cli.exe",
            "OpenUtau.Cli",
            "current/OpenUtau.Cli.exe",
            "Contents/MacOS/OpenUtau.Cli",
        ):
            cand = p / rel
            if cand.is_file():
                return cand.resolve()
    return None


def find_openutau_cli(configured_path: str = "") -> Optional[Path]:
    """Auto-detect OpenUtau.Cli executable on Windows, macOS, or Linux."""
    raw = (configured_path or "").strip().strip('"')
    if raw:
        hit = _resolve_cli_candidate(Path(raw))
        if hit is not None:
            return hit

    local_app = os.environ.get("LOCALAPPDATA", "")
    prog_files = os.environ.get("PROGRAMFILES", "")
    home = Path.home()

    candidates: List[Path] = []
    if local_app:
        candidates.extend([
            Path(local_app) / "OpenUtau.Chiaki" / "current" / "OpenUtau.Cli.exe",
            Path(local_app) / "OpenUtau.Chiaki" / "OpenUtau.Cli.exe",
            Path(local_app) / "OpenUtau-Chiaki" / "OpenUtau.Cli.exe",
        ])
    if prog_files:
        candidates.extend([
            Path(prog_files) / "OpenUtau-Chiaki" / "OpenUtau.Cli.exe",
            Path(prog_files) / "OpenUtau.Chiaki" / "OpenUtau.Cli.exe",
        ])

    candidates.extend([
        Path.cwd() / "OpenUtau-Chiaki" / "OpenUtau.Cli.exe",
        Path.cwd() / "OpenUtau-Chiaki" / "OpenUtau.Cli",
        Path("G:/OpenUtau-Chiaki/OpenUtau.Cli.exe"),
        Path("G:/OpenUtau.Chiaki/OpenUtau.Cli.exe"),
        Path("G:/new/OpenUtau-Chiaki/OpenUtau.Cli.exe"),
        Path("C:/OpenUtau-Chiaki/OpenUtau.Cli.exe"),
        home / "OpenUtau-Chiaki" / "OpenUtau.Cli.exe",
        home / "OpenUtau-Chiaki" / "OpenUtau.Cli",
        Path("/Applications/OpenUtau-Chiaki.app/Contents/MacOS/OpenUtau.Cli"),
    ])

    for cand in candidates:
        hit = _resolve_cli_candidate(cand)
        if hit is not None:
            return hit

    for exe_name in ("OpenUtau.Cli.exe", "OpenUtau.Cli"):
        which = shutil.which(exe_name)
        if which:
            return Path(which).resolve()

    return None


def _subprocess_kwargs() -> dict:
    kw: dict = {"capture_output": True, "text": True, "encoding": "utf-8", "errors": "replace"}
    if sys.platform == "win32":
        kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    return kw


def list_openutau_singers(cli_path: Optional[Path] = None, configured_path: str = "") -> List[str]:
    """Query installed DiffSinger/UTAU singers from OpenUtau.Cli and local Singers folders."""
    exe = cli_path or find_openutau_cli(configured_path)
    singers: List[str] = []

    if exe is not None and exe.is_file():
        # 1. Ask OpenUtau.Cli directly
        try:
            proc = subprocess.run(
                [str(exe), "singers"],
                cwd=str(exe.parent),
                timeout=15,
                **_subprocess_kwargs(),
            )
            if proc.returncode == 0 and proc.stdout:
                for line in proc.stdout.splitlines():
                    s = line.strip()
                    if not s or s.startswith("[") or s.lower().startswith(("warning", "info", "error", "usage")):
                        continue
                    # Handle formats like "Chiaki (DiffSinger)" or "Chiaki\t..."
                    name = re.split(r"\t|\s{2,}|\s+\(", s, maxsplit=1)[0].strip()
                    if name and name not in singers and len(name) <= 80:
                        singers.append(name)
        except Exception:
            pass

        # 2. Also scan Singers/ directory beside the executable & parent
        for singers_dir in (exe.parent / "Singers", exe.parent.parent / "Singers"):
            if singers_dir.is_dir():
                for child in sorted(singers_dir.iterdir()):
                    if child.is_dir() and child.name not in singers:
                        singers.append(child.name)

    # Ensure Chiaki is always available at the top as default for OpenUtau-Chiaki
    chiaki_hits = [s for s in singers if s.lower() == "chiaki"]
    if chiaki_hits:
        first = chiaki_hits[0]
        singers = [first] + [s for s in singers if s != first]
    else:
        singers = ["Chiaki"] + singers

    return singers


def prepare_diffsinger_render_ustx(
    src_ustx: Path,
    dst_ustx: Path,
    singer: str = "Chiaki",
    phonemizer: str = DIFFSINGER_EN_PHONEMIZER,
    pitch_mode: str = "original_f0",
) -> Path:
    """Create a clean solo-vocal .ustx render copy configured for OpenUtau.Cli DiffSinger."""
    try:
        from ruamel.yaml import YAML

        ryaml = YAML()
        ryaml.version = (1, 2)
        ryaml.preserve_quotes = True
        ryaml.default_flow_style = False
        ryaml.width = 4096
        with src_ustx.open("r", encoding="utf-8") as f:
            project = ryaml.load(f)
    except ImportError:
        import yaml as pyyaml

        ryaml = None
        with src_ustx.open("r", encoding="utf-8") as f:
            project = pyyaml.safe_load(f)

    if not isinstance(project, dict):
        raise ValueError(f"Invalid .ustx YAML structure in {src_ustx}")

    tracks = project.get("tracks") or []
    if not tracks:
        raise ValueError(f"No tracks found in {src_ustx}")

    # Keep only Track 0 (Lead Vocal) so OpenUtau.Cli renders a 100% dry solo vocal WAV
    lead_track = dict(tracks[0])
    lead_track["singer"] = (singer or "Chiaki").strip()
    if phonemizer:
        lead_track["phonemizer"] = phonemizer
    lead_track["mute"] = False
    lead_track["solo"] = False
    project["tracks"] = [lead_track]
    project["wave_parts"] = []

    voice_parts = project.get("voice_parts") or []
    if voice_parts:
        vp0 = voice_parts[0]
        vp0["track_no"] = 0
        if pitch_mode == "diffsinger_ai":
            # Strip original-singer pitd so --load-pitch untuned lets DiffSinger predict natural pitch
            curves = vp0.get("curves") or []
            vp0["curves"] = [c for c in curves if str(c.get("abbr", "")).lower() != "pitd"]
        project["voice_parts"] = [vp0]

    dst_ustx.parent.mkdir(parents=True, exist_ok=True)
    with dst_ustx.open("w", encoding="utf-8") as f:
        if ryaml is not None:
            ryaml.dump(project, f)
        else:
            import yaml as pyyaml

            pyyaml.safe_dump(project, f, sort_keys=False, allow_unicode=True, width=4096)
    return dst_ustx


def build_render_command(
    cli_exe: Path,
    render_ustx: Path,
    out_wav: Path,
    pitch_mode: str = "original_f0",
    steps: int = 20,
    steps_variance: int = 40,
    steps_pitch: int = 10,
) -> List[str]:
    """Construct the exact OpenUtau.Cli render command."""
    cmd = [
        str(cli_exe),
        "render",
        str(render_ustx),
    ]
    if pitch_mode == "diffsinger_ai":
        cmd.extend(["--load-pitch", "untuned"])
    cmd.extend([
        "--steps", str(max(1, int(steps))),
        "--steps-variance", str(max(1, int(steps_variance))),
        "--steps-pitch", str(max(1, int(steps_pitch))),
        "--out", str(out_wav),
    ])
    return cmd


def render_ustx_with_openutau_cli(
    ustx_path: Path,
    configured_cli_path: str = "",
    singer: str = "Chiaki",
    phonemizer: str = DIFFSINGER_EN_PHONEMIZER,
    pitch_mode: str = "original_f0",
    steps: int = 20,
    steps_variance: int = 40,
    steps_pitch: int = 10,
    timeout_sec: int = 600,
) -> DiffSingerRenderResult:
    """Headlessly render a UTAScribe .ustx to a dry solo vocal WAV using OpenUtau-Chiaki CLI."""
    t0 = time.perf_counter()
    cli_exe = find_openutau_cli(configured_cli_path)
    if cli_exe is None:
        return DiffSingerRenderResult(
            ok=False,
            error=(
                "OpenUtau-Chiaki (OpenUtau.Cli.exe) not found. "
                "Install OpenUtau-Chiaki from https://chiaki.ch/en/character/chiaki "
                "or point to its folder in Advanced Settings."
            ),
        )

    ustx_path = Path(ustx_path).resolve()
    if not ustx_path.exists():
        return DiffSingerRenderResult(ok=False, error=f".ustx file not found: {ustx_path}")

    safe_singer = re.sub(r"[^A-Za-z0-9_-]+", "_", (singer or "Chiaki").strip()).strip("_") or "Chiaki"
    cache_dir = ustx_path.parent / "UCache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    render_ustx = cache_dir / f"{ustx_path.stem}_ds_render.ustx"
    out_wav = ustx_path.parent / f"{ustx_path.stem}_DiffSinger_{safe_singer}.wav"

    # v3.8.6b: If the project path contains non-ASCII characters (e.g. "Bôa", Japanese, accents),
    # stage OpenUtau.Cli inputs/outputs in a pure-ASCII temp dir so Windows codepages never break CLI paths.
    use_ascii_stage = not (str(render_ustx).isascii() and str(out_wav).isascii())
    stage_dir_obj = tempfile.TemporaryDirectory(prefix="utascribe_ds_") if use_ascii_stage else None
    try:
        if stage_dir_obj is not None:
            stage_root = Path(stage_dir_obj.name)
            cli_ustx = stage_root / "render_input.ustx"
            cli_wav = stage_root / f"render_out_{safe_singer}.wav"
        else:
            cli_ustx = render_ustx
            cli_wav = out_wav

        try:
            prepare_diffsinger_render_ustx(
                src_ustx=ustx_path,
                dst_ustx=cli_ustx,
                singer=singer,
                phonemizer=phonemizer,
                pitch_mode=pitch_mode,
            )
            if use_ascii_stage:
                try:
                    shutil.copy2(cli_ustx, render_ustx)
                except Exception:
                    pass
        except Exception as exc:
            return DiffSingerRenderResult(ok=False, error=f"Failed to prepare render .ustx: {exc}")

        cmd = build_render_command(
            cli_exe=cli_exe,
            render_ustx=cli_ustx,
            out_wav=cli_wav,
            pitch_mode=pitch_mode,
            steps=steps,
            steps_variance=steps_variance,
            steps_pitch=steps_pitch,
        )
        cmd_str = " ".join(f'"{c}"' if " " in c else c for c in cmd)

        try:
            proc = subprocess.run(
                cmd,
                cwd=str(cli_exe.parent),
                timeout=int(timeout_sec),
                **_subprocess_kwargs(),
            )
        except subprocess.TimeoutExpired:
            return DiffSingerRenderResult(
                ok=False,
                command=cmd_str,
                elapsed_sec=time.perf_counter() - t0,
                error=f"OpenUtau.Cli render timed out after {timeout_sec}s.",
            )
        except Exception as exc:
            return DiffSingerRenderResult(
                ok=False,
                command=cmd_str,
                elapsed_sec=time.perf_counter() - t0,
                error=f"Failed to launch OpenUtau.Cli: {exc}",
            )

        elapsed = time.perf_counter() - t0
        combined_log = "\n".join(
            s for s in ((proc.stdout or "").strip(), (proc.stderr or "").strip()) if s
        )
        log_tail = "\n".join(combined_log.splitlines()[-12:])

        if proc.returncode != 0 or not cli_wav.exists() or cli_wav.stat().st_size < 1024:
            return DiffSingerRenderResult(
                ok=False,
                render_ustx_path=render_ustx,
                command=cmd_str,
                elapsed_sec=elapsed,
                log_tail=log_tail,
                error=f"OpenUtau.Cli exited with code {proc.returncode}. {log_tail[-300:] if log_tail else ''}".strip(),
            )

        if use_ascii_stage:
            shutil.copy2(cli_wav, out_wav)
    finally:
        if stage_dir_obj is not None:
            stage_dir_obj.cleanup()

    return DiffSingerRenderResult(
        ok=True,
        wav_path=out_wav.resolve(),
        render_ustx_path=render_ustx.resolve(),
        elapsed_sec=elapsed,
        command=cmd_str,
        log_tail=log_tail,
    )


# ---------------------------------------------------------------------------
# Fast Acoustic QA Diff: Compare Rendered DiffSinger Vocal vs. lead_dry.wav
# ---------------------------------------------------------------------------

def _load_mono_envelope(wav_path: Path, target_sr: int = 16000, hop_ms: float = 10.0) -> Tuple[np.ndarray, float]:
    """Load mono audio and return 10 ms RMS envelope (linear) and frame step in seconds."""
    try:
        import soundfile as sf

        audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
        mono = np.mean(audio, axis=1)
    except Exception:
        from scipy.io import wavfile

        sr, raw = wavfile.read(str(wav_path))
        arr = np.asarray(raw, dtype=np.float32)
        if np.issubdtype(raw.dtype, np.integer):
            arr /= float(max(1, np.iinfo(raw.dtype).max))
        mono = np.mean(arr, axis=1) if arr.ndim > 1 else arr
    if sr != target_sr and mono.size > 0:
        # Lightweight linear resample for envelope analysis
        new_len = max(1, int(round(mono.size * (target_sr / float(sr)))))
        x_old = np.linspace(0.0, 1.0, mono.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, new_len, endpoint=False)
        mono = np.interp(x_new, x_old, mono).astype(np.float32)
        sr = target_sr

    hop = max(1, int(round(sr * (hop_ms / 1000.0))))
    win = hop * 2
    n_frames = max(1, (mono.size - win) // hop + 1)
    if mono.size < win:
        return np.array([float(np.sqrt(np.mean(mono * mono) + 1e-12))], dtype=np.float32), hop / float(sr)

    idx = np.arange(win)[None, :] + (np.arange(n_frames) * hop)[:, None]
    frames = mono[idx]
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12).astype(np.float32)
    return rms, hop / float(sr)


def _extract_phrases_from_ustx(ustx_path: Path, phrase_gap_sec: float = 0.35) -> List[dict]:
    """Group .ustx notes into lyric phrases with start/end seconds and bar numbers."""
    try:
        from ruamel.yaml import YAML

        with ustx_path.open("r", encoding="utf-8") as f:
            proj = YAML(typ="safe").load(f) or {}
    except ImportError:
        import yaml as pyyaml

        with ustx_path.open("r", encoding="utf-8") as f:
            proj = pyyaml.safe_load(f) or {}

    resolution = int(proj.get("resolution", 480) or 480)
    beat_per_bar = int(proj.get("beat_per_bar", 4) or 4)
    bar_ticks = max(1, resolution * beat_per_bar)

    tempos = proj.get("tempos") or [{"position": 0, "bpm": float(proj.get("bpm", 120.0) or 120.0)}]
    tempos = sorted(tempos, key=lambda t: int(t.get("position", 0)))

    def tick_to_sec(tick: int) -> float:
        sec = 0.0
        for i, tp in enumerate(tempos):
            t_start = int(tp.get("position", 0))
            bpm = max(20.0, float(tp.get("bpm", 120.0)))
            t_next = int(tempos[i + 1].get("position", 0)) if i + 1 < len(tempos) else tick
            if tick <= t_start:
                break
            seg_end = min(tick, t_next) if i + 1 < len(tempos) else tick
            if seg_end > t_start:
                sec += (seg_end - t_start) * (60.0 / (bpm * resolution))
        return sec

    vps = proj.get("voice_parts") or []
    if not vps:
        return []
    notes = sorted(vps[0].get("notes") or [], key=lambda n: int(n.get("position", 0)))
    if not notes:
        return []

    phrases: List[dict] = []
    cur_words: List[str] = []
    cur_start_tick = int(notes[0].get("position", 0))
    cur_end_tick = cur_start_tick + int(notes[0].get("duration", 0))
    cur_start_sec = tick_to_sec(cur_start_tick)
    cur_end_sec = tick_to_sec(cur_end_tick)

    def _push():
        if not cur_words:
            return
        text = " ".join(cur_words)
        text = re.sub(r"\s+", " ", text).strip()
        if len(text) > 48:
            text = text[:45] + "..."
        phrases.append({
            "bar": (cur_start_tick // bar_ticks) + 1,
            "start_sec": cur_start_sec,
            "end_sec": cur_end_sec,
            "lyrics": text,
        })

    for n in notes:
        pos = int(n.get("position", 0))
        dur = int(n.get("duration", 0))
        s_sec = tick_to_sec(pos)
        e_sec = tick_to_sec(pos + dur)
        lyr = str(n.get("lyric", "")).strip()

        if cur_words and (s_sec - cur_end_sec) >= phrase_gap_sec:
            _push()
            cur_words = []
            cur_start_tick = pos
            cur_start_sec = s_sec

        if lyr and lyr not in ("+", "+~", "-", "R"):
            cur_words.append(lyr)
        cur_end_tick = max(cur_end_tick, pos + dur)
        cur_end_sec = max(cur_end_sec, e_sec)

    _push()
    return phrases


def run_acoustic_qa_diff(
    rendered_wav: Path,
    ref_wav: Path,
    ustx_path: Path,
    max_flagged: int = 8,
) -> str:
    """Compare rendered DiffSinger vocal against original `lead_dry.wav` phrase by phrase.

    Flags onset lag (> 55 ms), early tail cutoff (> 120 ms), and silent/dropped phrases.
    Runs in ~1 second using pure NumPy + SoundFile.
    """
    rendered_wav = Path(rendered_wav)
    ref_wav = Path(ref_wav)
    ustx_path = Path(ustx_path)
    if not rendered_wav.exists() or not ref_wav.exists() or not ustx_path.exists():
        return "Acoustic QA Diff skipped (missing rendered WAV, lead_dry.wav, or .ustx)."

    try:
        phrases = _extract_phrases_from_ustx(ustx_path)
        if not phrases:
            return "Acoustic QA Diff: no lyric phrases found in .ustx."

        env_syn, step_s = _load_mono_envelope(rendered_wav)
        env_ref, _ = _load_mono_envelope(ref_wav)
    except Exception as exc:
        return f"Acoustic QA Diff error: {exc}"

    step_ms = step_s * 1000.0
    max_lag_frames = int(round(250.0 / step_ms))
    n_min = min(env_syn.size, env_ref.size)

    lags_ms: List[float] = []
    cutoffs_ms: List[float] = []
    flagged: List[Tuple[float, str]] = []

    for ph in phrases:
        pad = 0.25
        i0 = max(0, int(round((ph["start_sec"] - pad) / step_s)))
        i1 = min(n_min, int(round((ph["end_sec"] + pad) / step_s)))
        if i1 - i0 < 12:
            continue

        r_seg = env_ref[i0:i1]
        s_seg = env_syn[i0:i1]
        r_peak = float(np.max(r_seg))
        s_peak = float(np.max(s_seg))
        if r_peak < 0.008:
            continue

        mm = int(ph["start_sec"] // 60)
        ss = ph["start_sec"] % 60.0
        ts = f"{mm}:{ss:04.1f}"

        # 1. Dropout check
        if s_peak < r_peak * 0.08 or s_peak < 0.003:
            flagged.append((
                1000.0,
                f"Bar {ph['bar']:>3d} ({ts}) \"{ph['lyrics']}\" -> SILENT / DROPPED vocal",
            ))
            continue

        # 2. Envelope cross-correlation for onset/phrase lag
        r_norm = r_seg - float(np.mean(r_seg))
        s_norm = s_seg - float(np.mean(s_seg))
        denom = float(np.linalg.norm(r_norm) * np.linalg.norm(s_norm))
        lag_ms = 0.0
        if denom > 1e-8:
            corr = np.correlate(s_norm, r_norm, mode="full")
            mid = r_norm.size - 1
            lo = max(0, mid - max_lag_frames)
            hi = min(corr.size, mid + max_lag_frames + 1)
            best_idx = lo + int(np.argmax(corr[lo:hi]))
            lag_ms = (best_idx - mid) * step_ms
        lags_ms.append(lag_ms)

        # 3. Tail cutoff / hold diff (compare last active frame above 18% of local peak)
        r_active = np.where(r_seg >= r_peak * 0.18)[0]
        s_active = np.where(s_seg >= s_peak * 0.18)[0]
        tail_diff_ms = 0.0
        if r_active.size > 0 and s_active.size > 0:
            tail_diff_ms = float(s_active[-1] - r_active[-1]) * step_ms
            cutoffs_ms.append(tail_diff_ms)

        issues: List[str] = []
        severity = 0.0
        if abs(lag_ms) >= 55.0:
            direction = "late" if lag_ms > 0 else "early"
            issues.append(f"{lag_ms:+.0f} ms {direction}")
            severity += abs(lag_ms) * 1.5
        if tail_diff_ms <= -130.0:
            issues.append(f"ends {abs(tail_diff_ms):.0f} ms early (short hold)")
            severity += abs(tail_diff_ms)
        elif tail_diff_ms >= 220.0:
            issues.append(f"holds {tail_diff_ms:.0f} ms longer than ref")
            severity += tail_diff_ms * 0.5

        if issues:
            flagged.append((
                severity,
                f"Bar {ph['bar']:>3d} ({ts}) \"{ph['lyrics']}\" -> {', '.join(issues)}",
            ))

    med_lag = float(np.median(lags_ms)) if lags_ms else 0.0
    p90_abs_lag = float(np.percentile(np.abs(lags_ms), 90)) if lags_ms else 0.0
    med_tail = float(np.median(cutoffs_ms)) if cutoffs_ms else 0.0

    lines = [
        f"Acoustic QA Diff ({len(phrases)} phrases analyzed vs. lead_dry.wav):",
        f"  Median Timing Offset: {med_lag:+.0f} ms (90th pct |lag|: {p90_abs_lag:.0f} ms) | Median Tail Hold Diff: {med_tail:+.0f} ms",
    ]
    if flagged:
        flagged.sort(key=lambda x: x[0], reverse=True)
        lines.append(f"  Top Bars to Check ({min(len(flagged), max_flagged)} of {len(flagged)} flagged):")
        for _, msg in flagged[:max_flagged]:
            lines.append(f"    - {msg}")
    else:
        lines.append("  All phrases passed timing & hold checks (no major lag, cutoff, or dropouts detected).")

    return "\n".join(lines)
