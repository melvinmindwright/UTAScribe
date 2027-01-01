"""Stage 2B (Neural): OpenVPI GAME v1.0.3 (Generative Adaptive MIDI Extractor) ONNX backend.

Attribution (CC BY-NC-SA 4.0 for pretrained GAME 1.0 weights; MIT for upstream code):
  Model: GAME 1.0 (v1.0.3 ONNX export) by Team OpenVPI (https://github.com/openvpi/GAME)
  License: Pretrained weights are CC BY-NC-SA 4.0 (non-commercial use with attribution).

Runs 100% locally via onnxruntime (already installed in UTAScribe venv3) with automatic
phrase-level silence chunking and graceful fallback to the classic F0 vibrato slicer.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Tuple
import urllib.request
import zipfile

import numpy as np
from scipy.signal import resample_poly

from .config import PipelineConfig
from .stage2_tempo_pitch import RawNote


GAME_VARIANTS: Dict[str, Dict[str, object]] = {
    "game_large": {
        "folder": "GAME-1.0.3-large-onnx",
        "zip_url": "https://github.com/openvpi/GAME/releases/download/v1.0.3/GAME-1.0.3-large-onnx.zip",
        "hf_base": "https://huggingface.co/aaatmy/game-large-onnx/resolve/main",
        "label": "GAME v1.0.3 Large (~100M)",
    },
    "game_small": {
        "folder": "GAME-1.0.3-small-onnx",
        "zip_url": "https://github.com/openvpi/GAME/releases/download/v1.0.3/GAME-1.0.3-small-onnx.zip",
        "hf_base": "https://huggingface.co/aaatmy/game-small-onnx/resolve/main",
        "label": "GAME v1.0.3 Small (~12M)",
    },
}

REQUIRED_GAME_FILES = (
    "config.json",
    "encoder.onnx",
    "dur2bd.onnx",
    "segmenter.onnx",
    "bd2dur.onnx",
    "estimator.onnx",
)

# Process-level ONNX session cache so repeated runs in Gradio Studio stay instant
_GAME_SESSION_CACHE: Dict[str, Tuple[dict, Dict[str, object]]] = {}


def _find_game_model_dir(root_dir: Path) -> Optional[Path]:
    """Locate the directory containing all 6 GAME ONNX + config files."""
    if all((root_dir / fname).is_file() for fname in REQUIRED_GAME_FILES):
        return root_dir
    if root_dir.is_dir():
        for child in root_dir.iterdir():
            if child.is_dir() and all((child / fname).is_file() for fname in REQUIRED_GAME_FILES):
                return child
    return None


def _download_file(url: str, dest: Path, label: str = "") -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "UTAScribe/3.6"})
    last_pct = -1

    def _report(blocks: int, block_size: int, total_size: int) -> None:
        nonlocal last_pct
        if total_size > 0:
            pct = int(min(100, (blocks * block_size * 100) // total_size))
            if pct >= last_pct + 20 or pct == 100:
                last_pct = pct
                mb_done = (blocks * block_size) / (1024.0 * 1024.0)
                mb_tot = total_size / (1024.0 * 1024.0)
                print(f"          [GAME Download] {label or dest.name}: {pct}% ({mb_done:.1f}/{mb_tot:.1f} MB)")

    with urllib.request.urlopen(req, timeout=180) as resp:
        total = int(resp.headers.get("Content-Length", "0") or "0")
        chunk_size = 1024 * 256
        blocks = 0
        with open(tmp, "wb") as out_f:
            while True:
                buf = resp.read(chunk_size)
                if not buf:
                    break
                out_f.write(buf)
                blocks += 1
                _report(blocks, chunk_size, total)
    tmp.replace(dest)


def ensure_game_model(variant: str, model_cache_dir: Path) -> Path:
    """Ensure OpenVPI GAME v1.0.3 ONNX files are downloaded and cached locally."""
    if variant not in GAME_VARIANTS:
        raise ValueError(f"Unknown GAME variant: {variant!r}. Expected one of {list(GAME_VARIANTS)}")

    meta = GAME_VARIANTS[variant]
    target_dir = Path(model_cache_dir) / str(meta["folder"])
    existing = _find_game_model_dir(target_dir)
    if existing is not None:
        return existing

    target_dir.mkdir(parents=True, exist_ok=True)
    zip_path = target_dir / f"{meta['folder']}.zip"
    print(f"[Stage 2B] Downloading OpenVPI {meta['label']} ONNX bundle (one-time cache)...")

    zip_ok = False
    try:
        _download_file(str(meta["zip_url"]), zip_path, label=f"{meta['folder']}.zip")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(target_dir)
        zip_path.unlink(missing_ok=True)
        existing = _find_game_model_dir(target_dir)
        if existing is not None:
            zip_ok = True
    except Exception as exc:
        print(f"          [GAME Download] GitHub release zip failed ({exc}); trying HuggingFace mirror...")
        zip_path.unlink(missing_ok=True)

    if not zip_ok:
        hf_base = str(meta["hf_base"])
        for fname in REQUIRED_GAME_FILES:
            dest = target_dir / fname
            if not dest.is_file():
                _download_file(f"{hf_base}/{fname}", dest, label=fname)
        existing = _find_game_model_dir(target_dir)

    if existing is None:
        raise RuntimeError(f"OpenVPI GAME files incomplete in {target_dir}")
    print(f"[Stage 2B] OpenVPI {meta['label']} ready at: {existing}")
    return existing


def _load_audio_mono(wav_path: Path, target_sr: int) -> np.ndarray:
    """Load WAV as mono float32 resampled to target_sr."""
    try:
        import soundfile as sf

        audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    except Exception:
        from scipy.io import wavfile

        sr, raw = wavfile.read(str(wav_path))
        if np.issubdtype(raw.dtype, np.integer):
            max_val = float(np.iinfo(raw.dtype).max)
            audio = raw.astype(np.float32) / max_val
        else:
            audio = raw.astype(np.float32)

    if audio.ndim == 2:
        audio = np.mean(audio, axis=1, dtype=np.float32)
    else:
        audio = np.asarray(audio, dtype=np.float32)

    if sr != target_sr and audio.size > 0:
        g = int(np.gcd(int(sr), int(target_sr)))
        up = int(target_sr) // g
        down = int(sr) // g
        audio = resample_poly(audio, up, down).astype(np.float32)

    return audio


def _split_into_vocal_chunks(
    audio: np.ndarray,
    sr: int,
    max_chunk_sec: float = 18.0,
    min_chunk_sec: float = 4.0,
    silence_db: float = -52.0,
    min_silence_sec: float = 0.20,
    pad_sec: float = 0.22,
) -> List[Tuple[int, int]]:
    """Split a full song vocal stem into active phrase chunks at natural silences.

    GAME's transformer segmenter cost grows faster than linearly with length, so
    chunking at silence valleys keeps inference fast (<2-5s/song) and accurate.
    """
    n_samples = int(audio.size)
    if n_samples == 0:
        return []

    hop = max(1, int(round(sr * 0.01)))  # 10 ms frames
    n_frames = max(1, n_samples // hop)
    trimmed = audio[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-12)
    rms_db = 20.0 * np.log10(rms + 1e-12)

    active = rms_db > silence_db
    if not np.any(active):
        return []

    # Bridge short pauses (< min_silence_sec) into continuous phrases
    min_sil_frames = max(1, int(round(min_silence_sec / 0.01)))
    phrases: List[Tuple[int, int]] = []
    in_seg = False
    seg_start = 0
    sil_run = 0
    for i in range(n_frames):
        if active[i]:
            if not in_seg:
                seg_start = i
                in_seg = True
            sil_run = 0
        else:
            if in_seg:
                sil_run += 1
                if sil_run >= min_sil_frames:
                    phrases.append((seg_start, i - sil_run + 1))
                    in_seg = False
                    sil_run = 0
    if in_seg:
        phrases.append((seg_start, n_frames))

    # Merge adjacent short phrases up to max_chunk_sec; split overly long phrases at quietest valley
    max_frames = int(round(max_chunk_sec / 0.01))
    min_frames = int(round(min_chunk_sec / 0.01))
    merged: List[Tuple[int, int]] = []
    for st, en in phrases:
        if merged and (en - merged[-1][0]) <= max_frames and (st - merged[-1][1]) <= int(round(1.5 / 0.01)):
            merged[-1] = (merged[-1][0], en)
        else:
            merged.append((st, en))

    final_chunks: List[Tuple[int, int]] = []
    pad_samples = int(round(pad_sec * sr))
    for st, en in merged:
        cur = st
        while (en - cur) > max_frames:
            search_lo = cur + max(min_frames, int(max_frames * 0.55))
            search_hi = min(en - min_frames, cur + max_frames)
            if search_hi <= search_lo:
                cut = cur + max_frames
            else:
                cut = int(search_lo + np.argmin(rms_db[search_lo:search_hi]))
            s0 = max(0, cur * hop - pad_samples)
            s1 = min(n_samples, cut * hop + pad_samples)
            final_chunks.append((s0, s1))
            cur = cut
        if en > cur:
            s0 = max(0, cur * hop - pad_samples)
            s1 = min(n_samples, en * hop + pad_samples)
            final_chunks.append((s0, s1))

    return final_chunks


def _preload_cuda_dlls_for_ort() -> None:
    """Expose PyTorch's bundled CUDA/cuDNN DLLs to onnxruntime on Windows when present."""
    if os.name != "nt":
        return
    try:
        import torch

        site_pkgs = Path(torch.__file__).resolve().parent.parent
        nv_root = site_pkgs / "nvidia"
        if nv_root.is_dir():
            for bin_dir in sorted(nv_root.glob("*/bin")):
                if bin_dir.is_dir():
                    os.add_dll_directory(str(bin_dir))
                    os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
        torch_lib = Path(torch.__file__).resolve().parent / "lib"
        if torch_lib.is_dir():
            os.add_dll_directory(str(torch_lib))
            os.environ["PATH"] = str(torch_lib) + os.pathsep + os.environ.get("PATH", "")
    except Exception:
        pass
    try:
        import onnxruntime as ort

        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls(cuda=True, cudnn=True)
    except Exception:
        pass


def _load_game_sessions(model_dir: Path, prefer_cuda: bool = True) -> Tuple[dict, Dict[str, object]]:
    """Load and cache the 5 GAME ONNX InferenceSessions + config.json."""
    cache_key = f"{model_dir.resolve()}::cuda={prefer_cuda}"
    if cache_key in _GAME_SESSION_CACHE:
        return _GAME_SESSION_CACHE[cache_key]

    if prefer_cuda:
        _preload_cuda_dlls_for_ort()

    import onnxruntime as ort

    cfg_data = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    avail = ort.get_available_providers()
    providers: List[str] = []
    if prefer_cuda and "CUDAExecutionProvider" in avail:
        providers.append("CUDAExecutionProvider")
    if "DmlExecutionProvider" in avail and not providers:
        providers.append("DmlExecutionProvider")
    providers.append("CPUExecutionProvider")

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    # v3.8.0: dur2bd and bd2dur are tiny (<1 ms) index/cumsum helper graphs that can
    # legitimately produce 0-width ReduceSum axes ({1, T, 0}); onnxruntime-gpu's CUDA
    # kernel rejects 0-width ReduceSum while CPUExecutionProvider handles it cleanly.
    # Keep encoder and segmenter on GPU; run dur2bd, bd2dur, and estimator on CPUExecutionProvider.
    cpu_helper_graphs = {"dur2bd", "bd2dur", "estimator"}
    sessions: Dict[str, object] = {}
    for name in ("encoder", "dur2bd", "segmenter", "bd2dur", "estimator"):
        onnx_path = str(model_dir / f"{name}.onnx")
        target_providers = ["CPUExecutionProvider"] if name in cpu_helper_graphs else providers
        try:
            sessions[name] = ort.InferenceSession(onnx_path, sess_options=opts, providers=target_providers)
        except Exception:
            sessions[name] = ort.InferenceSession(
                onnx_path, sess_options=opts, providers=["CPUExecutionProvider"]
            )

    active_ep = "CPUExecutionProvider"
    try:
        active_ep = sessions["segmenter"].get_providers()[0]
    except Exception:
        pass
    print(f"          [GAME ONNX] Active provider: {active_ep} (dur2bd/bd2dur/estimator on CPU; available: {avail})")
    _GAME_SESSION_CACHE[cache_key] = (cfg_data, sessions)
    return cfg_data, sessions


def _run_sess_by_name(sess: object, available_tensors: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Run an ONNX session by matching its declared input names to available_tensors."""
    feed: Dict[str, np.ndarray] = {}
    for inp in sess.get_inputs():
        name = inp.name
        val = available_tensors.get(name)
        if val is None:
            # Handle minor naming aliases across GAME ONNX exports
            aliases = {
                "known_durations": "durations",
                "durations": "known_durations",
                "known_boundaries": "boundaries",
                "prev_boundaries": "known_boundaries",
            }
            alt = aliases.get(name)
            if alt and alt in available_tensors:
                val = available_tensors[alt]
        if val is None:
            raise KeyError(
                f"GAME ONNX input {name!r} not found in available tensors {list(available_tensors.keys())}"
            )
        # Match scalar vs 1D shape if needed
        arr = np.asarray(val)
        expected_rank = len(inp.shape) if inp.shape is not None else arr.ndim
        if expected_rank == 0 and arr.ndim > 0 and arr.size == 1:
            arr = arr.reshape(())
        elif expected_rank == 2 and arr.ndim == 1:
            arr = arr.reshape(1, -1)
        elif expected_rank == 1 and arr.ndim == 0:
            arr = arr.reshape(1)
        # Cast to declared ONNX dtype when unambiguous
        t_str = str(inp.type)
        if "float" in t_str and arr.dtype != np.float32:
            arr = arr.astype(np.float32)
        elif "int64" in t_str and arr.dtype != np.int64:
            arr = arr.astype(np.int64)
        elif "bool" in t_str and arr.dtype != np.bool_:
            arr = arr.astype(np.bool_)
        feed[name] = arr

    out_names = [o.name for o in sess.get_outputs()]
    out_vals = sess.run(out_names, feed)
    return dict(zip(out_names, out_vals))


def _infer_chunk_notes(
    chunk_audio: np.ndarray,
    chunk_start_sec: float,
    sr: int,
    cfg_data: dict,
    sessions: Dict[str, object],
    language: str,
    cfg: PipelineConfig,
    nsteps: int = 8,
    seg_threshold: float = 0.2,
    seg_radius: int = 2,
    est_threshold: float = 0.2,
) -> List[RawNote]:
    """Run GAME 5-graph ONNX inference on one mono vocal chunk."""
    dur_sec = float(chunk_audio.size) / float(sr)
    if dur_sec < 0.08:
        return []

    # v3.8.3: Gently lift quiet/whispered vocal chunks so GAME's encoder can detect soft singing
    chunk_work = chunk_audio.astype(np.float32, copy=True)
    chunk_peak = float(np.max(np.abs(chunk_work))) if chunk_work.size > 0 else 0.0
    if 0.002 < chunk_peak < 0.15:
        chunk_work *= min(4.0, 0.30 / chunk_peak)
    waveform = chunk_work[None, :]  # [1, L]
    duration = np.array([dur_sec], dtype=np.float32)    # [1]

    # 1. Encoder: waveform -> x_seg, x_est, maskT
    enc_out = _run_sess_by_name(sessions["encoder"], {"waveform": waveform, "duration": duration})
    x_seg = enc_out["x_seg"]
    x_est = enc_out["x_est"]
    maskT = enc_out["maskT"].astype(np.bool_)

    # 2. dur2bd: no pre-defined interior boundaries -> pass full chunk duration [1, 1]
    known_durations = np.array([[dur_sec]], dtype=np.float32)
    d2b_out = _run_sess_by_name(
        sessions["dur2bd"],
        {"known_durations": known_durations, "durations": known_durations, "maskT": maskT},
    )
    known_boundaries = next(iter(d2b_out.values())).astype(np.bool_)

    # 3. Segmenter: D3PM sampling loop (t in [0, 1))
    languages_map = cfg_data.get("languages") or {}
    lang_id = int(languages_map.get(language, languages_map.get("en", 0)))
    lang_arr = np.array([lang_id], dtype=np.int64)
    supports_loop = bool(cfg_data.get("loop", True))
    seg_thresh_arr = np.array(seg_threshold, dtype=np.float32)
    seg_rad_arr = np.array(seg_radius, dtype=np.int64)

    boundaries = known_boundaries
    steps_to_run = max(1, int(nsteps)) if supports_loop else 1
    for step_idx in range(steps_to_run):
        t_val = np.array([step_idx / float(steps_to_run)], dtype=np.float32)
        seg_out = _run_sess_by_name(
            sessions["segmenter"],
            {
                "x_seg": x_seg,
                "language": lang_arr,
                "known_boundaries": known_boundaries,
                "prev_boundaries": boundaries,
                "maskT": maskT,
                "t": t_val,
                "threshold": seg_thresh_arr,
                "radius": seg_rad_arr,
            },
        )
        boundaries = seg_out.get("boundaries", next(iter(seg_out.values()))).astype(np.bool_)

    # 4. bd2dur: boundaries -> durations [1, N], maskN [1, N]
    if boundaries.size == 0 or not np.any(boundaries) or not np.any(maskT):
        return []
    b2d_out = _run_sess_by_name(sessions["bd2dur"], {"boundaries": boundaries, "maskT": maskT})
    durations = b2d_out["durations"]
    maskN = b2d_out["maskN"].astype(np.bool_)
    if durations.size == 0 or maskN.size == 0 or not np.any(maskN):
        return []

    # 5. Estimator: note pitches (MIDI semitones) & presence flags
    est_out = _run_sess_by_name(
        sessions["estimator"],
        {
            "x_est": x_est,
            "boundaries": boundaries,
            "maskT": maskT,
            "maskN": maskN,
            "threshold": np.array(est_threshold, dtype=np.float32),
        },
    )
    presence = est_out["presence"].astype(np.bool_)
    scores = est_out["scores"].astype(np.float32)

    # Decode into global RawNote events
    min_dur_sec = max(0.035, cfg.min_note_ms / 1000.0)
    fmin_midi = int(np.floor(69.0 + 12.0 * np.log2(max(20.0, cfg.fmin_hz) / 440.0)))
    fmax_midi = int(np.ceil(69.0 + 12.0 * np.log2(max(20.0, cfg.fmax_hz) / 440.0)))

    notes: List[RawNote] = []
    t_cursor = 0.0
    n_slots = int(durations.shape[-1])
    for k in range(n_slots):
        if not bool(maskN[0, k]):
            break
        d_k = float(durations[0, k])
        n_start = chunk_start_sec + t_cursor
        n_end = chunk_start_sec + t_cursor + d_k
        t_cursor += d_k

        if not bool(presence[0, k]):
            continue
        if d_k < min_dur_sec:
            continue
        score_k = float(scores[0, k])
        if not np.isfinite(score_k) or score_k < 20.0 or score_k > 115.0:
            continue
        midi_k = int(np.clip(round(score_k), fmin_midi, fmax_midi))
        hz_k = float(440.0 * (2.0 ** ((score_k - 69.0) / 12.0)))
        notes.append(
            RawNote(
                start_sec=n_start,
                end_sec=n_end,
                midi_note=midi_k,
                pitch_hz=hz_k,
            )
        )
    return notes


def _game_cache_path(dry_vocal_wav: Path, variant: str, language: str, cache_dir: Optional[Path]) -> Optional[Path]:
    base = cache_dir if cache_dir is not None else dry_vocal_wav.parent
    if base is None:
        return None
    return Path(base) / f"game_notes_v2_{variant}_{language}.json"


def _load_cached_game_notes(cache_path: Optional[Path], dry_vocal_wav: Path) -> Optional[List[RawNote]]:
    if cache_path is None or not cache_path.is_file() or not dry_vocal_wav.is_file():
        return None
    try:
        st = dry_vocal_wav.stat()
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        if data.get("wav_size") == st.st_size and abs(float(data.get("wav_mtime", 0)) - st.st_mtime) < 2.0:
            raw_list = data.get("notes", [])
            if not raw_list:
                # Never reuse a poisoned 0-note cache file from a previous failed run
                return None
            return [
                RawNote(
                    start_sec=float(n["start_sec"]),
                    end_sec=float(n["end_sec"]),
                    midi_note=int(n["midi_note"]),
                    pitch_hz=float(n["pitch_hz"]),
                )
                for n in raw_list
            ]
    except Exception:
        pass
    return None


def _save_cached_game_notes(cache_path: Optional[Path], dry_vocal_wav: Path, notes: List[RawNote]) -> None:
    if cache_path is None or not dry_vocal_wav.is_file() or not notes:
        return
    try:
        st = dry_vocal_wav.stat()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "wav_size": st.st_size,
            "wav_mtime": st.st_mtime,
            "notes": [
                {
                    "start_sec": round(n.start_sec, 5),
                    "end_sec": round(n.end_sec, 5),
                    "midi_note": int(n.midi_note),
                    "pitch_hz": round(n.pitch_hz, 3),
                }
                for n in notes
            ],
        }
        cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except Exception:
        pass


def extract_notes_with_game(
    dry_vocal_wav: Path,
    cfg: PipelineConfig,
    variant: str = "game_large",
    language: str = "en",
    cache_dir: Optional[Path] = None,
) -> List[RawNote]:
    """Extract singing-oriented MIDI notes from dry_vocal_wav using OpenVPI GAME v1.0.3 ONNX."""
    t_start = time.perf_counter()
    cpath = _game_cache_path(dry_vocal_wav, variant, language, cache_dir)
    cached = _load_cached_game_notes(cpath, dry_vocal_wav)
    if cached is not None:
        print(f"          [GAME Cache] Reusing {len(cached)} cached {variant} notes ({time.perf_counter() - t_start:.2f}s).")
        return cached

    model_dir = ensure_game_model(variant, cfg.model_cache_dir)
    prefer_cuda = str(cfg.device).lower().startswith("cuda")
    cfg_data, sessions = _load_game_sessions(model_dir, prefer_cuda=prefer_cuda)

    target_sr = int(cfg_data.get("sample_rate", 44100))
    audio = _load_audio_mono(dry_vocal_wav, target_sr)
    if audio.size == 0:
        return []

    chunks = _split_into_vocal_chunks(audio, target_sr)
    if not chunks:
        return []

    all_notes: List[RawNote] = []
    for s0, s1 in chunks:
        chunk_audio = audio[s0:s1]
        chunk_start_sec = float(s0) / float(target_sr)
        try:
            chunk_notes = _infer_chunk_notes(
                chunk_audio=chunk_audio,
                chunk_start_sec=chunk_start_sec,
                sr=target_sr,
                cfg_data=cfg_data,
                sessions=sessions,
                language=language,
                cfg=cfg,
                nsteps=int(getattr(cfg, "game_nsteps", 8)),
                seg_threshold=float(getattr(cfg, "game_seg_threshold", 0.2)),
                seg_radius=int(getattr(cfg, "game_seg_radius", 2)),
                est_threshold=float(getattr(cfg, "game_est_threshold", 0.2)),
            )
            all_notes.extend(chunk_notes)
        except Exception as chunk_exc:
            err_msg = str(chunk_exc)
            if prefer_cuda and any(k in err_msg.upper() for k in ("CUDNN", "CUDA", "ORT", "ONNXRUNTIME", "CONV")):
                print(f"          [GAME ONNX] GPU kernel error ({err_msg.splitlines()[0][:120]}) -> falling back cleanly to CPUExecutionProvider...")
                prefer_cuda = False
                cfg_data, sessions = _load_game_sessions(model_dir, prefer_cuda=False)
                try:
                    chunk_notes = _infer_chunk_notes(
                        chunk_audio=chunk_audio,
                        chunk_start_sec=chunk_start_sec,
                        sr=target_sr,
                        cfg_data=cfg_data,
                        sessions=sessions,
                        language=language,
                        cfg=cfg,
                        nsteps=int(getattr(cfg, "game_nsteps", 8)),
                        seg_threshold=float(getattr(cfg, "game_seg_threshold", 0.2)),
                        seg_radius=int(getattr(cfg, "game_seg_radius", 2)),
                        est_threshold=float(getattr(cfg, "game_est_threshold", 0.2)),
                    )
                    all_notes.extend(chunk_notes)
                    continue
                except Exception as retry_exc:
                    print(f"          [GAME] CPU retry also skipped chunk at {chunk_start_sec:.1f}s ({retry_exc})")
            else:
                print(f"          [GAME] Skipped empty/problematic chunk at {chunk_start_sec:.1f}s ({chunk_exc})")

    # Sort and deduplicate any tiny overlap at chunk boundaries
    all_notes.sort(key=lambda n: (n.start_sec, n.end_sec))
    deduped: List[RawNote] = []
    for note in all_notes:
        if deduped and note.start_sec < deduped[-1].end_sec:
            prev = deduped[-1]
            # Keep non-overlapping strictly monotonic note spans
            if note.end_sec <= prev.end_sec + 0.02:
                continue
            trimmed_start = prev.end_sec
            if note.end_sec - trimmed_start >= max(0.035, cfg.min_note_ms / 1000.0):
                deduped.append(
                    RawNote(
                        start_sec=trimmed_start,
                        end_sec=note.end_sec,
                        midi_note=note.midi_note,
                        pitch_hz=note.pitch_hz,
                    )
                )
        else:
            deduped.append(note)

    _save_cached_game_notes(cpath, dry_vocal_wav, deduped)
    print(f"          [GAME ONNX] Finished {len(chunks)} chunk(s) -> {len(deduped)} notes in {time.perf_counter() - t_start:.1f}s.")
    return deduped


def recover_game_phrase_end_holds(
    game_notes: List[RawNote],
    pitch_track,
    cfg: PipelineConfig,
) -> Tuple[List[RawNote], int]:
    """Recover loud continuously voiced FCPE phrase-end holds dropped early by GAME.

    Scoped strictly to open phrase endings before >=1.50s rests (or track end) where FCPE
    remains high-confidence (>=0.85) and active relative to the note's own loudness floor.
    Stops immediately on any >80ms break or >=9st octave-harmonic reverb jump.
    """
    if not game_notes or pitch_track is None:
        return list(game_notes), 0
    ts = np.asarray(pitch_track.timestamps, dtype=np.float64)
    hz = np.asarray(pitch_track.pitch_hz, dtype=np.float64)
    cf = np.asarray(pitch_track.confidence, dtype=np.float64)
    db = np.asarray(pitch_track.loudness_db, dtype=np.float64)
    if ts.size < 10:
        return list(game_notes), 0
    audio_end = float(ts[-1])
    sorted_ns = sorted(game_notes, key=lambda n: n.start_sec)
    added_notes: List[RawNote] = []
    added_tails = 0

    for idx_n, note in enumerate(sorted_ns):
        next_start = sorted_ns[idx_n + 1].start_sec if (idx_n + 1) < len(sorted_ns) else audio_end
        if (next_start - note.end_sec) < 1.50:
            continue
        n_mask = (ts >= note.start_sec) & (ts <= note.end_sec) & (cf >= 0.50)
        if not np.any(n_mask):
            continue
        note_db = float(np.median(db[n_mask]))
        db_floor = max(note_db - 12.0, -34.0)

        t_lo = note.end_sec
        t_hi = min(note.end_sec + 2.80, next_start - 0.25)
        if t_hi - t_lo < 0.25:
            continue
        f_idx = np.where((ts >= t_lo) & (ts <= t_hi))[0]
        if f_idx.size < 10:
            continue

        valid_ts: List[float] = []
        valid_midis: List[float] = []
        break_start: Optional[float] = None
        last_good_t = t_lo
        for fi in f_idx:
            t_v = float(ts[fi])
            h_v = float(hz[fi])
            c_v = float(cf[fi])
            d_v = float(db[fi])
            if (h_v > 0.0) and (c_v >= 0.85) and (d_v >= db_floor):
                m_v = 69.0 + 12.0 * np.log2(h_v / 440.0)
                if abs(m_v - float(note.midi_note)) >= 9.0:
                    break
                valid_ts.append(t_v)
                valid_midis.append(m_v)
                last_good_t = t_v
                break_start = None
            else:
                if break_start is None:
                    break_start = t_v
                if (t_v - break_start) > 0.08:
                    break

        if not valid_ts or (last_good_t - t_lo) < 0.25:
            continue

        v_ts = np.asarray(valid_ts, dtype=np.float64)
        v_m = np.round(np.asarray(valid_midis, dtype=np.float64)).astype(int)
        if v_m.size >= 11:
            pad_m = np.pad(v_m, 5, mode="edge")
            v_m = np.array([int(np.median(pad_m[k : k + 11])) for k in range(v_m.size)], dtype=int)

        segs: List[List[float]] = []
        cur_s = t_lo
        cur_p = int(v_m[0])
        for k in range(1, v_m.size):
            if int(v_m[k]) != cur_p:
                t_chg = float(v_ts[k])
                if t_chg - cur_s >= 0.14:
                    segs.append([cur_s, t_chg, cur_p])
                    cur_s = t_chg
                    cur_p = int(v_m[k])
                else:
                    cur_p = int(v_m[k])
        if last_good_t - cur_s >= 0.12:
            segs.append([cur_s, last_good_t, cur_p])
        elif segs:
            segs[-1][1] = last_good_t

        merged_s: List[List[float]] = []
        for sg in segs:
            if merged_s and int(merged_s[-1][2]) == int(sg[2]):
                merged_s[-1][1] = sg[1]
            else:
                merged_s.append(sg)
        while len(merged_s) > 3:
            si_min = min(range(len(merged_s)), key=lambda k: merged_s[k][1] - merged_s[k][0])
            if si_min > 0:
                merged_s[si_min - 1][1] = merged_s[si_min][1]
                merged_s.pop(si_min)
            else:
                merged_s[1][0] = merged_s[0][0]
                merged_s.pop(0)

        for s0, s1, pm in merged_s:
            if s1 - s0 >= 0.10:
                pm_i = int(pm)
                hz_m = float(440.0 * (2.0 ** ((pm_i - 69.0) / 12.0)))
                added_notes.append(
                    RawNote(
                        start_sec=round(float(s0), 5),
                        end_sec=round(float(s1), 5),
                        midi_note=pm_i,
                        pitch_hz=round(hz_m, 3),
                    )
                )
        if merged_s:
            added_tails += 1

    if not added_notes:
        return list(sorted_ns), 0
    return sorted(sorted_ns + added_notes, key=lambda n: (n.start_sec, n.end_sec)), added_tails
