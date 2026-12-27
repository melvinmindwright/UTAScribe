"""Fast 1-click vocal-pitch preview synthesizer mixed over off_vocal.wav."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from .stage2_tempo_pitch import TempoPoint, TimeAxis
from .ust_parser import FRAMES_PER_NOTE, parse_ustx_file


def render_audition_preview(
    ustx_path: Path,
    out_wav: Path,
    off_vocal_wav: Optional[Path] = None,
    sample_rate: int = 24000,
    max_seconds: float = 90.0,
) -> Path:
    """Synthesize a warm vocal-formant guide track following exact notes + pitd curve."""
    from ruamel.yaml import YAML
    import soundfile as sf

    yaml = YAML(typ="safe")
    lines = [ln for ln in ustx_path.read_text(encoding="utf-8").splitlines() if not ln.startswith("%YAML")]
    data = yaml.load("\n".join(lines))

    tempos_raw = data.get("tempos") or [{"position": 0, "bpm": data.get("bpm", 120.0)}]
    tempos = [TempoPoint(int(t["position"]), float(t["bpm"])) for t in tempos_raw]
    axis = TimeAxis(tempos, resolution=int(data.get("resolution", 480)))

    notes = parse_ustx_file(ustx_path)
    if not notes:
        raise ValueError(f"No notes found in {ustx_path}")

    song_end_sec = min(
        max_seconds,
        max(axis.tick_to_sec(n.position_tick + n.duration_tick) for n in notes) + 1.0,
    )
    n_samples = int(song_end_sec * sample_rate)
    vocal_buf = np.zeros(n_samples, dtype=np.float32)

    for note in notes:
        t0 = axis.tick_to_sec(note.position_tick)
        t1 = axis.tick_to_sec(note.position_tick + note.duration_tick)
        if t0 >= song_end_sec:
            continue
        t1 = min(t1, song_end_sec)
        i0 = int(t0 * sample_rate)
        i1 = int(t1 * sample_rate)
        count = i1 - i0
        if count <= 16:
            continue

        # Interpolate per-note pitd cents to audio sample rate
        cents = np.interp(
            np.linspace(0, FRAMES_PER_NOTE - 1, count),
            np.arange(FRAMES_PER_NOTE),
            note.pitd_rel,
        )
        midi_curve = note.tone + (cents / 100.0)
        freq_hz = 440.0 * (2.0 ** ((midi_curve - 69.0) / 12.0))
        phase = np.cumsum(2.0 * np.pi * freq_hz / sample_rate)

        # Warm vocal-like harmonic blend (fundamental + 2nd + 3rd harmonics)
        sig = (
            0.60 * np.sin(phase)
            + 0.28 * np.sin(2.0 * phase)
            + 0.12 * np.sin(3.0 * phase)
        ).astype(np.float32)

        # Smooth 15ms attack/release envelope
        fade = min(int(0.015 * sample_rate), count // 3)
        if fade > 1:
            sig[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
            sig[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)

        vocal_buf[i0:i1] += sig * 0.45

    mix = vocal_buf
    # Auto-locate off_vocal.wav next to .ustx if not explicitly passed
    if off_vocal_wav is None:
        candidate = ustx_path.parent / "off_vocal.wav"
        if candidate.exists():
            off_vocal_wav = candidate

    if off_vocal_wav is not None and off_vocal_wav.exists():
        bg, bg_sr = sf.read(str(off_vocal_wav), dtype="float32", always_2d=True)
        bg_mono = bg.mean(axis=1)
        if bg_sr != sample_rate:
            # Fast linear resample for preview playback
            new_len = int(len(bg_mono) * (sample_rate / float(bg_sr)))
            bg_mono = np.interp(
                np.linspace(0, len(bg_mono) - 1, new_len),
                np.arange(len(bg_mono)),
                bg_mono,
            ).astype(np.float32)
        bg_slice = bg_mono[:n_samples]
        if len(bg_slice) < n_samples:
            bg_slice = np.pad(bg_slice, (0, n_samples - len(bg_slice)))
        mix = (bg_slice * 0.40) + (vocal_buf * 0.85)

    peak = float(np.max(np.abs(mix))) if mix.size else 1.0
    if peak > 0.95:
        mix = mix / peak * 0.92

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), mix, sample_rate)
    return out_wav
