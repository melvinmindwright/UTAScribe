"""Stage 4A: Faithful OpenUTAU .ustx (YAML 1.2 + DiffSinger 4-Lane Curves) & Legacy .ust Exporter."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import UTASCRIBE_VERSION, PipelineConfig
from .stage2_tempo_pitch import PitchTrack, TimeAxis, hz_to_midi_float
from .stage3_align import AlignedNote


def _gaussian_smooth_1d(vals: np.ndarray, sigma: float) -> np.ndarray:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size < 3 or sigma <= 0.0:
        return arr
    radius = max(1, int(round(2.5 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (x / float(sigma)) ** 2)
    kernel /= float(np.sum(kernel))
    padded = np.pad(arr, (radius, radius), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _rdp_simplify(xs: List[int], ys: List[int], epsilon: float) -> Tuple[List[int], List[int]]:
    if len(xs) <= 2 or epsilon <= 0.0:
        return xs, ys

    pts = np.column_stack((np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)))

    def _recurse(start: int, end: int, keep: List[int]) -> None:
        if end <= start + 1:
            return
        a = pts[start]
        b = pts[end]
        ab = b - a
        ab_len = float(np.hypot(ab[0], ab[1]))
        if ab_len == 0.0:
            dists = np.hypot(pts[start + 1 : end, 0] - a[0], pts[start + 1 : end, 1] - a[1])
        else:
            t = np.clip(((pts[start + 1 : end] - a) @ ab) / (ab_len * ab_len), 0.0, 1.0)
            proj = a + t[:, None] * ab
            dists = np.abs(pts[start + 1 : end, 1] - proj[:, 1])
        rel_idx = int(np.argmax(dists))
        max_dist = float(dists[rel_idx])
        if max_dist > epsilon:
            mid = start + 1 + rel_idx
            _recurse(start, mid, keep)
            keep.append(mid)
            _recurse(mid, end, keep)

    indices = [0]
    _recurse(0, len(xs) - 1, indices)
    indices.append(len(xs) - 1)
    indices = sorted(set(indices))
    return [xs[i] for i in indices], [ys[i] for i in indices]


def build_pitd_curve(
    pitch_track: PitchTrack,
    notes: List[AlignedNote],
    time_axis: TimeAxis,
    cfg: PipelineConfig,
) -> Tuple[List[int], List[int]]:
    if not notes or pitch_track.timestamps.size == 0:
        return [], []

    xs: List[int] = []
    ys: List[int] = []
    max_c = int(max(100, cfg.pitd_max_cents))

    for n_idx, note in enumerate(notes):
        mask = (
            (pitch_track.timestamps >= note.start_sec)
            & (pitch_track.timestamps <= note.end_sec)
            & (pitch_track.confidence >= cfg.f0_confidence_threshold)
            & (pitch_track.pitch_hz > 0.0)
        )
        idxs = np.where(mask)[0]
        if idxs.size == 0:
            continue

        prev_gap = (
            note.position_tick - (notes[n_idx - 1].position_tick + notes[n_idx - 1].duration_tick)
            if n_idx > 0
            else 9999
        )
        next_gap = (
            notes[n_idx + 1].position_tick - (note.position_tick + note.duration_tick)
            if n_idx + 1 < len(notes)
            else 9999
        )

        lead_tick = max(0, note.position_tick - 10)
        if prev_gap > 80 and (not xs or lead_tick > xs[-1]):
            xs.append(lead_tick)
            ys.append(0)

        raw_ticks: List[int] = []
        raw_cents: List[float] = []
        for i in idxs:
            tick = time_axis.sec_to_tick(float(pitch_track.timestamps[i]))
            if xs and tick <= xs[-1]:
                continue
            if raw_ticks and tick <= raw_ticks[-1]:
                continue
            midi_f = hz_to_midi_float(float(pitch_track.pitch_hz[i]))
            cents = float(np.clip((midi_f - note.tone) * 100.0, -max_c, max_c))
            raw_ticks.append(tick)
            raw_cents.append(cents)

        if not raw_ticks:
            continue

        smoothed = _gaussian_smooth_1d(np.asarray(raw_cents, dtype=np.float64), sigma=cfg.pitd_smooth_sigma)
        clamped: List[int] = [int(round(smoothed[0]))]
        for val in smoothed[1:]:
            prev_v = clamped[-1]
            delta = float(val) - float(prev_v)
            if abs(delta) > 65.0:
                val = prev_v + np.sign(delta) * 65.0
            clamped.append(int(round(np.clip(val, -max_c, max_c))))

        s_xs, s_ys = _rdp_simplify(raw_ticks, clamped, epsilon=cfg.pitd_simplify_epsilon_cents)
        xs.extend(s_xs)
        ys.extend(s_ys)

        tail_tick = note.position_tick + note.duration_tick
        if next_gap > 80 and (not xs or tail_tick > xs[-1]):
            xs.append(tail_tick)
            ys.append(0)

    mono_xs: List[int] = []
    mono_ys: List[int] = []
    for x, y in zip(xs, ys):
        xi = int(x)
        yi = int(y)
        if mono_xs:
            if xi <= mono_xs[-1]:
                continue
            dt = xi - mono_xs[-1]
            if dt <= 60:
                max_step = max(65.0, (dt / 15.0) * 65.0)
                dy = yi - mono_ys[-1]
                if abs(dy) > max_step:
                    yi = int(round(np.clip(mono_ys[-1] + np.sign(dy) * max_step, -max_c, max_c)))
        mono_xs.append(xi)
        mono_ys.append(yi)
    return mono_xs, mono_ys


def build_dyn_curve(
    pitch_track: PitchTrack,
    notes: List[AlignedNote],
    time_axis: TimeAxis,
    cfg: PipelineConfig,
) -> Tuple[List[int], List[int]]:
    if not cfg.enable_dyn_curve or not notes or pitch_track.loudness_db.size == 0:
        return [], []

    voiced_mask = (pitch_track.confidence >= cfg.f0_confidence_threshold) & (
        pitch_track.loudness_db > -65.0
    )
    if not np.any(voiced_mask):
        return [], []

    ref_db = float(np.percentile(pitch_track.loudness_db[voiced_mask], 70))

    xs: List[int] = []
    ys: List[int] = []

    for n_idx, note in enumerate(notes):
        mask = (pitch_track.timestamps >= note.start_sec) & (pitch_track.timestamps <= note.end_sec)
        idxs = np.where(mask)[0]
        if idxs.size == 0:
            continue

        raw_ticks: List[int] = []
        raw_dyn: List[float] = []
        for i in idxs:
            tick = time_axis.sec_to_tick(float(pitch_track.timestamps[i]))
            if xs and tick <= xs[-1]:
                continue
            if raw_ticks and tick <= raw_ticks[-1]:
                continue
            db_val = float(pitch_track.loudness_db[i])
            dyn_val = float(np.clip((db_val - ref_db) * 5.0, -180.0, 60.0))
            raw_ticks.append(tick)
            raw_dyn.append(dyn_val)

        if not raw_ticks:
            continue

        smoothed = _gaussian_smooth_1d(np.asarray(raw_dyn, dtype=np.float64), sigma=3.0)

        next_gap = (
            notes[n_idx + 1].position_tick - (note.position_tick + note.duration_tick)
            if n_idx + 1 < len(notes)
            else 9999
        )
        if next_gap > 120 and smoothed.size >= 6:
            # v3.5.1: Gentle release taper (last 10%, -18 max) so DiffSinger keeps phrase-final syllables crisp
            tail_n = max(1, smoothed.size // 10)
            taper = np.linspace(0.0, -18.0, tail_n)
            smoothed[-tail_n:] = np.clip(smoothed[-tail_n:] + taper, -160.0, 60.0)

        seg_ys = [int(round(v)) for v in smoothed]
        s_xs, s_ys = _rdp_simplify(raw_ticks, seg_ys, epsilon=6.0)
        xs.extend(s_xs)
        ys.extend(s_ys)

        if next_gap > 120:
            tail_tick = note.position_tick + note.duration_tick
            if not xs or tail_tick > xs[-1]:
                last_dyn = s_ys[-1] if s_ys else 0
                xs.append(tail_tick)
                ys.append(int(max(-80, last_dyn - 15)))

    mono_xs: List[int] = []
    mono_ys: List[int] = []
    for x, y in zip(xs, ys):
        xi = int(x)
        yi = int(y)
        if mono_xs:
            if xi <= mono_xs[-1]:
                continue
            dt = xi - mono_xs[-1]
            if dt <= 60:
                max_step = max(40.0, (dt / 15.0) * 40.0)
                dy = yi - mono_ys[-1]
                if abs(dy) > max_step:
                    yi = int(round(np.clip(mono_ys[-1] + np.sign(dy) * max_step, -200, 60)))
        mono_xs.append(xi)
        mono_ys.append(yi)
    return mono_xs, mono_ys


def _default_expressions() -> Dict[str, dict]:
    return {
        "dyn": {"name": "dynamics (curve)", "abbr": "dyn", "type": "Curve", "min": -240, "max": 120, "default_value": 0, "is_flag": False, "flag": ""},
        "pitd": {"name": "pitch deviation (curve)", "abbr": "pitd", "type": "Curve", "min": -1200, "max": 1200, "default_value": 0, "is_flag": False, "flag": ""},
        "tenc": {"name": "tension (curve)", "abbr": "tenc", "type": "Curve", "min": -100, "max": 100, "default_value": 0, "is_flag": False, "flag": ""},
        "brec": {"name": "breathiness (curve)", "abbr": "brec", "type": "Curve", "min": -100, "max": 100, "default_value": 0, "is_flag": False, "flag": ""},
        "voic": {"name": "voicing (curve)", "abbr": "voic", "type": "Curve", "min": 0, "max": 100, "default_value": 100, "is_flag": False, "flag": ""},
        "genc": {"name": "gender (curve)", "abbr": "genc", "type": "Curve", "min": -100, "max": 100, "default_value": 0, "is_flag": False, "flag": ""},
        "clr": {"name": "voice color", "abbr": "clr", "type": "Options", "min": 0, "max": -1, "default_value": 0, "is_flag": False, "options": []},
        "eng": {"name": "resampler engine", "abbr": "eng", "type": "Options", "min": 0, "max": 1, "default_value": 0, "is_flag": False, "options": ["", "worldline"]},
        "vel": {"name": "velocity", "abbr": "vel", "type": "Numerical", "min": 0, "max": 200, "default_value": 100, "is_flag": False, "flag": ""},
        "vol": {"name": "volume", "abbr": "vol", "type": "Numerical", "min": 0, "max": 200, "default_value": 100, "is_flag": False, "flag": ""},
        "atk": {"name": "attack", "abbr": "atk", "type": "Numerical", "min": 0, "max": 200, "default_value": 100, "is_flag": False, "flag": ""},
        "dec": {"name": "decay", "abbr": "dec", "type": "Numerical", "min": 0, "max": 100, "default_value": 0, "is_flag": False, "flag": ""},
        "gen": {"name": "gender", "abbr": "gen", "type": "Numerical", "min": -100, "max": 100, "default_value": 0, "is_flag": True, "flag": "g"},
        "bre": {"name": "breath", "abbr": "bre", "type": "Numerical", "min": 0, "max": 100, "default_value": 0, "is_flag": True, "flag": "B"},
        "lpf": {"name": "lowpass", "abbr": "lpf", "type": "Numerical", "min": 0, "max": 100, "default_value": 0, "is_flag": True, "flag": "H"},
        "mod": {"name": "modulation", "abbr": "mod", "type": "Numerical", "min": 0, "max": 100, "default_value": 0, "is_flag": False, "flag": ""},
        "alt": {"name": "alternate", "abbr": "alt", "type": "Numerical", "min": 0, "max": 16, "default_value": 0, "is_flag": False, "flag": ""},
        "shft": {"name": "tone shift", "abbr": "shft", "type": "Numerical", "min": -36, "max": 36, "default_value": 0, "is_flag": False, "flag": ""},
    }


def write_ustx(
    output_ustx: Path,
    project_name: str,
    notes: List[AlignedNote],
    pitd_xs: List[int],
    pitd_ys: List[int],
    time_axis: TimeAxis,
    cfg: PipelineConfig,
    off_vocal_wav: Optional[Path] = None,
    off_vocal_duration_ms: float = 0.0,
    dyn_xs: Optional[List[int]] = None,
    dyn_ys: Optional[List[int]] = None,
    extra_curves: Optional[Dict[str, Tuple[List[int], List[int]]]] = None,
) -> Path:
    """Serialize a valid OpenUTAU .ustx (YAML 1.2) project file with DiffSinger 4-lane curves."""
    from ruamel.yaml import YAML

    total_ticks = max((n.position_tick + n.duration_tick for n in notes), default=1920)
    last_m = time_axis.meters[-1]
    bar_ticks = last_m.numerator * ((cfg.resolution * 4) // last_m.denominator)
    part_duration = ((total_ticks // bar_ticks) + 2) * bar_ticks

    tracks = [
        {
            "phonemizer": cfg.phonemizer,
            "renderer_settings": {},
            "track_name": f"Lead Vocal (UTAScribe v{UTASCRIBE_VERSION})",
            "track_color": "Blue",
            "mute": False,
            "solo": False,
            "volume": 0.0,
            "pan": 0.0,
            "voice_color_names": [""],
        }
    ]

    wave_parts = []
    if off_vocal_wav is not None and off_vocal_wav.exists():
        tracks.append(
            {
                "phonemizer": "OpenUtau.Core.DefaultPhonemizer",
                "renderer_settings": {},
                "track_name": "Off-Vocal (Mel-Band RoFormer)",
                "track_color": "Green",
                "mute": False,
                "solo": False,
                "volume": -3.0,
                "pan": 0.0,
                "voice_color_names": [""],
            }
        )
        try:
            rel_path = str(off_vocal_wav.relative_to(output_ustx.parent))
        except ValueError:
            rel_path = off_vocal_wav.name
        wave_parts.append(
            {
                "name": off_vocal_wav.stem,
                "comment": "",
                "track_no": 1,
                "position": 0,
                "relative_path": rel_path,
                "file_duration_ms": round(off_vocal_duration_ms, 2),
                "skip_ms": 0.0,
                "trim_ms": 0.0,
            }
        )

    ustx_notes = []
    for n in notes:
        ustx_notes.append(
            {
                "position": int(n.position_tick),
                "duration": int(n.duration_tick),
                "tone": int(n.tone),
                "lyric": n.lyric,
                "pitch": {
                    "data": [
                        {"x": -40.0, "y": 0.0, "shape": "io"},
                        {"x": 40.0, "y": 0.0, "shape": "io"},
                    ],
                    "snap_first": True,
                },
                "vibrato": {
                    "length": 0.0,
                    "period": 175.0,
                    "depth": 25.0,
                    "in": 10.0,
                    "out": 10.0,
                    "shift": 0.0,
                    "drift": 0.0,
                    "vol_link": 0.0,
                },
                "phoneme_expressions": [],
                "phoneme_overrides": [],
            }
        )

    curves = []
    if pitd_xs and pitd_ys:
        curves.append({"xs": pitd_xs, "ys": pitd_ys, "abbr": "pitd"})
    if dyn_xs and dyn_ys:
        curves.append({"xs": dyn_xs, "ys": dyn_ys, "abbr": "dyn"})
    if extra_curves:
        for abbr in ("tenc", "brec", "voic", "genc"):
            pair = extra_curves.get(abbr)
            if pair and pair[0] and pair[1]:
                curves.append({"xs": list(pair[0]), "ys": list(pair[1]), "abbr": abbr})

    project = {
        "name": project_name,
        "comment": "Generated by UTAScribe (Local GPU Acoustic Engine)",
        "output_dir": "Vocal",
        "cache_dir": "UCache",
        "ustx_version": "0.6",
        "resolution": cfg.resolution,
        "bpm": float(time_axis.tempos[0].bpm),
        "beat_per_bar": int(time_axis.meters[0].numerator),
        "beat_unit": int(time_axis.meters[0].denominator),
        "expressions": _default_expressions(),
        "exp_selectors": ["dyn", "pitd", "tenc", "brec", "voic"],
        "exp_primary": 0,
        "exp_secondary": 1,
        "key": 0,
        "time_signatures": [
            {
                "bar_position": int(m.bar_index),
                "beat_per_bar": int(m.numerator),
                "beat_unit": int(m.denominator),
            }
            for m in time_axis.meters
        ],
        "tempos": [
            {"position": int(t.position_tick), "bpm": float(t.bpm)}
            for t in time_axis.tempos
        ],
        "tracks": tracks,
        "voice_parts": [
            {
                "duration": int(part_duration),
                "name": "Lead Vocal",
                "comment": "",
                "track_no": 0,
                "position": 0,
                "notes": ustx_notes,
                "curves": curves,
            }
        ],
        "wave_parts": wave_parts,
    }

    yaml = YAML()
    yaml.version = (1, 2)
    yaml.preserve_quotes = True
    yaml.default_flow_style = False
    yaml.width = 4096

    output_ustx.parent.mkdir(parents=True, exist_ok=True)
    with output_ustx.open("w", encoding="utf-8") as f:
        yaml.dump(project, f)
    return output_ustx


def write_legacy_ust(
    output_ust: Path,
    project_name: str,
    notes: List[AlignedNote],
    time_axis: TimeAxis,
) -> Path:
    lines = [
        "[#VERSION]",
        "UST Version 1.20",
        "Charset=UTF-8",
        "[#SETTING]",
        f"Tempo={time_axis.tempos[0].bpm:.2f}",
        "Tracks=1",
        f"ProjectName={project_name}",
        "VoiceDir=%VOICE%",
        f"OutFile={project_name}.wav",
        "CacheDir=",
        "Mode2=True",
    ]

    cursor_tick = 0
    idx = 0
    pending_tempos = [t for t in time_axis.tempos[1:] if int(t.position_tick) > 0]
    t_ptr = 0

    def _pop_tempo_at_or_before(tick_pos: int) -> Optional[float]:
        nonlocal t_ptr
        val = None
        while t_ptr < len(pending_tempos) and int(pending_tempos[t_ptr].position_tick) <= tick_pos:
            val = float(pending_tempos[t_ptr].bpm)
            t_ptr += 1
        return val

    for n in notes:
        while n.position_tick > cursor_tick:
            next_tp = (
                int(pending_tempos[t_ptr].position_tick)
                if t_ptr < len(pending_tempos) and int(pending_tempos[t_ptr].position_tick) < n.position_tick
                else None
            )
            seg_end = next_tp if (next_tp is not None and next_tp > cursor_tick) else n.position_tick
            rest_len = seg_end - cursor_tick
            lines.extend([
                f"[#{idx:04d}]",
                f"Length={rest_len}",
                "Lyric=R",
                "NoteNum=60",
            ])
            tp_bpm = _pop_tempo_at_or_before(cursor_tick)
            if tp_bpm is not None:
                lines.append(f"Tempo={tp_bpm:.2f}")
            idx += 1
            cursor_tick = seg_end
        lines.extend([
            f"[#{idx:04d}]",
            f"Length={n.duration_tick}",
            f"Lyric={n.lyric}",
            f"NoteNum={n.tone}",
            "PreUtterance=",
            "VoiceOverlap=",
            "StartPoint=",
            "Intensity=100",
            "Modulation=0",
        ])
        tp_bpm = _pop_tempo_at_or_before(n.position_tick)
        if tp_bpm is not None:
            lines.append(f"Tempo={tp_bpm:.2f}")
        idx += 1
        cursor_tick = n.position_tick + n.duration_tick

    lines.append("[#TRACKEND]")
    output_ust.parent.mkdir(parents=True, exist_ok=True)
    output_ust.write_text("\r\n".join(lines) + "\r\n", encoding="utf-8")
    return output_ust
