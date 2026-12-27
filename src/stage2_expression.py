"""Stage 2C: Multi-Parameter Acoustic Expression Extractor (Hybrid AI Base + Human Envelope).

Extracts four orthogonal vocal timbre/dynamics envelopes directly from lead_dry.wav:
  - loudness    (dB relative to voiced 70th percentile -> SynthV loudness / OpenUTAU dyn)
  - tension     (spectral tilt + Cepstral Peak Prominence -> SynthV tension / DiffSinger tenc)
  - breathiness (WORLD D4C band aperiodicity or HF noise floor -> SynthV breathiness / DiffSinger brec)
  - voicing     (periodic ratio * F0 confidence -> SynthV voicing / DiffSinger voic)
  - gender      (optional subtle formant brightness shift -> SynthV gender / DiffSinger genc)

v3.1.0: Adds Rock Punch expression clamp (default) so WORLD D4C stem-bleed aperiodicity
cannot pull voicing below 0.90/92 or push breathiness above +0.10/+5 on rock/pop stems.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import PipelineConfig
from .stage2_tempo_pitch import PitchTrack, TimeAxis


@dataclass
class ExpressionTrack:
    """Frame-synchronous (10 ms) acoustic expression features normalized to [-1, +1] / [0, 1]."""

    timestamps: np.ndarray     # seconds, shape [T]
    loudness_db: np.ndarray    # dBFS relative to singer 70th percentile, shape [T]
    tension: np.ndarray        # -1.0 (breathy/slack) .. +1.0 (pressed/belted), shape [T]
    breathiness: np.ndarray    # -1.0 (clean/modal) .. +1.0 (airy/whispered), shape [T]
    voicing: np.ndarray        # 0.0 (unvoiced/whisper) .. 1.0 (full voiced), shape [T]
    gender: np.ndarray         # -1.0 (brighter) .. +1.0 (darker), shape [T]
    backend: str = "spectral"  # "world_d4c" or "spectral"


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


def _rdp_simplify_float(xs: List[int], ys: List[float], epsilon: float) -> Tuple[List[int], List[float]]:
    """Ramer-Douglas-Peucker simplification for float control curves."""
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
        if float(dists[rel_idx]) > epsilon:
            mid = start + 1 + rel_idx
            _recurse(start, mid, keep)
            keep.append(mid)
            _recurse(mid, end, keep)

    indices = [0]
    _recurse(0, len(xs) - 1, indices)
    indices.append(len(xs) - 1)
    indices = sorted(set(indices))
    return [xs[i] for i in indices], [ys[i] for i in indices]


def _robust_zscore(vals: np.ndarray, mask: np.ndarray, scale: float = 2.5) -> np.ndarray:
    """Normalize feature against voiced median/IQR into [-1, +1]."""
    out = np.zeros_like(vals, dtype=np.float64)
    if not np.any(mask):
        return out
    ref = vals[mask]
    med = float(np.median(ref))
    q75, q25 = np.percentile(ref, [75, 25])
    iqr = max(float(q75 - q25), float(np.std(ref)), 1e-4)
    out = np.clip((vals - med) / (iqr * scale), -1.0, 1.0)
    return out


def extract_expression_track(
    lead_dry_wav: Path,
    pitch_track: PitchTrack,
    cfg: PipelineConfig,
) -> Optional[ExpressionTrack]:
    """Extract frame-level loudness, tension, breathiness, voicing, and gender from lead_dry.wav."""
    if not cfg.enable_human_expression or not lead_dry_wav.exists() or pitch_track.timestamps.size < 4:
        return None

    import soundfile as sf

    audio_np, sr = sf.read(str(lead_dry_wav), dtype="float32", always_2d=True)
    mono = audio_np.mean(axis=1).astype(np.float64)
    if mono.size < 512:
        return None

    peak = float(np.max(np.abs(mono)))
    if peak > 1e-6:
        mono = mono / peak * 0.85

    ts = np.asarray(pitch_track.timestamps, dtype=np.float64)
    f0 = np.asarray(pitch_track.pitch_hz, dtype=np.float64)
    conf = np.asarray(pitch_track.confidence, dtype=np.float64)
    n_frames = ts.size
    voiced = (conf >= cfg.f0_confidence_threshold) & (f0 > 0.0)

    # Frame-aligned STFT features (40 ms Hann window centered at each PitchTrack timestamp)
    win_len = 1 << int(np.ceil(np.log2(max(256, int(round(0.040 * sr))))))
    half_win = win_len // 2
    window = np.hanning(win_len)
    freqs = np.fft.rfftfreq(win_len, d=1.0 / float(sr))

    low_band = (freqs >= 150.0) & (freqs < 1000.0)
    mid_band = (freqs >= 1000.0) & (freqs < 3500.0)
    high_band = (freqs >= 2500.0) & (freqs < min(8000.0, 0.48 * sr))
    full_band = (freqs >= 100.0) & (freqs < min(6000.0, 0.48 * sr))

    # Quefrency range for human vocal Cepstral Peak Prominence (60..1200 Hz)
    q_min = max(2, int(sr / 1200.0))
    q_max = min(win_len // 2 - 1, int(sr / 60.0))

    rms_db = np.full(n_frames, -90.0, dtype=np.float64)
    spectral_tilt = np.zeros(n_frames, dtype=np.float64)
    cpp_vals = np.zeros(n_frames, dtype=np.float64)
    hf_flatness = np.zeros(n_frames, dtype=np.float64)
    centroid_hz = np.zeros(n_frames, dtype=np.float64)

    padded = np.pad(mono, (half_win, half_win), mode="constant")
    for idx in range(n_frames):
        center = int(round(ts[idx] * sr)) + half_win
        if center - half_win < 0 or center + half_win > padded.size:
            continue
        frame = padded[center - half_win : center + half_win] * window
        rms = float(np.sqrt(np.mean(frame ** 2)))
        rms_db[idx] = 20.0 * np.log10(max(rms, 1e-6))

        mag = np.abs(np.fft.rfft(frame)) + 1e-9
        log_mag = np.log(mag)
        p_low = float(np.mean(mag[low_band] ** 2)) if np.any(low_band) else 1e-12
        p_mid = float(np.mean(mag[mid_band] ** 2)) if np.any(mid_band) else 1e-12
        # Higher mid-vs-low energy = flatter spectral tilt = more pressed/belted tension
        spectral_tilt[idx] = 10.0 * np.log10((p_mid + 1e-12) / (p_low + 1e-12))

        # Cepstral Peak Prominence (CPP) proxy: peak over median in vocal quefrency band
        cep = np.abs(np.fft.irfft(log_mag))
        if q_max > q_min + 2:
            seg = cep[q_min:q_max]
            cpp_vals[idx] = float(np.max(seg) - np.median(seg))

        # High-frequency spectral flatness (Wiener entropy): high = breathy/aspirated noise
        if np.any(high_band):
            hf = mag[high_band]
            geo = float(np.exp(np.mean(np.log(hf))))
            arith = float(np.mean(hf))
            hf_flatness[idx] = geo / max(arith, 1e-9)

        if np.any(full_band):
            fb = mag[full_band]
            centroid_hz[idx] = float(np.sum(freqs[full_band] * fb) / max(float(np.sum(fb)), 1e-9))

    # Try WORLD D4C band aperiodicity when pyworld is installed (gold standard for breathiness & voicing)
    backend = "spectral"
    d4c_breath = None
    d4c_voicing = None
    try:
        import pyworld as pw

        hop_ms = float(np.median(np.diff(ts))) * 1000.0 if ts.size > 2 else 10.0
        hop_ms = float(np.clip(hop_ms, 5.0, 20.0))
        t_world = np.arange(0.0, mono.size / float(sr), hop_ms / 1000.0, dtype=np.float64)
        f0_interp = np.interp(t_world, ts, np.where(voiced, f0, 0.0))
        ap = pw.d4c(mono, f0_interp, t_world, int(sr))
        ap_freqs = np.linspace(0.0, sr / 2.0, ap.shape[1])
        mid_hi = (ap_freqs >= 2000.0) & (ap_freqs <= min(8000.0, sr / 2.0))
        low_mid = (ap_freqs >= 200.0) & (ap_freqs <= 2500.0)
        ap_breath = np.mean(ap[:, mid_hi], axis=1) if np.any(mid_hi) else np.mean(ap, axis=1)
        ap_voice = 1.0 - (np.mean(ap[:, low_mid], axis=1) if np.any(low_mid) else np.mean(ap, axis=1))
        d4c_breath = np.interp(ts, t_world, ap_breath)
        d4c_voicing = np.clip(np.interp(ts, t_world, ap_voice), 0.0, 1.0)
        backend = "world_d4c"
    except Exception:
        pass

    # Reference loudness (70th percentile of voiced frames -> 0 dB center)
    loud_mask = voiced & (rms_db > -65.0)
    ref_db = float(np.percentile(rms_db[loud_mask], 70)) if np.any(loud_mask) else -20.0
    rel_loud_db = np.clip(rms_db - ref_db, -24.0, 12.0)

    # Combine spectral tilt (60%) + CPP (40%) into tension [-1, +1]
    z_tilt = _robust_zscore(spectral_tilt, voiced, scale=2.2)
    z_cpp = _robust_zscore(cpp_vals, voiced, scale=2.4)
    tension = np.clip(0.60 * z_tilt + 0.40 * z_cpp, -1.0, 1.0)
    tension = np.where(voiced, tension, 0.0)

    # Breathiness [-1, +1] & Voicing [0, 1]
    if d4c_breath is not None and d4c_voicing is not None:
        breathiness = _robust_zscore(d4c_breath, voiced, scale=2.2)
        voicing = np.where(voiced, np.clip(d4c_voicing * np.clip(conf, 0.4, 1.0), 0.0, 1.0), 0.15)
    else:
        breathiness = _robust_zscore(hf_flatness, voiced, scale=2.0)
        # Penalize breathiness slightly when CPP is very high (clean belt)
        breathiness = np.clip(breathiness - 0.25 * z_cpp, -1.0, 1.0)
        voicing = np.where(voiced, np.clip(1.0 - 0.55 * hf_flatness, 0.25, 1.0), 0.15)
    breathiness = np.where(voiced, breathiness, 0.0)

    # Gentle gender/brightness offset [-1, +1] (inverted centroid z-score: brighter -> negative)
    gender = np.where(voiced, -0.5 * _robust_zscore(centroid_hz, voiced, scale=3.0), 0.0)

    preset = getattr(cfg, "expression_preset", "rock_punch")
    print(
        f"[Stage 2C] Extracted 4-lane human expression ({backend}, preset={preset}, "
        f"strength={cfg.expression_strength:.2f}, {n_frames} frames)."
    )
    return ExpressionTrack(
        timestamps=ts,
        loudness_db=_gaussian_smooth_1d(rel_loud_db, sigma=2.5),
        tension=_gaussian_smooth_1d(tension, sigma=3.0),
        breathiness=_gaussian_smooth_1d(breathiness, sigma=3.0),
        voicing=_gaussian_smooth_1d(voicing, sigma=2.0),
        gender=_gaussian_smooth_1d(gender, sigma=4.0),
        backend=backend,
    )


def build_svp_expression_points(
    expr_track: Optional[ExpressionTrack],
    notes: list,
    time_axis: TimeAxis,
    cfg: PipelineConfig,
    ticks_to_blicks_fn,
) -> Dict[str, List[float]]:
    """Convert ExpressionTrack into Synthesizer V Studio 2 cubic parameter arrays [blick, val, ...].

    v3.1.0 Expression Presets:
      - rock_punch  (default): voicing [0.90, 1.0], breathiness [-0.35, 0.10], chest belt tension lift,
                               and gentle +0.06 chest gender warmth — immune to WORLD D4C stem-bleed!
      - natural     (balanced): voicing [0.70, 1.0], breathiness [-0.45, 0.35].
      - airy_ballad (soft):     voicing [0.35, 1.0], breathiness [-0.60, 0.70].
    """
    out: Dict[str, List[float]] = {
        "loudness": [],
        "tension": [],
        "breathiness": [],
        "voicing": [],
        "gender": [],
    }
    if expr_track is None or not notes or cfg.expression_strength <= 0.0:
        return out

    strength = float(np.clip(cfg.expression_strength, 0.0, 1.0))
    preset = getattr(cfg, "expression_preset", "rock_punch")
    ts = expr_track.timestamps

    belt_boost = np.clip(expr_track.loudness_db / 12.0, 0.0, 1.0)

    if preset == "rock_punch":
        specs = [
            ("loudness", cfg.enable_dyn_curve, expr_track.loudness_db * (0.55 * strength) + 1.2, -3.0, 6.0, 0.45),
            (
                "tension",
                cfg.enable_tension_curve,
                expr_track.tension * (0.55 * strength) + belt_boost * (0.14 * strength),
                -0.25,
                0.70,
                0.04,
            ),
            (
                "breathiness",
                cfg.enable_breathiness_curve,
                expr_track.breathiness * (0.25 * strength) - 0.12 * strength,
                -0.35,
                0.10,
                0.04,
            ),
            (
                "voicing",
                cfg.enable_voicing_curve,
                1.0 - (1.0 - expr_track.voicing) * (0.15 * strength),
                0.90,
                1.0,
                0.03,
            ),
            (
                "gender",
                True,  # Subtle chest warmth floor in Rock Punch mode
                expr_track.gender * (0.12 * strength) + 0.08 * strength,
                0.0,
                0.20,
                0.03,
            ),
        ]
    elif preset == "natural":
        specs = [
            ("loudness", cfg.enable_dyn_curve, expr_track.loudness_db * (0.60 * strength) + 1.0, -4.5, 6.0, 0.45),
            ("tension", cfg.enable_tension_curve, expr_track.tension * (0.60 * strength), -0.50, 0.70, 0.04),
            ("breathiness", cfg.enable_breathiness_curve, expr_track.breathiness * (0.40 * strength), -0.45, 0.35, 0.04),
            ("voicing", cfg.enable_voicing_curve, 1.0 - (1.0 - expr_track.voicing) * (0.35 * strength), 0.70, 1.0, 0.04),
            ("gender", cfg.enable_gender_curve, expr_track.gender * (0.20 * strength), -0.25, 0.25, 0.03),
        ]
    else:  # airy_ballad
        specs = [
            ("loudness", cfg.enable_dyn_curve, expr_track.loudness_db * (0.65 * strength) + 0.8, -5.5, 6.0, 0.45),
            ("tension", cfg.enable_tension_curve, expr_track.tension * (0.65 * strength), -0.75, 0.75, 0.04),
            ("breathiness", cfg.enable_breathiness_curve, expr_track.breathiness * (0.55 * strength), -0.60, 0.70, 0.04),
            ("voicing", cfg.enable_voicing_curve, 1.0 - (1.0 - expr_track.voicing) * (0.60 * strength), 0.35, 1.0, 0.04),
            ("gender", cfg.enable_gender_curve, expr_track.gender * (0.22 * strength), -0.30, 0.30, 0.03),
        ]

    for name, enabled, arr, lo, hi, eps in specs:
        if not enabled:
            continue
        xs: List[int] = []
        ys: List[float] = []
        for n_idx, note in enumerate(notes):
            mask = (ts >= note.start_sec) & (ts <= note.end_sec)
            idxs = np.where(mask)[0]
            if idxs.size == 0:
                continue
            raw_t: List[int] = []
            raw_v: List[float] = []
            for i in idxs:
                tk = time_axis.sec_to_tick(float(ts[i]))
                if xs and tk <= xs[-1]:
                    continue
                if raw_t and tk <= raw_t[-1]:
                    continue
                raw_t.append(tk)
                raw_v.append(float(np.clip(arr[i], lo, hi)))
            if not raw_t:
                continue
            # v3.1.1: Anti-double-vowel loudness stabilizer for single notes <= 750 ms in Rock Punch mode
            # Prevents mid-note nasal/consonant dips (-10 dB valleys) from making SynthV re-attack ("when-en", "caught-aught")
            note_dur_ms = (note.end_sec - note.start_sec) * 1000.0
            if preset == "rock_punch" and len(raw_v) >= 3 and note_dur_ms <= 750.0:
                if name == "loudness":
                    plateau = float(np.percentile(raw_v, 75))
                    floor_v = max(lo, plateau - 1.8)
                    raw_v = [max(v, floor_v) for v in raw_v]
                elif name == "tension":
                    plateau = float(np.percentile(raw_v, 75))
                    floor_v = max(lo, plateau - 0.14)
                    raw_v = [max(v, floor_v) for v in raw_v]

            # v3.8.9o: Loudness onset attack guard + slew-rate limiter (prevents -7dB/10ms consonant-pocket cliffs)
            if name == "loudness" and len(raw_v) >= 2:
                note_p75 = float(np.percentile(raw_v, 75))
                onset_floor = max(lo, min(0.0, note_p75 - 2.2))
                onset_end_tick = note.position_tick + time_axis.ms_to_ticks(35.0, at_tick=note.position_tick)
                for k_o in range(len(raw_t)):
                    if raw_t[k_o] <= onset_end_tick:
                        raw_v[k_o] = max(raw_v[k_o], onset_floor)
                    else:
                        break
                # Downsample to >=25ms spacing & slew-rate limit to <=0.08 dB/ms
                min_dt_ticks = max(1, time_axis.ms_to_ticks(25.0, at_tick=note.position_tick))
                filt_t = [raw_t[0]]
                filt_v = [raw_v[0]]
                for k_s in range(1, len(raw_t)):
                    if k_s < len(raw_t) - 1 and (raw_t[k_s] - filt_t[-1]) < min_dt_ticks:
                        continue
                    dt_ms = max(10.0, (time_axis.tick_to_sec(raw_t[k_s]) - time_axis.tick_to_sec(filt_t[-1])) * 1000.0)
                    max_dv = 0.08 * dt_ms
                    dv = raw_v[k_s] - filt_v[-1]
                    if abs(dv) > max_dv:
                        v_clamped = filt_v[-1] + (max_dv if dv > 0 else -max_dv)
                    else:
                        v_clamped = raw_v[k_s]
                    filt_t.append(raw_t[k_s])
                    filt_v.append(float(np.clip(v_clamped, lo, hi)))
                raw_t, raw_v = filt_t, filt_v

            # Gentle phrase-end loudness taper before rests
            if name == "loudness" and len(raw_v) >= 4:
                next_gap = (
                    notes[n_idx + 1].position_tick - (note.position_tick + note.duration_tick)
                    if n_idx + 1 < len(notes)
                    else 9999
                )
                if next_gap > 120:
                    tail_n = max(2, len(raw_v) // 5)
                    taper_amt = -2.2 if preset == "rock_punch" else -3.5
                    taper = np.linspace(0.0, taper_amt * strength, tail_n)
                    for k in range(tail_n):
                        raw_v[-tail_n + k] = float(np.clip(raw_v[-tail_n + k] + taper[k], lo, hi))

            s_xs, s_ys = _rdp_simplify_float(raw_t, raw_v, epsilon=eps)
            xs.extend(s_xs)
            ys.extend(s_ys)

        pts: List[float] = []
        last_b = -1
        for tk, val in zip(xs, ys):
            b = int(ticks_to_blicks_fn(int(tk), cfg.resolution))
            if b <= last_b:
                continue
            last_b = b
            pts.append(b)
            pts.append(round(float(val), 3))
        out[name] = pts
    return out


def build_ustx_expression_curves(
    expr_track: Optional[ExpressionTrack],
    notes: list,
    time_axis: TimeAxis,
    cfg: PipelineConfig,
) -> Dict[str, Tuple[List[int], List[int]]]:
    """Convert ExpressionTrack into OpenUTAU / DiffSinger continuous curves (tenc, brec, voic, genc).

    DiffSinger OpenUTAU standard ranges:
      - tenc: -100 .. +100
      - brec: -100 .. +100
      - voic:    0 ..  100 (default 100)
      - genc: -100 .. +100
    """
    out: Dict[str, Tuple[List[int], List[int]]] = {}
    if expr_track is None or not notes or cfg.expression_strength <= 0.0:
        return out

    strength = float(np.clip(cfg.expression_strength, 0.0, 1.0))
    preset = getattr(cfg, "expression_preset", "rock_punch")
    ts = expr_track.timestamps

    belt_boost = np.clip(expr_track.loudness_db / 12.0, 0.0, 1.0)

    if preset == "rock_punch":
        specs = [
            (
                "tenc",
                cfg.enable_tension_curve,
                expr_track.tension * (60.0 * strength) + belt_boost * (14.0 * strength),
                -25.0,
                75.0,
                5.0,
            ),
            (
                "brec",
                cfg.enable_breathiness_curve,
                expr_track.breathiness * (25.0 * strength) - 12.0 * strength,
                -35.0,
                5.0,
                4.0,
            ),
            (
                "voic",
                cfg.enable_voicing_curve,
                100.0 - (1.0 - expr_track.voicing) * (12.0 * strength),
                92.0,
                100.0,
                3.0,
            ),
            (
                "genc",
                True,  # Subtle chest warmth floor in Rock Punch mode
                expr_track.gender * (15.0 * strength) + 8.0 * strength,
                0.0,
                22.0,
                3.0,
            ),
        ]
    elif preset == "natural":
        specs = [
            ("tenc", cfg.enable_tension_curve, expr_track.tension * (65.0 * strength), -55.0, 75.0, 5.0),
            ("brec", cfg.enable_breathiness_curve, expr_track.breathiness * (45.0 * strength), -50.0, 35.0, 5.0),
            ("voic", cfg.enable_voicing_curve, 100.0 - (1.0 - expr_track.voicing) * (35.0 * strength), 70.0, 100.0, 4.0),
            ("genc", cfg.enable_gender_curve, expr_track.gender * (25.0 * strength), -30.0, 30.0, 4.0),
        ]
    else:  # airy_ballad
        specs = [
            ("tenc", cfg.enable_tension_curve, expr_track.tension * (75.0 * strength), -90.0, 90.0, 5.0),
            ("brec", cfg.enable_breathiness_curve, expr_track.breathiness * (65.0 * strength), -80.0, 85.0, 5.0),
            ("voic", cfg.enable_voicing_curve, 100.0 - (1.0 - expr_track.voicing) * (65.0 * strength), 30.0, 100.0, 4.0),
            ("genc", cfg.enable_gender_curve, expr_track.gender * (30.0 * strength), -40.0, 40.0, 4.0),
        ]

    for abbr, enabled, arr, lo, hi, eps in specs:
        if not enabled:
            continue
        xs: List[int] = []
        ys: List[int] = []
        for note in notes:
            mask = (ts >= note.start_sec) & (ts <= note.end_sec)
            idxs = np.where(mask)[0]
            if idxs.size == 0:
                continue
            raw_t: List[int] = []
            raw_v: List[float] = []
            for i in idxs:
                tk = time_axis.sec_to_tick(float(ts[i]))
                if xs and tk <= xs[-1]:
                    continue
                if raw_t and tk <= raw_t[-1]:
                    continue
                raw_t.append(tk)
                raw_v.append(float(np.clip(arr[i], lo, hi)))
            if not raw_t:
                continue
            s_xs, s_ys = _rdp_simplify_float(raw_t, raw_v, epsilon=eps)
            xs.extend(s_xs)
            ys.extend([int(round(v)) for v in s_ys])
        if xs:
            out[abbr] = (xs, ys)
    return out
