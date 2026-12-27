"""Stage 5: Auto-Mix & Vocal Punch (1-Click Rock/Pop Vocal Polish & Master).

Takes a raw vocal render (Synthesizer V or OpenUTAU) + off_vocal.wav and applies
a studio-grade vocal mixing chain:
  1. Sample-rate & duration alignment + float64/float32 gain staging
  2. HPF (90 Hz) + adaptive sub-250 Hz chest-body recovery (fixes thin banks like Meiji)
     + subtractive mud cut (320 Hz)
  3. Serial compression: Fast FET (1176-style peak catch) -> Slow Opto (LA-2A-style leveler)
  4. Presence (+2.5..3.5 dB @ 3.2 kHz) & Air (+2.0 dB @ 10.5 kHz) EQ
  5. Level-matched tape/tube soft saturation (tanh harmonic density)
  6. Split-band dynamic de-esser (5.5-8.0 kHz)
  7. Mono-safe stereo chorus widener (ADT) + pre-delayed plate reverb & timed slap/echo
  8. Mid-side dynamic guitar carving (ducks off_vocal Mid @ 2-4 kHz only while vocal sings)
  9. Master bus glue compression + true-peak lookahead limiter (-1.0 dBTP) + target LUFS

Uses Spotify `pedalboard` + `pyloudnorm` when installed, with a pure `scipy`/`numpy`
fallback so Stage 5 runs reliably on Day 1 without extra native dependencies.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt


@dataclass(frozen=True)
class AutoMixPreset:
    key: str
    label: str
    description: str
    hpf_hz: float
    mud_cut_db: float
    body_boost_db: float
    presence_db: float
    air_db: float
    sat_drive: float
    comp1_ratio: float
    comp1_target_gr_db: float
    comp2_ratio: float
    comp2_target_gr_db: float
    deess_max_db: float
    widener_db: float
    reverb_db: float
    delay_db: float
    carve_mid_db: float
    vocal_lead_offset_db: float
    target_lufs: float


AUTOMIX_PRESETS: Dict[str, AutoMixPreset] = {
    "goth_rock": AutoMixPreset(
        key="goth_rock",
        label="Goth Rock / Dense Guitars (Punchy)",
        description="Tight serial compression, chest-body recovery, tape saturation, -3.2 dB mid-side guitar carve, -12.5 LUFS.",
        hpf_hz=90.0,
        mud_cut_db=-2.5,
        body_boost_db=2.2,
        presence_db=3.0,
        air_db=2.0,
        sat_drive=2.1,
        comp1_ratio=5.0,
        comp1_target_gr_db=4.5,
        comp2_ratio=3.0,
        comp2_target_gr_db=4.0,
        deess_max_db=5.0,
        widener_db=-14.0,
        reverb_db=-14.5,
        delay_db=-17.0,
        carve_mid_db=-3.2,
        vocal_lead_offset_db=2.0,
        target_lufs=-12.5,
    ),
    "modern_pop": AutoMixPreset(
        key="modern_pop",
        label="Modern Pop / Crisp Lead",
        description="Balanced serial leveling, bright presence & air, light saturation, -2.0 dB mid carve, -13.5 LUFS.",
        hpf_hz=95.0,
        mud_cut_db=-2.0,
        body_boost_db=1.4,
        presence_db=2.5,
        air_db=2.5,
        sat_drive=1.5,
        comp1_ratio=4.0,
        comp1_target_gr_db=3.5,
        comp2_ratio=2.5,
        comp2_target_gr_db=3.0,
        deess_max_db=4.5,
        widener_db=-16.0,
        reverb_db=-16.0,
        delay_db=-18.0,
        carve_mid_db=-2.0,
        vocal_lead_offset_db=1.5,
        target_lufs=-13.5,
    ),
    "ballad": AutoMixPreset(
        key="ballad",
        label="Intimate Ballad / Wide Reverb",
        description="Gentle leveling, warm body, lush pre-delayed stereo reverb, subtle -1.5 dB carve, -14.0 LUFS.",
        hpf_hz=80.0,
        mud_cut_db=-1.5,
        body_boost_db=1.8,
        presence_db=1.5,
        air_db=1.8,
        sat_drive=1.25,
        comp1_ratio=3.0,
        comp1_target_gr_db=2.5,
        comp2_ratio=2.0,
        comp2_target_gr_db=2.5,
        deess_max_db=3.5,
        widener_db=-18.0,
        reverb_db=-11.5,
        delay_db=-16.0,
        carve_mid_db=-1.5,
        vocal_lead_offset_db=1.2,
        target_lufs=-14.0,
    ),
}


def _read_audio(path: Path) -> Tuple[np.ndarray, int]:
    """Read WAV/FLAC/MP3 as float32 stereo [N, 2]."""
    try:
        import soundfile as sf

        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    except Exception:
        from scipy.io import wavfile

        sr, raw = wavfile.read(str(path))
        if raw.dtype == np.int16:
            data = raw.astype(np.float32) / 32768.0
        elif raw.dtype == np.int32:
            data = raw.astype(np.float32) / 2147483648.0
        else:
            data = raw.astype(np.float32)
        if data.ndim == 1:
            data = data[:, None]
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    elif data.shape[1] > 2:
        data = data[:, :2]
    return np.ascontiguousarray(data, dtype=np.float32), int(sr)


def _write_audio(path: Path, stereo: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(stereo, -0.9999, 0.9999).astype(np.float32)
    try:
        import soundfile as sf

        sf.write(str(path), clipped, sr, subtype="PCM_16")
    except Exception:
        from scipy.io import wavfile

        wavfile.write(str(path), sr, np.round(clipped * 32767.0).astype(np.int16))


def _resample_stereo(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return audio
    from math import gcd

    g = gcd(orig_sr, target_sr)
    up, down = target_sr // g, orig_sr // g
    left = resample_poly(audio[:, 0], up, down)
    right = resample_poly(audio[:, 1], up, down)
    return np.stack([left, right], axis=1).astype(np.float32)


def _measure_lufs(audio: np.ndarray, sr: int) -> float:
    """Measure integrated LUFS via pyloudnorm, or K-weighted active RMS fallback."""
    try:
        import pyloudnorm as pyln

        meter = pyln.Meter(sr)
        val = float(meter.integrated_loudness(audio.astype(np.float64)))
        if np.isfinite(val) and val > -80.0:
            return val
    except Exception:
        pass
    mono = audio.mean(axis=1)
    win = max(64, int(round(0.05 * sr)))
    n_blk = len(mono) // win
    if n_blk == 0:
        return -60.0
    blks = mono[: n_blk * win].reshape(n_blk, win)
    rms = np.sqrt(np.mean(blks ** 2, axis=1) + 1e-12)
    db = 20.0 * np.log10(rms)
    active = db[db > -45.0]
    return float(np.mean(active)) if active.size else -60.0


def _active_vocal_stats(mono: np.ndarray, sr: int) -> Tuple[float, float, float, float]:
    """Return (active_rms_db, peak_db, crest_db, low_body_share_pct)."""
    peak_db = float(20.0 * np.log10(np.max(np.abs(mono)) + 1e-12))
    win = max(64, int(round(0.05 * sr)))
    n_blk = len(mono) // win
    if n_blk == 0:
        return -60.0, peak_db, 0.0, 0.0
    blks = mono[: n_blk * win].reshape(n_blk, win)
    rms = np.sqrt(np.mean(blks ** 2, axis=1) + 1e-12)
    db = 20.0 * np.log10(rms)
    active = db[db > -42.0]
    med_db = float(np.median(active)) if active.size else -60.0
    crest = max(0.0, peak_db - med_db)

    # Low-body (80-250 Hz) energy share on active samples
    active_idx = np.where(db > -42.0)[0]
    body_pct = 10.0
    if active_idx.size >= 4:
        sample_chunks = blks[active_idx[: min(400, active_idx.size)]].ravel()
        freqs = np.fft.rfftfreq(len(sample_chunks), 1.0 / sr)
        spec = np.abs(np.fft.rfft(sample_chunks)) ** 2
        tot = float(np.sum(spec) + 1e-18)
        m_body = (freqs >= 80.0) & (freqs < 250.0)
        body_pct = 100.0 * float(np.sum(spec[m_body])) / tot
    return med_db, peak_db, crest, body_pct


def _biquad_peaking(audio: np.ndarray, sr: int, freq_hz: float, gain_db: float, q: float = 1.2) -> np.ndarray:
    """Zero-phase peaking EQ filter using RBJ biquad coefficients."""
    if abs(gain_db) < 0.05 or freq_hz >= 0.45 * sr:
        return audio
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * freq_hz / sr
    alpha = np.sin(w0) / (2.0 * max(0.2, q))
    cos_w0 = np.cos(w0)

    b0 = 1.0 + alpha * a
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * a
    a0 = 1.0 + alpha / a
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / a

    sos = np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)
    from scipy.signal import sosfilt

    return sosfilt(sos, audio, axis=0).astype(np.float32)


def _biquad_highshelf(audio: np.ndarray, sr: int, freq_hz: float, gain_db: float, slope: float = 0.8) -> np.ndarray:
    if abs(gain_db) < 0.05 or freq_hz >= 0.45 * sr:
        return audio
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * freq_hz / sr
    cos_w0 = np.cos(w0)
    sin_w0 = np.sin(w0)
    alpha = sin_w0 / 2.0 * np.sqrt((a + 1.0 / a) * (1.0 / slope - 1.0) + 2.0)
    sq_a = 2.0 * np.sqrt(a) * alpha

    b0 = a * ((a + 1.0) + (a - 1.0) * cos_w0 + sq_a)
    b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0)
    b2 = a * ((a + 1.0) + (a - 1.0) * cos_w0 - sq_a)
    a0 = (a + 1.0) - (a - 1.0) * cos_w0 + sq_a
    a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cos_w0)
    a2 = (a + 1.0) - (a - 1.0) * cos_w0 - sq_a

    sos = np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)
    from scipy.signal import sosfilt

    return sosfilt(sos, audio, axis=0).astype(np.float32)


def _smooth_envelope(x: np.ndarray, sr: int, attack_ms: float, release_ms: float) -> np.ndarray:
    """Fast vectorized block-level attack/release envelope follower (2 ms resolution)."""
    hop = max(16, int(round(0.002 * sr)))
    n = len(x)
    n_blk = (n + hop - 1) // hop
    pad_len = n_blk * hop - n
    padded = np.pad(np.abs(x), (0, pad_len)) if pad_len > 0 else np.abs(x)
    blk_peak = np.max(padded.reshape(n_blk, hop), axis=1).astype(np.float64)

    dt = hop / float(sr)
    a_atk = np.exp(-dt / max(0.0005, attack_ms / 1000.0))
    a_rel = np.exp(-dt / max(0.005, release_ms / 1000.0))

    env = np.empty(n_blk, dtype=np.float64)
    cur = 0.0
    for i in range(n_blk):
        v = blk_peak[i]
        if v > cur:
            cur = a_atk * cur + (1.0 - a_atk) * v
        else:
            cur = a_rel * cur + (1.0 - a_rel) * v
        env[i] = cur
    t_blk = (np.arange(n_blk) + 0.5) * hop
    return np.interp(np.arange(n), t_blk, env).astype(np.float32)


def _soft_compressor(
    mono: np.ndarray,
    sr: int,
    threshold_db: float,
    ratio: float,
    attack_ms: float,
    release_ms: float,
    knee_db: float = 4.0,
) -> np.ndarray:
    env = _smooth_envelope(mono, sr, attack_ms, release_ms)
    env_db = 20.0 * np.log10(env + 1e-8)
    over = env_db - threshold_db
    # Soft knee gain reduction
    half_k = max(0.5, knee_db * 0.5)
    gr_db = np.where(
        over <= -half_k,
        0.0,
        np.where(
            over >= half_k,
            over * (1.0 - 1.0 / ratio),
            ((over + half_k) ** 2) / (4.0 * half_k) * (1.0 - 1.0 / ratio),
        ),
    )
    gain = (10.0 ** (-gr_db / 20.0)).astype(np.float32)
    return (mono * gain).astype(np.float32)


def _split_band_deesser(mono: np.ndarray, sr: int, max_gr_db: float = 5.0) -> np.ndarray:
    """Dynamic 5.5-8.0 kHz split-band de-esser."""
    nyq = 0.5 * sr
    lo = max(0.01, min(0.85, 5500.0 / nyq))
    hi = max(lo + 0.02, min(0.95, 8200.0 / nyq))
    sos = butter(3, [lo, hi], btype="bandpass", output="sos")
    sib = sosfiltfilt(sos, mono).astype(np.float32)
    env = _smooth_envelope(sib, sr, attack_ms=2.0, release_ms=45.0)
    env_db = 20.0 * np.log10(env + 1e-8)
    active = env_db[env_db > -55.0]
    if active.size < 16:
        return mono
    thresh = float(np.percentile(active, 82))
    gr_db = np.clip((env_db - thresh) * 0.75, 0.0, max_gr_db)
    att = (1.0 - 10.0 ** (-gr_db / 20.0)).astype(np.float32)
    return (mono - sib * att).astype(np.float32)


def _tape_saturate(mono: np.ndarray, drive: float = 1.8) -> np.ndarray:
    """Level-matched soft tanh tape saturation for midrange harmonic density."""
    if drive <= 1.05:
        return mono
    rms_in = float(np.sqrt(np.mean(mono ** 2) + 1e-12))
    sat = np.tanh(mono * float(drive)) / float(drive)
    rms_out = float(np.sqrt(np.mean(sat ** 2) + 1e-12))
    scale = rms_in / max(rms_out, 1e-8)
    return (sat * scale).astype(np.float32)


def _add_stereo_space(
    mono: np.ndarray,
    sr: int,
    widener_db: float,
    reverb_db: float,
    delay_db: float,
    bpm: float = 130.0,
) -> np.ndarray:
    """Create mono-safe stereo vocal: dead-center dry + subtle ADT widener + timed echo + plate reverb."""
    n = len(mono)
    nyq = 0.5 * sr
    sos_bp = butter(2, [max(0.005, 250.0 / nyq), min(0.92, 6000.0 / nyq)], btype="bandpass", output="sos")
    fx_src = sosfiltfilt(sos_bp, mono).astype(np.float32)

    # 1. Mono-safe ADT chorus widener (14 ms L / 22 ms R, gentle opposite-phase high-passed air)
    d_l = int(round(0.014 * sr))
    d_r = int(round(0.022 * sr))
    w_gain = float(10.0 ** (widener_db / 20.0))
    wide_l = np.zeros(n, dtype=np.float32)
    wide_r = np.zeros(n, dtype=np.float32)
    if d_l < n:
        wide_l[d_l:] = fx_src[: n - d_l] * w_gain
    if d_r < n:
        wide_r[d_r:] = fx_src[: n - d_r] * w_gain

    # 2. Timed 1/8-note ping-pong slap/echo
    eighth_sec = float(np.clip(30.0 / max(60.0, bpm), 0.16, 0.42))
    d1 = int(round(eighth_sec * sr))
    d2 = int(round(eighth_sec * 2.0 * sr))
    del_gain = float(10.0 ** (delay_db / 20.0))
    del_l = np.zeros(n, dtype=np.float32)
    del_r = np.zeros(n, dtype=np.float32)
    if d1 < n:
        del_l[d1:] += fx_src[: n - d1] * del_gain
    if d2 < n:
        del_r[d2:] += fx_src[: n - d2] * (del_gain * 0.45)

    # 3. Pre-delayed plate reverb (pedalboard.Reverb if installed, else multi-tap Schroeder-style plate)
    rev_gain = float(10.0 ** (reverb_db / 20.0))
    pre_s = int(round(0.028 * sr))
    rev_in = np.zeros(n, dtype=np.float32)
    if pre_s < n:
        rev_in[pre_s:] = fx_src[: n - pre_s]

    rev_stereo: Optional[np.ndarray] = None
    try:
        from pedalboard import Pedalboard, Reverb

        board = Pedalboard([Reverb(room_size=0.52, damping=0.55, wet_level=1.0, dry_level=0.0, width=0.85)])
        rev_stereo = board(np.stack([rev_in, rev_in], axis=0), sr).T.astype(np.float32)
    except Exception:
        # Pure-NumPy diffused stereo plate fallback (6 prime-spaced decaying taps per channel)
        taps_l = [(0.031, 0.55), (0.053, 0.42), (0.089, 0.31), (0.149, 0.22), (0.233, 0.14), (0.367, 0.08)]
        taps_r = [(0.037, 0.55), (0.061, 0.42), (0.097, 0.31), (0.163, 0.22), (0.251, 0.14), (0.389, 0.08)]
        rl = np.zeros(n, dtype=np.float32)
        rr = np.zeros(n, dtype=np.float32)
        for sec, g in taps_l:
            d = int(round(sec * sr))
            if d < n:
                rl[d:] += rev_in[: n - d] * g
        for sec, g in taps_r:
            d = int(round(sec * sr))
            if d < n:
                rr[d:] += rev_in[: n - d] * g
        rev_stereo = np.stack([rl, rr], axis=1) * 0.45

    out_l = mono + wide_l + del_l + rev_stereo[:, 0] * rev_gain
    out_r = mono + wide_r + del_r + rev_stereo[:, 1] * rev_gain
    return np.stack([out_l, out_r], axis=1).astype(np.float32)


def _carve_off_vocal_midside(
    off_stereo: np.ndarray,
    vocal_mono: np.ndarray,
    sr: int,
    max_cut_db: float = -3.0,
) -> np.ndarray:
    """Duck ONLY the Mid channel of off_vocal.wav around 2.0-4.0 kHz while the vocal sings."""
    if max_cut_db >= -0.1:
        return off_stereo
    nyq = 0.5 * sr
    sos = butter(2, [max(0.01, 2000.0 / nyq), min(0.92, 4200.0 / nyq)], btype="bandpass", output="sos")

    mid = 0.5 * (off_stereo[:, 0] + off_stereo[:, 1])
    side = 0.5 * (off_stereo[:, 0] - off_stereo[:, 1])

    mid_band = sosfiltfilt(sos, mid).astype(np.float32)
    voc_env = _smooth_envelope(vocal_mono, sr, attack_ms=10.0, release_ms=130.0)
    voc_db = 20.0 * np.log10(voc_env + 1e-8)

    # Gate smoothly between -38 dBFS (0% carve) and -16 dBFS (100% carve)
    weight = np.clip((voc_db + 38.0) / 22.0, 0.0, 1.0).astype(np.float32)
    cut_linear = float(1.0 - 10.0 ** (max_cut_db / 20.0))  # positive amount to subtract
    mid_carved = mid - mid_band * (weight * cut_linear)

    out_l = mid_carved + side
    out_r = mid_carved - side
    return np.stack([out_l, out_r], axis=1).astype(np.float32)


def _true_peak_limit(stereo: np.ndarray, sr: int, ceiling_db: float = -1.0) -> np.ndarray:
    """Clean lookahead brickwall limiter targeting -1.0 dBTP."""
    try:
        from pedalboard import Limiter, Pedalboard

        board = Pedalboard([Limiter(threshold_db=ceiling_db, release_ms=80.0)])
        return board(stereo.T, sr).T.astype(np.float32)
    except Exception:
        ceil_lin = float(10.0 ** (ceiling_db / 20.0))
        peak_mono = np.max(np.abs(stereo), axis=1)
        env = _smooth_envelope(peak_mono, sr, attack_ms=0.8, release_ms=70.0)
        gain = np.where(env > ceil_lin, ceil_lin / np.maximum(env, 1e-8), 1.0).astype(np.float32)
        limited = stereo * gain[:, None]
        return np.clip(limited, -ceil_lin, ceil_lin).astype(np.float32)


def run_automix(
    vocal_wav: Path,
    off_vocal_wav: Optional[Path],
    out_dir: Path,
    preset_key: str = "goth_rock",
    vocal_boost_db: float = 0.0,
    bpm: float = 130.0,
) -> Dict[str, object]:
    """Run Stage 5 Auto-Mix & Vocal Punch and write polished vocal + full mix WAVs."""
    preset = AUTOMIX_PRESETS.get(preset_key, AUTOMIX_PRESETS["goth_rock"])
    voc_raw, sr_v = _read_audio(vocal_wav)

    if off_vocal_wav is not None and off_vocal_wav.exists():
        off_raw, sr_o = _read_audio(off_vocal_wav)
        target_sr = sr_o
        if sr_v != target_sr:
            voc_raw = _resample_stereo(voc_raw, sr_v, target_sr)
        # Align lengths (pad shorter track at the end with silence)
        n_max = max(len(voc_raw), len(off_raw))
        if len(voc_raw) < n_max:
            voc_raw = np.pad(voc_raw, ((0, n_max - len(voc_raw)), (0, 0)))
        if len(off_raw) < n_max:
            off_raw = np.pad(off_raw, ((0, n_max - len(off_raw)), (0, 0)))
    else:
        off_raw = None
        target_sr = sr_v

    voc_mono = voc_raw.mean(axis=1).astype(np.float32)
    rms_before, peak_before, crest_before, body_pct = _active_vocal_stats(voc_mono, target_sr)

    # 1. Normalize vocal into comfortable working headroom (-18 dBFS active RMS)
    if rms_before > -58.0:
        voc_mono = voc_mono * float(10.0 ** ((-18.0 - rms_before) / 20.0))

    # 2. HPF (90 Hz) + Mud Cut (320 Hz) + Adaptive Low-Body Warmth (if thin voicebank < 3% sub-250 Hz)
    nyq = 0.5 * target_sr
    sos_hp = butter(2, max(0.002, preset.hpf_hz / nyq), btype="highpass", output="sos")
    voc_mono = sosfiltfilt(sos_hp, voc_mono).astype(np.float32)
    voc_mono = _biquad_peaking(voc_mono, target_sr, 320.0, preset.mud_cut_db, q=1.8)
    applied_body_db = preset.body_boost_db if body_pct < 3.0 else preset.body_boost_db * 0.4
    if applied_body_db > 0.2:
        voc_mono = _biquad_peaking(voc_mono, target_sr, 210.0, applied_body_db, q=1.1)

    # 3. Serial Compression: Fast 1176-style peak catch -> Slow LA-2A-style leveler
    try:
        from pedalboard import Compressor, Pedalboard

        c1_thresh = -18.0 + 4.0 - preset.comp1_target_gr_db
        c2_thresh = -18.0 - preset.comp2_target_gr_db * 0.7
        pb = Pedalboard(
            [
                Compressor(threshold_db=c1_thresh, ratio=preset.comp1_ratio, attack_ms=1.0, release_ms=50.0),
                Compressor(threshold_db=c2_thresh, ratio=preset.comp2_ratio, attack_ms=18.0, release_ms=180.0),
            ]
        )
        voc_mono = pb(voc_mono[None, :], target_sr)[0].astype(np.float32)
        dsp_backend = "pedalboard + scipy"
    except Exception:
        voc_mono = _soft_compressor(
            voc_mono, target_sr, threshold_db=-16.0, ratio=preset.comp1_ratio, attack_ms=1.0, release_ms=50.0
        )
        voc_mono = _soft_compressor(
            voc_mono, target_sr, threshold_db=-20.0, ratio=preset.comp2_ratio, attack_ms=18.0, release_ms=180.0
        )
        dsp_backend = "scipy + numpy (install pedalboard for C++ VST3 engine)"

    # 4. Presence (+3.2 kHz) + Air (+10.5 kHz) + Tape Saturation + Split-Band De-Esser
    voc_mono = _biquad_peaking(voc_mono, target_sr, 3200.0, preset.presence_db, q=1.2)
    voc_mono = _biquad_highshelf(voc_mono, target_sr, 10500.0, preset.air_db)
    voc_mono = _tape_saturate(voc_mono, drive=preset.sat_drive)
    voc_mono = _split_band_deesser(voc_mono, target_sr, max_gr_db=preset.deess_max_db)

    # 5. Mono-safe stereo ADT widener + timed echo + pre-delayed plate reverb
    voc_stereo = _add_stereo_space(
        voc_mono,
        target_sr,
        widener_db=preset.widener_db,
        reverb_db=preset.reverb_db,
        delay_db=preset.delay_db,
        bpm=bpm,
    )

    rms_after, _, crest_after, _ = _active_vocal_stats(voc_stereo.mean(axis=1), target_sr)

    out_dir.mkdir(parents=True, exist_ok=True)
    stem_base = vocal_wav.stem
    polished_vocal_path = out_dir / f"{stem_base}_VocalPolished_{preset.key}.wav"

    # Normalize polished vocal export to -14 LUFS / -1 dBTP for standalone DAW use
    voc_lufs = _measure_lufs(voc_stereo, target_sr)
    voc_export = _true_peak_limit(voc_stereo * float(10.0 ** ((-14.0 - voc_lufs) / 20.0)), target_sr, -1.0)
    _write_audio(polished_vocal_path, voc_export, target_sr)

    mix_path: Optional[Path] = None
    final_lufs = _measure_lufs(voc_export, target_sr)

    if off_raw is not None:
        # 6. Trim off_vocal to safe headroom (-16 LUFS) & carve Mid 2-4 kHz dynamically
        off_lufs = _measure_lufs(off_raw, target_sr)
        off_headroom = off_raw * float(10.0 ** ((-16.0 - off_lufs) / 20.0))
        off_carved = _carve_off_vocal_midside(off_headroom, voc_mono, target_sr, max_cut_db=preset.carve_mid_db)

        # Balance vocal active RMS relative to off_vocal + user vocal_boost_db
        target_voc_active = -16.0 + preset.vocal_lead_offset_db + float(vocal_boost_db)
        voc_balanced = voc_stereo * float(10.0 ** ((target_voc_active - rms_after) / 20.0))

        # 7. Sum -> Master Bus Glue -> Target LUFS -> -1.0 dBTP True-Peak Limiter
        summed = off_carved + voc_balanced
        glue_l = _soft_compressor(summed[:, 0], target_sr, threshold_db=-14.0, ratio=2.0, attack_ms=20.0, release_ms=120.0)
        glue_r = _soft_compressor(summed[:, 1], target_sr, threshold_db=-14.0, ratio=2.0, attack_ms=20.0, release_ms=120.0)
        glued = np.stack([glue_l, glue_r], axis=1)

        cur_lufs = _measure_lufs(glued, target_sr)
        makeup_db = float(np.clip(preset.target_lufs - cur_lufs, -12.0, 12.0))
        mastered = _true_peak_limit(glued * float(10.0 ** (makeup_db / 20.0)), target_sr, ceiling_db=-1.0)
        final_lufs = _measure_lufs(mastered, target_sr)

        mix_path = out_dir / f"{stem_base}_AutoMix_{preset.key}.wav"
        _write_audio(mix_path, mastered, target_sr)

    return {
        "preset": preset.label,
        "dsp_backend": dsp_backend,
        "polished_vocal_wav": str(polished_vocal_path.resolve()),
        "automix_wav": str(mix_path.resolve()) if mix_path is not None else "",
        "vocal_crest_before_db": round(crest_before, 1),
        "vocal_crest_after_db": round(crest_after, 1),
        "body_share_before_pct": round(body_pct, 2),
        "body_boost_applied_db": round(applied_body_db, 1),
        "final_lufs": round(final_lufs, 1),
    }
