"""Stage 2A (Optional / Auto): Alluja LLC PhaseIt v1.0 Continuous Phase-Field Beat, Tempo & Meter Backend.

Model & Upstream Attribution:
  - PhaseIt v1.0 by Alluja LLC (Apache License 2.0)
  - GitHub: https://github.com/Alluja-LLC/PhaseIt
  - Hugging Face: https://huggingface.co/alluja/PhaseIt
  - The 50 FPS dual-resolution log-mel extractor and elasticity-gated RTS Kalman PLL /
    27-state multi-meter Viterbi decoder below are adapted from Alluja-LLC/PhaseIt under
    the Apache License 2.0.

Runtime Note:
  - Executes the dynamic-length `phaseit.onnx` (82.3 MB, un-gated public download) via
    UTAScribe's existing `onnxruntime` installation (`CUDAExecutionProvider` ->
    `DmlExecutionProvider` -> `CPUExecutionProvider`).
  - Does NOT require installing the upstream `phaseit` Python package or upgrading
    Python 3.11 / `onnxruntime-gpu==1.21.1` / PyTorch.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.optimize import minimize_scalar
from scipy.signal import find_peaks

from .config import PipelineConfig
from .stage2_tempo_pitch import (
    MeterPoint,
    TempoPoint,
    TimeAxis,
    normalize_bpm_value,
)

# --- Upstream PhaseIt v1.0 constants (Apache 2.0) ---
PHASEIT_REPO_ID = "alluja/PhaseIt"
PHASEIT_ONNX_FILE = "phaseit.onnx"
PHASEIT_CONFIG_FILE = "config.json"

SAMPLE_RATE: int = 22050
FPS: int = 50
HOP_LENGTH: int = SAMPLE_RATE // FPS  # 441 samples -> exact 20.0 ms hop
FRAME_DT: float = 1.0 / FPS  # 0.02 s
N_MELS: int = 128
N_FFT_HARM: int = 2048
N_FFT_PERC: int = 256
FMIN_HZ: float = 30.0
FMAX_HZ: float = 11000.0
TARGET_RMS_DB: float = -14.0
MIN_BPM: float = 40.0
MAX_BPM: float = 240.0
METER_CLASSES: Tuple[int, ...] = (2, 3, 4, 5, 6, 7)

_PHASEIT_SESSION_CACHE: Dict[str, Tuple[object, List[str], str]] = {}


@dataclass
class BeatEntry:
    beat_number: int  # 1..M (1 = downbeat)
    tempo_x100: int   # BPM * 100
    time_ms: int      # integer milliseconds
    time_sec: float   # exact sub-ms float seconds


@dataclass
class DecodedGrid:
    beats: List[BeatEntry]
    regime: str                  # "constant" | "piecewise" | "elastic"
    anchors_sec: List[float]
    segment_regimes: List[str]
    median_bpm: float
    phrase_offset_beats: int     # 0, M, 2M, or 3M
    dominant_meter: int = 4      # Most common pulses-per-bar (2..7)
    meter_per_beat: Optional[List[int]] = None


# --- Feature Extraction (adapted from Alluja-LLC/PhaseIt data/features.py, Apache 2.0) ---

def _decode_audio_mono_22k(path: Path, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Decode any FFmpeg-supported audio container to mono float32 at `sr` Hz."""
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")
    cmd = [
        "ffmpeg",
        "-v", "error",
        "-nostdin",
        "-i", str(path),
        "-ac", "1",
        "-ar", str(sr),
        "-f", "f32le",
        "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, check=False, timeout=180)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg failed on {path}: {res.stderr.decode(errors='ignore')}")
    audio = np.frombuffer(res.stdout, dtype=np.float32).copy()
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio.astype(np.float32, copy=False)


def _normalize_waveform(audio: np.ndarray, target_rms_db: float = TARGET_RMS_DB) -> np.ndarray:
    """Normalize active-region RMS loudness to `target_rms_db` with gentle peak protection."""
    if audio.size == 0:
        return audio.astype(np.float32)
    peak = float(np.max(np.abs(audio)))
    if peak < 1e-6:
        return np.zeros_like(audio, dtype=np.float32)
    thresh = peak * 10.0 ** (-45.0 / 20.0)
    active = audio[np.abs(audio) >= thresh]
    rms = float(np.sqrt(np.mean(active.astype(np.float64) ** 2))) if active.size > 0 else peak
    target_rms = 10.0 ** (target_rms_db / 20.0)
    gain = min(target_rms / max(rms, 1e-6), 30.0)
    out = audio.astype(np.float32) * gain
    out = np.where(
        np.abs(out) > 0.98,
        np.sign(out) * (0.98 + 0.02 * np.tanh((np.abs(out) - 0.98) / 0.02)),
        out,
    )
    return out.astype(np.float32, copy=False)


def _extract_multires_mel(audio: np.ndarray) -> np.ndarray:
    """Extract aligned 2-channel 50 FPS log-mel spectrogram `(2, 128, T)`."""
    import librosa

    norm = _normalize_waveform(audio)
    if norm.size < N_FFT_HARM:
        norm = np.pad(norm, (0, N_FFT_HARM - norm.size))
    mel_harm = librosa.feature.melspectrogram(
        y=norm, sr=SAMPLE_RATE, n_fft=N_FFT_HARM, hop_length=HOP_LENGTH,
        n_mels=N_MELS, fmin=FMIN_HZ, fmax=FMAX_HZ, power=1.0, center=True,
    )
    mel_perc = librosa.feature.melspectrogram(
        y=norm, sr=SAMPLE_RATE, n_fft=N_FFT_PERC, hop_length=HOP_LENGTH,
        n_mels=N_MELS, fmin=FMIN_HZ, fmax=FMAX_HZ, power=1.0, center=True,
    )
    t_min = min(mel_harm.shape[1], mel_perc.shape[1])
    stacked = np.stack([mel_harm[:, :t_min], mel_perc[:, :t_min]], axis=0)
    return np.log1p(1000.0 * np.maximum(stacked, 0.0)).astype(np.float32)


# --- Continuous Phase-Field Decoder (adapted from Alluja-LLC/PhaseIt decode/pll_grid.py, Apache 2.0) ---

def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x.astype(np.float64), -40.0, 40.0)))


def _softmax_c0(x: np.ndarray) -> np.ndarray:
    xf = x.astype(np.float64)
    e = np.exp(xf - np.max(xf, axis=0, keepdims=True))
    return e / np.maximum(np.sum(e, axis=0, keepdims=True), 1e-12)


def _wrap_cycles(x: np.ndarray | float) -> np.ndarray | float:
    return (x + 0.5) % 1.0 - 0.5


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    if values.size == 0:
        return 2.0
    w = np.maximum(weights, 0.0)
    if float(w.sum()) < 1e-8:
        return float(np.median(values))
    order = np.argsort(values)
    v_s = values[order]
    w_s = w[order]
    cdf = np.cumsum(w_s) / w_s.sum()
    idx = int(np.searchsorted(cdf, 0.5))
    return float(v_s[min(idx, len(v_s) - 1)])


def _sample_signal_local_max(sig: np.ndarray, times_sec: np.ndarray, fps: int, radius: int = 1) -> np.ndarray:
    if len(times_sec) == 0 or len(sig) == 0:
        return np.empty(0, dtype=np.float64)
    n = len(sig)
    centers = np.clip(np.rint(times_sec * fps).astype(np.int64), 0, n - 1)
    if radius <= 0:
        return sig[centers].astype(np.float64)
    vals = sig[centers].astype(np.float64)
    for d in range(1, radius + 1):
        vals = np.maximum(vals, sig[np.clip(centers - d, 0, n - 1)])
        vals = np.maximum(vals, sig[np.clip(centers + d, 0, n - 1)])
    return vals


def _coherent_phasor_fit(
    times: np.ndarray,
    u1: np.ndarray,
    weights: np.ndarray,
    omega_init: float,
    bpm_min: float = MIN_BPM,
    bpm_max: float = MAX_BPM,
    search_ratio: float = 0.06,
) -> Tuple[float, float, float, float]:
    """Fit exact constant tempo `omega*` (beats/s) and phase offset `phi0` across a segment."""
    w_sum = float(np.sum(weights))
    if w_sum < 1e-6 or len(times) < 4:
        return omega_init, 0.0, 0.0, 999.0

    t0 = times[0]
    t_rel = times - t0
    w_u1 = weights * u1

    lo = max(bpm_min / 60.0, omega_init * (1.0 - search_ratio))
    hi = min(bpm_max / 60.0, omega_init * (1.0 + search_ratio))

    dur = max(float(t_rel[-1] - t_rel[0]), 1.0)
    step = min(0.005, 0.12 / dur)
    n_grid = max(41, min(6001, int(np.ceil((hi - lo) / step)) + 1))
    grid = np.linspace(lo, hi, n_grid)

    best_r = -1.0
    best_omega = omega_init
    chunk = 128
    for i in range(0, len(grid), chunk):
        omegas = grid[i : i + chunk]
        angles = -2.0 * np.pi * omegas[:, None] * t_rel[None, :]
        phasor = np.exp(1j * angles) @ w_u1
        r_vals = np.abs(phasor) / w_sum
        j = int(np.argmax(r_vals))
        if float(r_vals[j]) > best_r:
            best_r = float(r_vals[j])
            best_omega = float(omegas[j])

    fine_half = max(2.0 * (hi - lo) / max(n_grid - 1, 1), 1e-4)

    def _neg_coherence(om: float) -> float:
        s = np.sum(w_u1 * np.exp(-2j * np.pi * om * t_rel))
        return -float(np.abs(s) / w_sum)

    res = minimize_scalar(
        _neg_coherence,
        bounds=(max(lo, best_omega - fine_half), min(hi, best_omega + fine_half)),
        method="bounded",
        options={"xatol": 1e-7},
    )
    omega_opt = float(res.x)
    s_opt = complex(np.sum(w_u1 * np.exp(-2j * np.pi * omega_opt * t_rel)))
    coherence = float(abs(s_opt) / w_sum)
    phi0_rel = float(np.angle(s_opt) / (2.0 * np.pi))
    phi0_abs = (phi0_rel - omega_opt * t0) % 1.0

    conf = weights >= 0.35
    if int(np.sum(conf)) >= 4:
        pred_cycles = omega_opt * times[conf] + phi0_abs
        obs_cycles = np.angle(u1[conf]) / (2.0 * np.pi)
        err_ms = np.abs(_wrap_cycles(obs_cycles - pred_cycles) / omega_opt) * 1000.0
        p95 = float(np.percentile(err_ms, 95))
        inliers = err_ms[err_ms <= p95]
        rms_err_ms = (
            float(np.sqrt(np.mean(inliers ** 2)))
            if inliers.size > 0
            else float(np.sqrt(np.mean(err_ms ** 2)))
        )
    else:
        rms_err_ms = 999.0

    return omega_opt, phi0_abs, coherence, rms_err_ms


def _disambiguate_constant_octave(
    seg_t: np.ndarray,
    omega_opt: float,
    phi0_abs: float,
    beat_prob_full: Optional[np.ndarray],
    fps: int = FPS,
    bpm_min: float = MIN_BPM,
    bpm_max: float = MAX_BPM,
) -> Tuple[float, float]:
    """Resolve 0.5x / 2.0x tempo octave errors on constant segments using `beat_prob`."""
    if beat_prob_full is None or len(seg_t) < 2 * fps:
        return omega_opt, phi0_abs

    t_start, t_end = float(seg_t[0]), float(seg_t[-1])
    k0 = int(np.ceil(omega_opt * t_start + phi0_abs - 1e-9))
    k1 = int(np.floor(omega_opt * t_end + phi0_abs + 1e-9))
    if k1 - k0 < 8:
        return omega_opt, phi0_abs

    ks = np.arange(k0, k1 + 1, dtype=np.float64)
    beat_ts = (ks - phi0_abs) / omega_opt
    on_scores = _sample_signal_local_max(beat_prob_full, beat_ts, fps=fps, radius=1)

    half_om = 0.5 * omega_opt
    if half_om >= bpm_min / 60.0 and len(on_scores) >= 12:
        even_m = float(np.mean(on_scores[0::2]))
        odd_m = float(np.mean(on_scores[1::2]))
        hi_m = max(even_m, odd_m)
        lo_m = min(even_m, odd_m)
        if hi_m >= 0.25 and lo_m < 0.25 * hi_m:
            anchor_t = beat_ts[0] if even_m >= odd_m else beat_ts[1]
            return half_om, (-half_om * anchor_t) % 1.0

    dbl_om = 2.0 * omega_opt
    if dbl_om <= bpm_max / 60.0 and len(beat_ts) >= 8:
        mid_ts = beat_ts[:-1] + 0.5 / omega_opt
        mid_scores = _sample_signal_local_max(beat_prob_full, mid_ts, fps=fps, radius=1)
        on_mean = float(np.mean(on_scores))
        mid_mean = float(np.mean(mid_scores))
        if (1.0 / dbl_om) >= 0.25 and mid_mean >= 0.30 and mid_mean >= 0.72 * max(on_mean, 1e-6):
            return dbl_om, (2.0 * phi0_abs) % 1.0

    return omega_opt, phi0_abs


def _rts_kalman_pll(
    times: np.ndarray,
    u1: np.ndarray,
    weights: np.ndarray,
    omega_obs: np.ndarray,
    elasticity: np.ndarray,
    dt: float = FRAME_DT,
    bpm_min: float = MIN_BPM,
    bpm_max: float = MAX_BPM,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fixed-interval RTS Kalman Phase-Locked Loop (PLL) over `[Phi(t), omega(t)]`."""
    n = len(times)
    om_min = bpm_min / 60.0
    om_max = bpm_max / 60.0
    om_init = float(np.clip(_weighted_median(omega_obs, weights), om_min, om_max))

    conf_idx = np.where(weights >= 0.3)[0]
    i0 = int(conf_idx[0]) if conf_idx.size > 0 else 0
    phi_at_i0 = float(np.angle(u1[i0]) / (2.0 * np.pi)) % 1.0
    phi_init = phi_at_i0 - om_init * (times[i0] - times[0])

    x_filt = np.zeros((n, 2), dtype=np.float64)
    p_filt = np.zeros((n, 2, 2), dtype=np.float64)
    x_pred = np.zeros((n, 2), dtype=np.float64)
    p_pred = np.zeros((n, 2, 2), dtype=np.float64)

    f_mat = np.array([[1.0, dt], [0.0, 1.0]], dtype=np.float64)
    f_t = f_mat.T

    x = np.array([phi_init, om_init], dtype=np.float64)
    p = np.array([[0.25, 0.0], [0.0, 0.05]], dtype=np.float64)

    obs_angles = np.angle(u1) / (2.0 * np.pi)
    q_om_min = 2.0e-7
    q_om_max = 1.8e-4

    for k in range(n):
        if k > 0:
            x = f_mat @ x
            x[1] = float(np.clip(x[1], om_min, om_max))
            el = float(np.clip(elasticity[k], 0.0, 1.0))
            q_om = q_om_min + (q_om_max - q_om_min) * (0.03 + 0.97 * el * el)
            q_mat = np.array([[1.0e-6, 0.0], [0.0, q_om]], dtype=np.float64)
            p = f_mat @ p @ f_t + q_mat

        x_pred[k] = x
        p_pred[k] = p

        w_k = float(weights[k])
        if w_k > 0.15:
            r_phi = (0.04 / max(w_k, 0.15)) ** 2
            r_om = (0.12 / max(w_k, 0.15)) ** 2
            y = np.array(
                [
                    float(_wrap_cycles(obs_angles[k] - x[0])),
                    float(np.clip(omega_obs[k], om_min, om_max) - x[1]),
                ],
                dtype=np.float64,
            )
            s = p + np.diag([r_phi, r_om])
            det = s[0, 0] * s[1, 1] - s[0, 1] * s[1, 0]
            if det > 1e-18:
                s_inv = np.array([[s[1, 1], -s[0, 1]], [-s[1, 0], s[0, 0]]], dtype=np.float64) / det
                k_gain = p @ s_inv
                x = x + k_gain @ y
                x[1] = float(np.clip(x[1], om_min, om_max))
                p = (np.eye(2) - k_gain) @ p

        x_filt[k] = x
        p_filt[k] = p

    x_smooth = x_filt.copy()
    for k in range(n - 2, -1, -1):
        pk_next = p_pred[k + 1]
        det = pk_next[0, 0] * pk_next[1, 1] - pk_next[0, 1] * pk_next[1, 0]
        if det > 1e-18:
            inv_next = np.array(
                [[pk_next[1, 1], -pk_next[0, 1]], [-pk_next[1, 0], pk_next[0, 0]]],
                dtype=np.float64,
            ) / det
            g_gain = p_filt[k] @ f_t @ inv_next
            x_smooth[k] = x_filt[k] + g_gain @ (x_smooth[k + 1] - x_pred[k + 1])
            x_smooth[k, 1] = float(np.clip(x_smooth[k, 1], om_min, om_max))

    return x_smooth[:, 0], x_smooth[:, 1]


def _extract_integer_crossings(times: np.ndarray, phi: np.ndarray, omega: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if len(times) < 2:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    phi_mono = np.maximum.accumulate(phi)
    k_start = int(np.ceil(phi_mono[0] - 1e-9))
    k_end = int(np.floor(phi_mono[-1] + 1e-9))
    if k_end < k_start:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    ks = np.arange(k_start, k_end + 1, dtype=np.float64)
    beat_times = np.interp(ks, phi_mono, times)
    beat_omegas = np.interp(beat_times, times, omega)
    return beat_times, beat_omegas


def _viterbi_bar_numbers(z4_b: np.ndarray, meter: int = 4, transition_penalty: float = 5.5) -> List[int]:
    n = len(z4_b)
    if n == 0:
        return []
    z4_u = z4_b / np.maximum(np.abs(z4_b), 1e-4)
    angles = np.exp(-1j * (2.0 * np.pi / float(meter)) * np.arange(meter, dtype=np.float64))
    emit = np.real(z4_u[:, None] * angles[None, :])
    dp = np.full((n, meter), -1e18, dtype=np.float64)
    back = np.zeros((n, meter), dtype=np.int32)
    dp[0] = emit[0]
    trans = np.full((meter, meter), -transition_penalty, dtype=np.float64)
    for s_prev in range(meter):
        trans[s_prev, (s_prev + 1) % meter] = 0.0
    for k in range(1, n):
        scores = dp[k - 1][:, None] + trans
        best_prev = np.argmax(scores, axis=0)
        back[k] = best_prev
        dp[k] = scores[best_prev, np.arange(meter)] + emit[k]
    states = np.zeros(n, dtype=np.int32)
    states[-1] = int(np.argmax(dp[-1]))
    for k in range(n - 2, -1, -1):
        states[k] = back[k + 1, states[k + 1]]
    return [int(s) + 1 for s in states]


def _viterbi_multi_meter_bar_numbers(
    z_bar_b: np.ndarray,
    meter_prob_b: np.ndarray,
    downbeat_prob_b: Optional[np.ndarray] = None,
    meter_weight: float = 0.65,
    downbeat_weight: float = 0.35,
    meter_switch_penalty: float = 3.2,
    splice_penalty: float = 6.0,
) -> Tuple[List[int], List[int]]:
    n = len(z_bar_b)
    if n == 0:
        return [], []
    state_m: List[int] = []
    state_s: List[int] = []
    state_cls: List[int] = []
    for cls_idx, m in enumerate(METER_CLASSES):
        for s in range(m):
            state_m.append(m)
            state_s.append(s)
            state_cls.append(cls_idx)
    n_states = len(state_m)
    arr_m = np.asarray(state_m, dtype=np.float64)
    arr_s = np.asarray(state_s, dtype=np.float64)
    arr_cls = np.asarray(state_cls, dtype=np.int64)

    z_u = z_bar_b / np.maximum(np.abs(z_bar_b), 1e-4)
    phase_ref = np.exp(-1j * 2.0 * np.pi * (arr_s / arr_m))
    emit = np.real(z_u[:, None] * phase_ref[None, :])
    p_m = np.clip(meter_prob_b[:, : len(METER_CLASSES)], 1e-4, 1.0)
    p_m = p_m / np.maximum(p_m.sum(axis=1, keepdims=True), 1e-6)
    emit += meter_weight * np.log(p_m[:, arr_cls])
    if downbeat_prob_b is not None:
        is_db_state = (arr_s == 0.0).astype(np.float64)
        emit += downbeat_weight * (downbeat_prob_b[:, None] * is_db_state[None, :])

    trans = np.full((n_states, n_states), -splice_penalty, dtype=np.float64)
    for i in range(n_states):
        mi, si = state_m[i], state_s[i]
        for j in range(n_states):
            mj, sj = state_m[j], state_s[j]
            if mi == mj and sj == (si + 1) % mi:
                trans[i, j] = 0.0
            elif si == mi - 1 and sj == 0 and mi != mj:
                trans[i, j] = -meter_switch_penalty

    dp = np.full((n, n_states), -1e18, dtype=np.float64)
    back = np.zeros((n, n_states), dtype=np.int32)
    dp[0] = emit[0]
    for k in range(1, n):
        scores = dp[k - 1][:, None] + trans
        best_prev = np.argmax(scores, axis=0)
        back[k] = best_prev
        dp[k] = scores[best_prev, np.arange(n_states)] + emit[k]

    path = np.zeros(n, dtype=np.int32)
    path[-1] = int(np.argmax(dp[-1]))
    for k in range(n - 2, -1, -1):
        path[k] = back[k + 1, path[k + 1]]

    return [state_s[int(st)] + 1 for st in path], [state_m[int(st)] for st in path]


def _align_bar_and_phrase(
    beat_times: np.ndarray,
    z4_full: np.ndarray,
    z16_full: np.ndarray,
    fps: int = FPS,
    allow_splice_flips: bool = False,
    meter_prob_full: Optional[np.ndarray] = None,
    downbeat_prob_full: Optional[np.ndarray] = None,
) -> Tuple[List[int], int, int, List[int]]:
    if len(beat_times) == 0:
        return [], 0, 4, []
    f_coords = np.clip(beat_times * fps, 0.0, len(z4_full) - 1.0001)
    idx0 = np.floor(f_coords).astype(np.int64)
    idx1 = np.minimum(idx0 + 1, len(z4_full) - 1)
    frac = f_coords - idx0
    z4_b = (1.0 - frac) * z4_full[idx0] + frac * z4_full[idx1]
    z16_b = (1.0 - frac) * z16_full[idx0] + frac * z16_full[idx1]

    ks = np.arange(len(beat_times), dtype=np.float64)
    dom_meter = 4
    decoded_meters: List[int] = [4] * len(beat_times)

    if meter_prob_full is not None and meter_prob_full.shape[0] >= len(METER_CLASSES):
        mp_std = meter_prob_full[: len(METER_CLASSES)]
        mp_b = ((1.0 - frac)[None, :] * mp_std[:, idx0] + frac[None, :] * mp_std[:, idx1]).T
        mean_mp = np.mean(mp_b, axis=0)
        top_cls = int(np.argmax(mean_mp))
        dom_meter = METER_CLASSES[top_cls]
        top_conf = float(mean_mp[top_cls])

        db_b = (
            _sample_signal_local_max(downbeat_prob_full, beat_times, fps=fps, radius=1)
            if downbeat_prob_full is not None
            else None
        )
        if (not allow_splice_flips) and top_conf >= 0.72:
            best_psi = 0
            best_score = -1e18
            for psi in range(dom_meter):
                target = np.exp(1j * (2.0 * np.pi / float(dom_meter)) * (ks + psi))
                score = float(np.sum(np.real(z4_b * np.conj(target))))
                if db_b is not None:
                    score += 0.35 * float(np.sum(db_b[((np.arange(len(beat_times)) + psi) % dom_meter) == 0]))
                if score > best_score:
                    best_score = score
                    best_psi = psi
            beat_numbers = [int((k + best_psi) % dom_meter) + 1 for k in range(len(beat_times))]
            decoded_meters = [dom_meter] * len(beat_times)
        else:
            beat_numbers, decoded_meters = _viterbi_multi_meter_bar_numbers(
                z4_b, mp_b, downbeat_prob_b=db_b
            )
            if decoded_meters:
                vals, cnts = np.unique(decoded_meters, return_counts=True)
                dom_meter = int(vals[int(np.argmax(cnts))])
            best_psi = (beat_numbers[0] - 1) % dom_meter
    else:
        if allow_splice_flips:
            beat_numbers = _viterbi_bar_numbers(z4_b, meter=4, transition_penalty=5.5)
            best_psi = (beat_numbers[0] - 1) % 4
        else:
            best_psi = 0
            best_score = -1e18
            for psi in range(4):
                target = np.exp(1j * (2.0 * np.pi / 4.0) * (ks + psi))
                score = float(np.sum(np.real(z4_b * np.conj(target))))
                if score > best_score:
                    best_score = score
                    best_psi = psi
            beat_numbers = [int((k + best_psi) % 4) + 1 for k in range(len(beat_times))]

    best_p16 = 0
    best_p16_score = -1e18
    phrase_len = 4 * dom_meter
    for bar_idx in range(4):
        beat_shift = bar_idx * dom_meter
        target16 = np.exp(1j * (2.0 * np.pi / float(phrase_len)) * (ks + best_psi + beat_shift))
        score = float(np.sum(np.real(z16_b * np.conj(target16))))
        if score > best_p16_score:
            best_p16_score = score
            best_p16 = beat_shift

    return beat_numbers, best_p16, dom_meter, decoded_meters


def _rhythmic_activity_weights(z1: np.ndarray, beat_prob: Optional[np.ndarray], fps: int) -> np.ndarray:
    mag = np.clip(np.abs(z1), 0.0, 1.0)
    if beat_prob is None:
        return mag
    win = max(5, int(round(1.5 * fps)))
    env = maximum_filter1d(beat_prob.astype(np.float64), size=win, mode="nearest")
    env = uniform_filter1d(env, size=max(3, fps // 2), mode="nearest")
    act = np.clip(env / 0.45, 0.05, 1.0)
    return mag * act


def decode_phaseit_grid(
    phase_beat: np.ndarray,
    phase_bar: np.ndarray,
    phase_phrase: np.ndarray,
    log_tempo: np.ndarray,
    anchor_prob: np.ndarray,
    elasticity: np.ndarray,
    beat_prob: Optional[np.ndarray] = None,
    downbeat_prob: Optional[np.ndarray] = None,
    meter_prob: Optional[np.ndarray] = None,
    fps: int = FPS,
    mode: Literal["auto", "constant", "elastic"] = "auto",
    anchor_thresh: float = 0.45,
    octave_disambiguate: bool = True,
    bpm_min: float = MIN_BPM,
    bpm_max: float = MAX_BPM,
) -> DecodedGrid:
    """Decode PhaseIt oscillator outputs into a `DecodedGrid` with per-beat meter metadata."""
    t_len = phase_beat.shape[1]
    times = np.arange(t_len, dtype=np.float64) / float(fps)

    z1 = phase_beat[0].astype(np.float64) + 1j * phase_beat[1].astype(np.float64)
    z4 = phase_bar[0].astype(np.float64) + 1j * phase_bar[1].astype(np.float64)
    z16 = phase_phrase[0].astype(np.float64) + 1j * phase_phrase[1].astype(np.float64)
    weights = _rhythmic_activity_weights(z1, beat_prob, fps=fps)
    u1 = z1 / np.maximum(np.abs(z1), 1e-6)
    omega_obs = np.clip(np.exp(log_tempo.astype(np.float64)), bpm_min / 60.0, bpm_max / 60.0)

    anchors_frames: List[int] = []
    if mode != "constant" and t_len > 6 * fps:
        peaks, _ = find_peaks(anchor_prob, height=anchor_thresh, distance=4 * fps)
        margin = 2 * fps
        anchors_frames = [int(p) for p in peaks if margin <= p <= t_len - margin]

    bounds = [0] + anchors_frames + [t_len]
    all_beats: List[BeatEntry] = []
    all_meters: List[int] = []
    seg_regimes: List[str] = []
    seg_meters: List[int] = []
    phrase_offset = 0

    for seg_i in range(len(bounds) - 1):
        s, e = bounds[seg_i], bounds[seg_i + 1]
        if e - s < int(1.0 * fps):
            continue
        seg_t = times[s:e]
        seg_u1 = u1[s:e]
        seg_w = weights[s:e]
        seg_om = omega_obs[s:e]
        seg_el = elasticity[s:e]

        om_init = _weighted_median(seg_om, seg_w)
        om_opt, phi0_abs, coherence, rms_err_ms = _coherent_phasor_fit(
            seg_t, seg_u1, seg_w, om_init, bpm_min=bpm_min, bpm_max=bpm_max
        )
        mean_el = float(np.mean(seg_el))
        use_constant = (
            mode == "constant"
            or (mode == "auto" and mean_el < 0.62 and coherence >= 0.72 and rms_err_ms <= 16.0)
        )
        if use_constant:
            if octave_disambiguate and beat_prob is not None:
                om_opt, phi0_abs = _disambiguate_constant_octave(
                    seg_t, om_opt, phi0_abs, beat_prob, fps=fps, bpm_min=bpm_min, bpm_max=bpm_max
                )
            seg_regimes.append("constant")
            phi_seg = om_opt * seg_t + phi0_abs
            om_seg = np.full_like(seg_t, om_opt)
            b_times, b_oms = _extract_integer_crossings(seg_t, phi_seg, om_seg)
        else:
            seg_regimes.append("elastic")
            phi_s, om_s = _rts_kalman_pll(
                seg_t, seg_u1, seg_w, seg_om, seg_el,
                dt=1.0 / fps, bpm_min=bpm_min, bpm_max=bpm_max,
            )
            b_times, b_oms = _extract_integer_crossings(seg_t, phi_s, om_s)

        if len(b_times) == 0:
            continue
        if all_beats:
            min_t = all_beats[-1].time_sec + 0.20
            keep = b_times >= min_t
            b_times = b_times[keep]
            b_oms = b_oms[keep]
            if len(b_times) == 0:
                continue

        b_nums, p16, seg_m, beat_ms = _align_bar_and_phrase(
            b_times, z4, z16, fps=fps, allow_splice_flips=(not use_constant),
            meter_prob_full=meter_prob, downbeat_prob_full=downbeat_prob,
        )
        seg_meters.append(seg_m)
        if seg_i == 0:
            phrase_offset = p16

        for t_s, om_b, bn, bm in zip(b_times, b_oms, b_nums, beat_ms):
            bpm_x100 = int(round(float(om_b) * 60.0 * 100.0))
            all_beats.append(
                BeatEntry(
                    beat_number=bn,
                    tempo_x100=bpm_x100,
                    time_ms=int(round(float(t_s) * 1000.0)),
                    time_sec=float(t_s),
                )
            )
            all_meters.append(int(bm))

    if len(seg_regimes) <= 1:
        overall_regime = seg_regimes[0] if seg_regimes else "constant"
    elif all(r == "constant" for r in seg_regimes):
        overall_regime = "piecewise"
    else:
        overall_regime = "elastic"

    med_bpm = float(np.median([b.tempo_x100 / 100.0 for b in all_beats])) if all_beats else 120.0
    if seg_meters:
        vals, cnts = np.unique(seg_meters, return_counts=True)
        dom_meter = int(vals[int(np.argmax(cnts))])
    else:
        dom_meter = 4

    return DecodedGrid(
        beats=all_beats,
        regime=overall_regime,
        anchors_sec=[f / float(fps) for f in anchors_frames],
        segment_regimes=seg_regimes,
        median_bpm=med_bpm,
        phrase_offset_beats=phrase_offset,
        dominant_meter=dom_meter,
        meter_per_beat=all_meters,
    )


def _compute_whole_song_coherence(
    phase_beat: np.ndarray,
    beat_prob: Optional[np.ndarray],
    log_tempo: np.ndarray,
    fps: int = FPS,
) -> Tuple[float, float, float]:
    """Compute whole-song coherent phasor fit `(full_coh, rms_err_ms, const_bpm_raw)`."""
    t_len = phase_beat.shape[1]
    if t_len < 4 * fps:
        return 0.0, 999.0, 120.0
    times = np.arange(t_len, dtype=np.float64) / float(fps)
    z1 = phase_beat[0].astype(np.float64) + 1j * phase_beat[1].astype(np.float64)
    w = _rhythmic_activity_weights(z1, beat_prob, fps=fps)
    u1 = z1 / np.maximum(np.abs(z1), 1e-6)
    om = np.clip(np.exp(log_tempo.astype(np.float64)), MIN_BPM / 60.0, MAX_BPM / 60.0)
    om_init = _weighted_median(om, w)
    om_opt, phi0_abs, coh, rms_ms = _coherent_phasor_fit(times, u1, w, om_init)
    if beat_prob is not None:
        om_opt, _ = _disambiguate_constant_octave(times, om_opt, phi0_abs, beat_prob, fps=fps)
    return float(coh), float(rms_ms), float(om_opt * 60.0)


# --- Meter Scaling, Integer-Safe DAW Pre-Roll & Drift-Compensated TimeAxis Builder ---

def _resolve_meter_and_quarter_bpm(meter_pulses: int, beat_bpm: float) -> Tuple[int, int, float]:
    """Map PhaseIt pulse meter `M` and `beat_bpm` -> `(numerator, denominator, quarter_bpm)`.

    Compound/odd eighth-note meters (`6/8`, `7/8`) scale ticks/blicks by `4 / 8 = 0.5`
    (`240` ticks / `352,800,000` blicks per pulse at `quarter_bpm = beat_bpm * 0.5`),
    so 6 eighth-note pulses equal 1440 ticks = 3 quarter notes with zero 2x stretch.
    """
    m = int(meter_pulses)
    bpm = float(beat_bpm)
    if m in (2, 3, 4, 5):
        return m, 4, bpm
    if m in (6, 7):
        if bpm >= 130.0:
            return m, 8, bpm * 0.5
        return m, 4, bpm
    return 4, 4, bpm


def _build_daw_safe_preroll(
    t_db0: float,
    t_db1: Optional[float],
    num: int,
    denom: int,
    bpm0: float,
    resolution: int = 480,
) -> Tuple[List[TempoPoint], List[MeterPoint], int, int, int]:
    """Build spike-free integer-meter DAW pre-roll locking audio Bar 1/2 to `off_vocal.wav`.

    Quantizes pickup beats strictly in native denominator units (`unit_ticks = resolution * 4 // denom`)
    so odd `/8` pickups in `6/8` or `7/8` always emit exact integer numerators (`rem_units >= 1`).

    Returns `(preroll_tempos, preroll_meters, anchor_tick, anchor_bar, start_db_idx)`.
    """
    bpm0 = float(np.clip(bpm0, 30.0, 260.0))
    unit_ticks = (int(resolution) * 4) // int(denom)
    quarters_per_unit = 4.0 / float(denom)
    dt_unit = (60.0 / bpm0) * quarters_per_unit

    # Case 1: Near-zero downbeat (<40 ms) snaps directly to t=0.0s
    if t_db0 < 0.040:
        return (
            [TempoPoint(position_tick=0, bpm=round(bpm0, 4))],
            [MeterPoint(bar_index=0, numerator=num, denominator=denom)],
            0,
            0,
            0,
        )

    def _emit_for(
        target_t: float, db_idx: int, lo_ratio: float, hi_ratio: float
    ) -> Optional[Tuple[List[TempoPoint], List[MeterPoint], int, int, int]]:
        k_units = max(1, int(round(target_t / dt_unit)))
        bpm_pre = (k_units * quarters_per_unit * 60.0) / target_t
        if 30.0 <= bpm_pre <= 260.0 and (lo_ratio * bpm0 <= bpm_pre <= hi_ratio * bpm0):
            full_bars, rem_units = divmod(k_units, num)
            anchor_tick = k_units * unit_ticks
            if rem_units == 0:
                meters = [MeterPoint(bar_index=0, numerator=num, denominator=denom)]
                anchor_bar = full_bars
            else:
                meters = [
                    MeterPoint(bar_index=0, numerator=rem_units, denominator=denom),
                    MeterPoint(bar_index=1, numerator=num, denominator=denom),
                ]
                anchor_bar = 1 + full_bars
            tempos = [TempoPoint(position_tick=0, bpm=round(bpm_pre, 4))]
            if abs(bpm_pre - bpm0) >= 0.01:
                tempos.append(TempoPoint(position_tick=anchor_tick, bpm=round(bpm0, 4)))
            return tempos, meters, anchor_tick, anchor_bar, db_idx
        return None

    # Case 2a: Prefer t_db0 when 1-beat/pickup quantization stays tight within [-18%, +20%]
    if t_db0 >= 0.65 * dt_unit:
        tight = _emit_for(t_db0, 0, 0.82, 1.20)
        if tight is not None:
            return tight

    # Case 2b: Target t_db1 (>= 4 units) to avoid single-beat +33% / -24% pickup spikes
    if t_db1 is not None and float(t_db1) > max(t_db0 + 0.5 * dt_unit, 0.5):
        second = _emit_for(float(t_db1), 1, 0.78, 1.25)
        if second is not None:
            return second

    # Case 2c: Wider fallback on t_db0
    if t_db0 >= 0.65 * dt_unit:
        wide = _emit_for(t_db0, 0, 0.65, 1.55)
        if wide is not None:
            return wide

    # Case 3: Short lead-in (40 ms .. <0.65*dt_unit) -> stretch one full native Bar 0 to t_db1
    target_t = (
        float(t_db1)
        if (t_db1 is not None and (0.5 * num * dt_unit) <= (float(t_db1) - t_db0) <= (1.5 * num * dt_unit))
        else (t_db0 + num * dt_unit)
    )
    if target_t > 0.05:
        bpm_pre = (num * quarters_per_unit * 60.0) / target_t
        if 30.0 <= bpm_pre <= 260.0 and 0.65 * bpm0 <= bpm_pre <= 1.55 * bpm0:
            anchor_tick = num * unit_ticks
            tempos = [TempoPoint(position_tick=0, bpm=round(bpm_pre, 4))]
            if abs(bpm_pre - bpm0) >= 0.01:
                tempos.append(TempoPoint(position_tick=anchor_tick, bpm=round(bpm0, 4)))
            return (
                tempos,
                [MeterPoint(bar_index=0, numerator=num, denominator=denom)],
                anchor_tick,
                1,
                1,
            )

    # Case 4: Hard safety fallback
    return (
        [TempoPoint(position_tick=0, bpm=round(bpm0, 4))],
        [MeterPoint(bar_index=0, numerator=num, denominator=denom)],
        0,
        0,
        0,
    )


def _compute_tempo_spread_and_plateaus(
    phase_beat: np.ndarray,
    log_tempo: np.ndarray,
    beat_prob: Optional[np.ndarray],
    fps: int = FPS,
    min_seg_sec: int = 14,
    min_act_sec: int = 10,
    min_rel_step: float = 0.04,
    max_k: int = 5,
) -> Tuple[List[Tuple[int, int, float, float, float, float]], float]:
    """Detect 2+ sustained, locally coherent constant-BPM plateaus via exact 1D K-segment DP.

    Returns `(plateaus, tempo_spread)` where each plateau tuple is
    `(start_sec, end_sec, bpm, phi0, coherence, rms_ms)` and `tempo_spread` is the
    10-second sliding-window weighted-median BPM spread `(p90 - p10) / p50`.
    """
    t_len = phase_beat.shape[1]
    times = np.arange(t_len, dtype=np.float64) / float(fps)
    z1 = phase_beat[0].astype(np.float64) + 1j * phase_beat[1].astype(np.float64)
    w = _rhythmic_activity_weights(z1, beat_prob, fps=fps)
    u1 = z1 / np.maximum(np.abs(z1), 1e-6)
    om = np.clip(np.exp(log_tempo.astype(np.float64)), MIN_BPM / 60.0, MAX_BPM / 60.0)
    log_om = np.log(om)

    n = t_len // fps
    if n < 10:
        return [], 0.0

    sec_w = np.array([float(np.mean(w[i * fps : (i + 1) * fps])) for i in range(n)], dtype=np.float64)
    sec_lo = np.array(
        [_weighted_median(log_om[i * fps : (i + 1) * fps], w[i * fps : (i + 1) * fps]) for i in range(n)],
        dtype=np.float64,
    )
    act = sec_w >= 0.15
    aw = np.where(act, sec_w, 0.0)

    win_bpms: List[float] = []
    for i in range(0, max(1, n - 9), 5):
        sw_i = aw[i : i + 10]
        if float(sw_i.sum()) >= 1.5:
            win_bpms.append(float(np.exp(_weighted_median(sec_lo[i : i + 10], sw_i)) * 60.0))
    if len(win_bpms) >= 3:
        p10, p50, p90 = np.percentile(win_bpms, [10, 50, 90])
        tempo_spread = float((p90 - p10) / max(p50, 1.0))
    else:
        tempo_spread = 0.0

    if n < 2 * min_seg_sec or tempo_spread < 0.035:
        return [], tempo_spread

    cw = np.concatenate([[0.0], np.cumsum(aw)])
    cx = np.concatenate([[0.0], np.cumsum(aw * sec_lo)])
    cx2 = np.concatenate([[0.0], np.cumsum(aw * sec_lo * sec_lo)])
    ca = np.concatenate([[0], np.cumsum(act.astype(np.int32))])

    tot_w = float(cw[n])
    if tot_w < 1.0:
        return [], tempo_spread
    mean_all = float(cx[n] / tot_w)
    sse_1 = max(0.0, float(cx2[n] - tot_w * mean_all * mean_all))
    if sse_1 < 1e-6:
        return [], tempo_spread

    inf = 1e18
    cost = np.full((n + 1, n + 1), inf, dtype=np.float64)
    for i in range(n):
        j_start = i + min_seg_sec
        if j_start > n:
            break
        js = np.arange(j_start, n + 1)
        a_cnt = ca[js] - ca[i]
        w_ij = cw[js] - cw[i]
        ok = (a_cnt >= min_act_sec) & (w_ij > 1e-4)
        if not np.any(ok):
            continue
        js_ok = js[ok]
        w_ok = w_ij[ok]
        x_ok = cx[js_ok] - cx[i]
        x2_ok = cx2[js_ok] - cx2[i]
        cost[i, js_ok] = np.maximum(0.0, x2_ok - (x_ok * x_ok) / w_ok)

    def _fit_seg(s_sec: int, e_sec: int) -> Tuple[float, float, float, float]:
        s_f = int(s_sec * fps)
        e_f = min(t_len, int(e_sec * fps))
        trim = min(int(1.5 * fps), max(0, (e_f - s_f) // 6))
        sub_t, sub_u1, sub_w = times[s_f:e_f], u1[s_f:e_f], w[s_f:e_f]
        om_init = _weighted_median(om[s_f + trim : e_f - trim], w[s_f + trim : e_f - trim])
        om_opt, phi0, coh, rms_ms = _coherent_phasor_fit(
            sub_t, sub_u1, sub_w, om_init, search_ratio=0.14
        )
        om_opt, phi0 = _disambiguate_constant_octave(sub_t, om_opt, phi0, beat_prob, fps=fps)
        return float(om_opt * 60.0), float(phi0), float(coh), float(rms_ms)

    dp = np.full((max_k + 1, n + 1), inf, dtype=np.float64)
    back = np.full((max_k + 1, n + 1), -1, dtype=np.int32)
    dp[1, :] = cost[0, :]
    back[1, :] = 0
    for k in range(2, max_k + 1):
        for j in range(k * min_seg_sec, n + 1):
            cands = dp[k - 1, : j - min_seg_sec + 1] + cost[: j - min_seg_sec + 1, j]
            best_i = int(np.argmin(cands))
            if cands[best_i] < inf * 0.5:
                dp[k, j] = cands[best_i]
                back[k, j] = best_i

    best_plateaus: List[Tuple[int, int, float, float, float, float]] = []
    prev_sse = sse_1
    for k in range(2, max_k + 1):
        if dp[k, n] >= inf * 0.5:
            break
        r2_tot = (sse_1 - dp[k, n]) / max(sse_1, 1e-9)
        r2_inc = (prev_sse - dp[k, n]) / max(sse_1, 1e-9)
        if r2_tot < 0.60 or (k > 2 and best_plateaus and r2_inc < 0.12):
            if best_plateaus:
                break
            continue
        bounds = [n]
        cur = n
        for kk in range(k, 0, -1):
            cur = int(back[kk, cur])
            bounds.append(cur)
        bounds.reverse()
        fitted = [(s, e) + _fit_seg(s, e) for s, e in zip(bounds[:-1], bounds[1:])]
        valid = all(p[4] >= 0.55 and p[5] <= 60.0 for p in fitted)
        if valid:
            for a, b in zip(fitted[:-1], fitted[1:]):
                if abs(b[2] - a[2]) / max(min(a[2], b[2]), 1.0) < min_rel_step:
                    valid = False
                    break
        if valid:
            best_plateaus = fitted
            prev_sse = dp[k, n]
        elif k >= 4 and not best_plateaus:
            # Allow k=3 (e.g., A->B->A) to succeed when k=2 fails; bail after k=4 if still failing.
            break

    return best_plateaus, tempo_spread


def _build_piecewise_plateau_time_axis(
    plateaus: List[Tuple[int, int, float, float, float, float]],
    phase_beat: np.ndarray,
    phase_bar: np.ndarray,
    phase_phrase: np.ndarray,
    beat_prob: Optional[np.ndarray],
    downbeat_prob: Optional[np.ndarray],
    meter_prob: Optional[np.ndarray],
    cfg: PipelineConfig,
    backend_label: str = "phaseit",
) -> TimeAxis:
    """Stitch verified constant-BPM plateaus into a spike-free piecewise `TimeAxis`.

    Every inter-plateau transition bar/pickup is strictly bounded within `[30.0, 260.0] BPM`
    and `[0.65x, 1.55x]` of the adjacent plateau BPMs (backing up 1 bar or absorbing exact ticks
    when a splice lands mid-bar).
    """
    t_len = phase_beat.shape[1]
    times = np.arange(t_len, dtype=np.float64) / float(FPS)
    z4 = phase_bar[0].astype(np.float64) + 1j * phase_bar[1].astype(np.float64)
    z16 = phase_phrase[0].astype(np.float64) + 1j * phase_phrase[1].astype(np.float64)

    plat_grids = []
    for s_sec, e_sec, bpm_s, phi0_s, coh_s, rms_s in plateaus:
        s_f = int(s_sec * FPS)
        e_f = min(t_len, int(e_sec * FPS))
        om_s = bpm_s / 60.0
        seg_t = times[s_f:e_f]
        phi_seg = om_s * seg_t + phi0_s
        om_seg = np.full_like(seg_t, om_s)
        b_times, _ = _extract_integer_crossings(seg_t, phi_seg, om_seg)
        b_nums, _, seg_m, _ = _align_bar_and_phrase(
            b_times,
            z4,
            z16,
            fps=FPS,
            allow_splice_flips=False,
            meter_prob_full=meter_prob,
            downbeat_prob_full=downbeat_prob,
        )
        dbs = [float(t) for t, bn in zip(b_times, b_nums) if bn == 1]
        num, denom, q_bpm = _resolve_meter_and_quarter_bpm(seg_m, bpm_s)
        if num == 4 and denom == 4 and abs(cfg.bpm_multiplier - 1.0) < 1e-6:
            q_bpm = normalize_bpm_value(
                q_bpm,
                multiplier=1.0,
                auto_normalize=cfg.auto_normalize_bpm,
                min_bpm=cfg.bpm_norm_min,
                max_bpm=cfg.bpm_norm_max,
            )
        else:
            q_bpm = float(np.clip(q_bpm * cfg.bpm_multiplier, 30.0, 260.0))
        plat_grids.append((s_sec, e_sec, q_bpm, num, denom, dbs, coh_s, rms_s))

    s0, _e0, bpm0, num0, denom0, dbs0, _coh0, _rms0 = plat_grids[0]
    t_db0 = dbs0[0] if dbs0 else 0.0
    t_db1 = dbs0[1] if len(dbs0) >= 2 else None
    tempos, meters, cur_tick, cur_bar, start_idx = _build_daw_safe_preroll(
        t_db0=t_db0,
        t_db1=t_db1,
        num=num0,
        denom=denom0,
        bpm0=bpm0,
        resolution=cfg.resolution,
    )
    cur_t = 0.0 if (start_idx == 0 and cur_tick == 0) else (dbs0[start_idx] if start_idx < len(dbs0) else t_db0)
    cur_bpm = float(bpm0)
    cur_num, cur_denom = int(num0), int(denom0)

    for idx in range(1, len(plat_grids)):
        si, _ei, bpm_i, num_i, denom_i, dbs_i, _coh_i, _rms_i = plat_grids[idx]
        t_change = float(si)
        for dt_cand in dbs_i:
            if dt_cand >= si - 0.25:
                t_change = float(dt_cand)
                break

        unit_ticks = (int(cfg.resolution) * 4) // cur_denom
        bar_ticks = cur_num * unit_ticks
        dt_unit = (60.0 / cur_bpm) * (4.0 / float(cur_denom))
        dt_bar = (bar_ticks / float(cfg.resolution)) * (60.0 / cur_bpm)

        dt_elapsed = max(0.0, t_change - cur_t)
        n_full_bars = max(0, int(np.floor(dt_elapsed / max(dt_bar, 0.2))))
        rem_t = t_change - (cur_t + n_full_bars * dt_bar)

        # Strict seam BPM guard bounded within [30, 260] and [0.65x, 1.55x] of adjacent plateaus.
        seam_lo = max(30.0, 0.65 * cur_bpm, 0.65 * min(cur_bpm, bpm_i))
        seam_hi = min(260.0, 1.55 * cur_bpm, 1.55 * max(cur_bpm, bpm_i))

        if rem_t >= 0.040:
            backed_up = False
            if rem_t < 0.65 * dt_unit and n_full_bars >= 1:
                n_full_bars -= 1
                rem_t += dt_bar
                backed_up = True

            k_u = max(1, int(round(rem_t / dt_unit)))
            trans_bpm = (k_u * (4.0 / float(cur_denom)) * 60.0) / rem_t
            if (not (seam_lo <= trans_bpm <= seam_hi)) and (not backed_up) and n_full_bars >= 1:
                n_full_bars -= 1
                rem_t += dt_bar
                k_u = max(1, int(round(rem_t / dt_unit)))
                trans_bpm = (k_u * (4.0 / float(cur_denom)) * 60.0) / rem_t

            cur_tick += n_full_bars * bar_ticks
            cur_bar += n_full_bars
            cur_t += n_full_bars * dt_bar

            if seam_lo <= trans_bpm <= seam_hi:
                if abs(trans_bpm - tempos[-1].bpm) >= 0.01:
                    if cur_tick > tempos[-1].position_tick:
                        tempos.append(TempoPoint(position_tick=cur_tick, bpm=round(trans_bpm, 4)))
                    else:
                        tempos[-1] = TempoPoint(position_tick=cur_tick, bpm=round(trans_bpm, 4))
                fb, ru = divmod(k_u, cur_num)
                if ru > 0:
                    if meters[-1].bar_index == cur_bar:
                        meters[-1] = MeterPoint(bar_index=cur_bar, numerator=ru, denominator=cur_denom)
                    else:
                        meters.append(MeterPoint(bar_index=cur_bar, numerator=ru, denominator=cur_denom))
                    cur_bar += 1 + fb
                else:
                    cur_bar += fb
                cur_tick += k_u * unit_ticks
                cur_t = t_change
            else:
                # Zero-spike fallback: hold cur_bpm across the fractional seam ticks.
                dtick_exact = int(round(rem_t * (cur_bpm / 60.0) * cfg.resolution))
                cur_tick += dtick_exact
                cur_t += (dtick_exact / float(cfg.resolution)) * (60.0 / cur_bpm)
        else:
            cur_tick += n_full_bars * bar_ticks
            cur_bar += n_full_bars
            cur_t += n_full_bars * dt_bar
            dtick_exact = int(round(rem_t * (cur_bpm / 60.0) * cfg.resolution))
            if dtick_exact > 0:
                cur_tick += dtick_exact
                cur_t += (dtick_exact / float(cfg.resolution)) * (60.0 / cur_bpm)

        if meters[-1].numerator != num_i or meters[-1].denominator != denom_i:
            if meters[-1].bar_index == cur_bar:
                meters[-1] = MeterPoint(bar_index=cur_bar, numerator=num_i, denominator=denom_i)
            else:
                meters.append(MeterPoint(bar_index=cur_bar, numerator=num_i, denominator=denom_i))
        if cur_tick > tempos[-1].position_tick:
            tempos.append(TempoPoint(position_tick=cur_tick, bpm=round(bpm_i, 4)))
        else:
            tempos[-1] = TempoPoint(position_tick=cur_tick, bpm=round(bpm_i, 4))
        cur_bpm = float(bpm_i)
        cur_num, cur_denom = int(num_i), int(denom_i)

    longest = max(plat_grids, key=lambda x: x[1] - x[0])
    mean_coh = float(np.mean([p[6] for p in plat_grids]))
    return TimeAxis(
        tempos,
        resolution=cfg.resolution,
        meters=meters,
        backend=backend_label,
        regime="piecewise",
        coherence=round(mean_coh, 4),
        dominant_meter=f"{longest[3]}/{longest[4]}",
        primary_bpm=round(longest[2], 2),
    )


def _group_beats_into_bars(grid: DecodedGrid) -> List[Tuple[float, float, int, int]]:
    """Group decoded beats into `(start_sec, end_sec, pulse_count, bar_meter)` tuples."""
    beats = grid.beats
    if not beats:
        return []
    m_per_b = grid.meter_per_beat or [grid.dominant_meter] * len(beats)
    db_idxs = [i for i, b in enumerate(beats) if b.beat_number == 1]
    if len(db_idxs) < 2:
        return []
    bars: List[Tuple[float, float, int, int]] = []
    for k in range(len(db_idxs) - 1):
        i0, i1 = db_idxs[k], db_idxs[k + 1]
        t0 = float(beats[i0].time_sec)
        t1 = float(beats[i1].time_sec)
        if t1 <= t0 + 0.15:
            continue
        cnt = i1 - i0
        seg_ms = m_per_b[i0:i1]
        vals, cnts = np.unique(seg_ms, return_counts=True)
        bar_m = int(vals[int(np.argmax(cnts))])
        # Trust actual pulse count if valid meter 2..7, otherwise dominant bar_m
        pulse_m = cnt if 2 <= cnt <= 7 else bar_m
        bars.append((t0, t1, pulse_m, bar_m))
    return bars


def build_tempo_map_from_phaseit_grid(
    grid: DecodedGrid,
    full_coh: float,
    rms_err_ms: float,
    const_bpm_raw: float,
    constant_bpm: bool = False,
    resolution: int = 480,
    bpm_multiplier: float = 1.0,
    auto_normalize: bool = True,
    bpm_norm_min: float = 85.0,
    bpm_norm_max: float = 170.0,
    backend_label: str = "phaseit",
    max_bar_drift_sec: float = 0.025,
    is_clean_constant: Optional[bool] = None,
    mean_meter_probs: Optional[np.ndarray] = None,
) -> TimeAxis:
    """Convert a PhaseIt `DecodedGrid` into a drift-compensated piecewise `TimeAxis`."""
    raw_dom_m = int(grid.dominant_meter or 4)
    num, denom, q_bpm = _resolve_meter_and_quarter_bpm(raw_dom_m, const_bpm_raw)

    # Meter-safe normalization: only fold 4/4 tracks automatically (odd meters preserve bar integrity)
    if num == 4 and denom == 4 and abs(bpm_multiplier - 1.0) < 1e-6:
        bpm0 = normalize_bpm_value(q_bpm, multiplier=1.0, auto_normalize=auto_normalize, min_bpm=bpm_norm_min, max_bpm=bpm_norm_max)
    else:
        bpm0 = float(np.clip(q_bpm * float(bpm_multiplier), 30.0, 260.0))

    dbs = [float(b.time_sec) for b in grid.beats if b.beat_number == 1]
    t_db0 = dbs[0] if dbs else (float(grid.beats[0].time_sec) if grid.beats else 0.0)
    t_db1 = dbs[1] if len(dbs) >= 2 else None

    if is_clean_constant is None:
        use_const_grid = bool(constant_bpm) or (full_coh >= 0.75 and rms_err_ms <= 28.0)
    else:
        use_const_grid = bool(constant_bpm) or bool(is_clean_constant)

    if use_const_grid or len(dbs) < 4:
        tempos, meters, _anc_t, _anc_b, _sdb = _build_daw_safe_preroll(
            t_db0=t_db0, t_db1=t_db1, num=num, denom=denom, bpm0=bpm0, resolution=resolution
        )
        return TimeAxis(
            tempos,
            resolution=resolution,
            meters=meters,
            backend=backend_label,
            regime="constant",
            coherence=round(float(full_coh), 4),
            dominant_meter=f"{num}/{denom}",
            primary_bpm=round(bpm0, 2),
        )

    # Bar-anchored drift-compensated piecewise compactor (seam-safe)
    bars = _group_beats_into_bars(grid)
    if len(bars) < 2:
        tempos, meters, _anc_t, _anc_b, _sdb = _build_daw_safe_preroll(
            t_db0=t_db0, t_db1=t_db1, num=num, denom=denom, bpm0=bpm0, resolution=resolution
        )
        return TimeAxis(
            tempos,
            resolution=resolution,
            meters=meters,
            backend=backend_label,
            regime="constant",
            coherence=round(float(full_coh), 4),
            dominant_meter=f"{num}/{denom}",
            primary_bpm=round(bpm0, 2),
        )

    t0_first, t1_first, _p0, _bm0 = bars[0]
    first_bpm = float(np.clip(bpm0, 30.0, 260.0))
    pre_tempos, meters, cur_tick, cur_bar, start_idx = _build_daw_safe_preroll(
        t_db0=t0_first, t_db1=t1_first, num=num, denom=denom, bpm0=first_bpm, resolution=resolution
    )
    tempos: List[TempoPoint] = list(pre_tempos)

    bpm_lo = max(30.0, 0.72 * first_bpm)
    bpm_hi = min(260.0, 1.38 * first_bpm)

    # Build cumulative tick & time anchors for bars[start_idx:], absorbing seam glitches
    # and requiring >=4 consecutive Viterbi bars + meter_prob support to switch meter.
    sub_bars = bars[start_idx:]
    raw_b_meters = [b[3] for b in sub_bars]
    anchor_ticks: List[int] = [cur_tick]
    anchor_times: List[float] = [0.0 if (start_idx == 0 and cur_tick == 0) else float(sub_bars[0][0])]
    meter_events: List[Tuple[int, int, int]] = []  # (bar_index, num, denom)

    cur_num, cur_denom = num, denom
    running_bar_idx = cur_bar
    pending_m: Optional[int] = None
    pending_run = 0
    for bi, (bt0, bt1, _pulse_cnt, bar_m) in enumerate(sub_bars):
        # Meter switch confirmation: >=4 consecutive Viterbi bars AND meter_prob support
        cand_m = int(bar_m) if 2 <= int(bar_m) <= 7 else cur_num
        if cand_m != cur_num:
            if pending_m == cand_m:
                pending_run += 1
            else:
                pending_m = cand_m
                pending_run = 1
            m_supported = True
            if mean_meter_probs is not None and cand_m in METER_CLASSES:
                c_idx = METER_CLASSES.index(cand_m)
                m_supported = float(mean_meter_probs[c_idx]) >= 0.25
            if pending_run >= 4 and m_supported:
                bn, bd, _ = _resolve_meter_and_quarter_bpm(
                    cand_m, first_bpm if bd_check(cand_m) else first_bpm * 2.0
                )
                cur_num, cur_denom = bn, bd
                switch_bar = max(cur_bar, running_bar_idx - (pending_run - 1))
                meter_events.append((switch_bar, cur_num, cur_denom))
                pending_m = None
                pending_run = 0
        else:
            pending_m = None
            pending_run = 0

        b_unit_ticks = (int(resolution) * 4) // int(cur_denom)
        b_len_ticks = int(cur_num) * b_unit_ticks
        exp_bar_dt = (b_len_ticks / float(resolution)) * (60.0 / first_bpm)
        seg_dt = float(bt1) - anchor_times[-1]
        if seg_dt <= 0.15:
            continue

        # Handle missed downbeat(s) cleanly by advancing integer bar count instead of half BPM
        if seg_dt > 1.55 * exp_bar_dt:
            n_bars_est = max(1, int(round(seg_dt / max(exp_bar_dt, 0.2))))
        else:
            n_bars_est = 1
        step_ticks = n_bars_est * b_len_ticks
        implied_bpm = (step_ticks / float(resolution)) * (60.0 / seg_dt)

        # Skip/absorb glitch intervals whose implied BPM violates [0.75, 1.35] * first_bpm
        # (unless it's the final bar so timeline endpoint stays anchored).
        if not (0.75 * first_bpm <= implied_bpm <= 1.35 * first_bpm) and (bi + 1 < len(sub_bars)):
            continue
        anchor_ticks.append(anchor_ticks[-1] + step_ticks)
        anchor_times.append(float(bt1))
        running_bar_idx += n_bars_est

    # Emit confirmed meter events cleanly
    active_m = (meters[-1].numerator, meters[-1].denominator)
    for b_idx, bn, bd in meter_events:
        if (bn, bd) != active_m:
            if meters and meters[-1].bar_index == b_idx:
                meters[-1] = MeterPoint(bar_index=b_idx, numerator=bn, denominator=bd)
            else:
                meters.append(MeterPoint(bar_index=b_idx, numerator=bn, denominator=bd))
            active_m = (bn, bd)

    # Greedy drift-bounded bar merging: every emitted knot re-anchors exact audio seconds
    n_seg = len(anchor_times) - 1
    i = 0
    while i < n_seg:
        j = i + 1
        best_j = j
        while j <= n_seg:
            dt_seg = anchor_times[j] - anchor_times[i]
            dtick_seg = anchor_ticks[j] - anchor_ticks[i]
            if dt_seg <= 0.05 or dtick_seg <= 0:
                break
            seg_bpm = (dtick_seg / float(resolution)) * (60.0 / dt_seg)
            if not (bpm_lo <= seg_bpm <= bpm_hi):
                if j == i + 1:
                    best_j = j
                break
            ok = True
            for k in range(i + 1, j):
                pred_t = anchor_times[i] + ((anchor_ticks[k] - anchor_ticks[i]) / float(resolution)) * (60.0 / seg_bpm)
                if abs(pred_t - anchor_times[k]) > max_bar_drift_sec:
                    ok = False
                    break
            if ok:
                best_j = j
                j += 1
            else:
                break
        dt_final = anchor_times[best_j] - anchor_times[i]
        dtick_final = anchor_ticks[best_j] - anchor_ticks[i]
        if dt_final > 0.05 and dtick_final > 0:
            seg_bpm_final = float(np.clip((dtick_final / float(resolution)) * (60.0 / dt_final), bpm_lo, bpm_hi))
            pos_tk = anchor_ticks[i]
            rounded_bpm = round(seg_bpm_final, 4)
            if pos_tk > tempos[-1].position_tick:
                if abs(rounded_bpm - tempos[-1].bpm) >= 0.15:
                    tempos.append(TempoPoint(position_tick=pos_tk, bpm=rounded_bpm))
            elif pos_tk == tempos[-1].position_tick:
                tempos[-1] = TempoPoint(position_tick=pos_tk, bpm=rounded_bpm)
        i = best_j

    eff_regime = "piecewise" if len(tempos) <= 12 else "elastic"
    return TimeAxis(
        tempos,
        resolution=resolution,
        meters=meters,
        backend=backend_label,
        regime=eff_regime,
        coherence=round(float(full_coh), 4),
        dominant_meter=f"{num}/{denom}",
        primary_bpm=round(bpm0, 2),
    )


def bd_check(m: int) -> bool:
    return int(m) not in (6, 7)


# --- Model Download, ORT Session & Public Entrypoint ---

def ensure_phaseit_onnx(model_cache_dir: Path) -> Path:
    """Ensure `phaseit.onnx` & `config.json` are cached under `<model_cache_dir>/phaseit/`."""
    phaseit_dir = Path(model_cache_dir) / "phaseit"
    onnx_path = phaseit_dir / PHASEIT_ONNX_FILE
    cfg_path = phaseit_dir / PHASEIT_CONFIG_FILE
    if onnx_path.exists() and onnx_path.stat().st_size > 10_000_000 and cfg_path.exists():
        return onnx_path
    phaseit_dir.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import hf_hub_download

    print("[Stage 2A] Downloading Alluja PhaseIt v1.0 ONNX weights (Apache 2.0, ~82 MB, one-time cache)...")
    hf_hub_download(repo_id=PHASEIT_REPO_ID, filename=PHASEIT_CONFIG_FILE, local_dir=str(phaseit_dir))
    hf_hub_download(repo_id=PHASEIT_REPO_ID, filename=PHASEIT_ONNX_FILE, local_dir=str(phaseit_dir))
    return onnx_path


def _load_phaseit_session(model_cache_dir: Path, prefer_cuda: bool = True) -> Tuple[object, List[str], str]:
    cache_key = f"{Path(model_cache_dir).resolve()}::cuda={prefer_cuda}"
    if cache_key in _PHASEIT_SESSION_CACHE:
        return _PHASEIT_SESSION_CACHE[cache_key]

    if prefer_cuda:
        try:
            from .stage2_game import _preload_cuda_dlls_for_ort
            _preload_cuda_dlls_for_ort()
        except Exception:
            pass

    import onnxruntime as ort

    onnx_path = ensure_phaseit_onnx(model_cache_dir)
    avail = ort.get_available_providers()
    providers: List[str] = []
    if prefer_cuda and "CUDAExecutionProvider" in avail:
        providers.append("CUDAExecutionProvider")
    if "DmlExecutionProvider" in avail and not providers:
        providers.append("DmlExecutionProvider")
    providers.append("CPUExecutionProvider")

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    try:
        sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)
    except Exception:
        sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

    out_names = [o.name for o in sess.get_outputs()]
    active_ep = sess.get_providers()[0] if sess.get_providers() else "CPUExecutionProvider"
    _PHASEIT_SESSION_CACHE[cache_key] = (sess, out_names, active_ep)
    return sess, out_names, active_ep


def extract_phaseit_tempo_map(
    audio_path: Path,
    cfg: PipelineConfig,
    fallback_wav: Optional[Path] = None,
    auto_mode: bool = False,
) -> Tuple[Optional[TimeAxis], Optional[str]]:
    """Run Alluja PhaseIt v1.0 ONNX and return `(TimeAxis, None)` or `(None, fallback_reason)`.

    Prefers Stage 1 `off_vocal.wav` (`fallback_wav`) when available so rubato vocal phrasing
    does not disturb instrumental beat tracking, falling back to `audio_path` if decoding fails.
    """
    primary_mix = Path(audio_path)
    stem_off = Path(fallback_wav) if fallback_wav is not None else None
    prefer_off = (
        not getattr(cfg, "vocal_only", False)
        and stem_off is not None
        and stem_off.exists()
        and stem_off.stat().st_size > 1024
    )
    if prefer_off:
        target_path = stem_off
        alt_path: Optional[Path] = primary_mix if primary_mix.exists() else None
    elif primary_mix.exists():
        target_path = primary_mix
        alt_path = stem_off if (stem_off is not None and stem_off.exists()) else None
    elif stem_off is not None and stem_off.exists():
        target_path = stem_off
        alt_path = None
    else:
        return None, "audio_missing"

    try:
        prefer_cuda = (str(cfg.device).lower() == "cuda")
        sess, out_names, active_ep = _load_phaseit_session(cfg.model_cache_dir, prefer_cuda=prefer_cuda)
        try:
            wav = _decode_audio_mono_22k(target_path)
        except Exception:
            if alt_path is not None and alt_path != target_path and alt_path.exists():
                target_path = alt_path
                wav = _decode_audio_mono_22k(target_path)
            else:
                raise
        mel = _extract_multires_mel(wav)
        in_name = sess.get_inputs()[0].name
        raw_outs = sess.run(None, {in_name: mel[None, ...].astype(np.float32)})
        preds = dict(zip(out_names, raw_outs))

        phase_beat = preds["phase_beat"][0]
        phase_bar = preds["phase_bar"][0]
        phase_phrase = preds["phase_phrase"][0]
        log_tempo = preds["log_tempo"][0]
        anc_prob = _sigmoid(preds["anchor_logit"][0])
        el_prob = _sigmoid(preds["elasticity_logit"][0])
        beat_prob = _sigmoid(preds["beat_logit"][0])
        db_prob = _sigmoid(preds["downbeat_logit"][0])
        meter_prob = _softmax_c0(preds["meter_logit"][0])

        full_coh, rms_err_ms, const_bpm_raw = _compute_whole_song_coherence(
            phase_beat=phase_beat, beat_prob=beat_prob, log_tempo=log_tempo, fps=FPS
        )
        mean_mp = np.mean(meter_prob[: len(METER_CLASSES)], axis=1)
        dom_m_raw = METER_CLASSES[int(np.argmax(mean_mp))]
        top_m_prob = float(np.max(mean_mp))
        backend_lbl = f"phaseit ({active_ep})"

        def _log_ta(ta_obj: TimeAxis, extra: str = "") -> None:
            pre_info = (
                f" (preroll={ta_obj.tempos[0].bpm:.2f})"
                if len(ta_obj.tempos) > 1 and abs(ta_obj.tempos[0].bpm - ta_obj.primary_bpm) >= 0.01
                else ""
            )
            print(
                f"          [PhaseIt {active_ep}] BPM={ta_obj.primary_bpm:.2f}{pre_info} | meter={ta_obj.dominant_meter} | "
                f"regime={ta_obj.regime} | coh={full_coh:.3f} (rms={rms_err_ms:.1f}ms){extra} | "
                f"{len(ta_obj.tempos)} tempo pt(s), {len(ta_obj.meters)} meter pt(s)"
            )

        # Unified 3-regime auto policy (bypass plateau search only when user locks constant BPM)
        plateaus: List[Tuple[int, int, float, float, float, float]] = []
        tempo_spread = 0.0
        if not cfg.constant_bpm:
            plateaus, tempo_spread = _compute_tempo_spread_and_plateaus(
                phase_beat=phase_beat, log_tempo=log_tempo, beat_prob=beat_prob, fps=FPS
            )
            # 1. Verified multi-BPM piecewise plateaus (even when whole-song full_coh collapses)
            if len(plateaus) >= 2:
                ta = _build_piecewise_plateau_time_axis(
                    plateaus=plateaus,
                    phase_beat=phase_beat,
                    phase_bar=phase_bar,
                    phase_phrase=phase_phrase,
                    beat_prob=beat_prob,
                    downbeat_prob=db_prob,
                    meter_prob=meter_prob,
                    cfg=cfg,
                    backend_label=backend_lbl,
                )
                _log_ta(ta, extra=f" spr={tempo_spread * 100:.1f}% plateaus={len(plateaus)}")
                return ta, None
        else:
            # Compute tempo_spread cheaply so auto_mode rubato guard remains consistent when locked.
            _, tempo_spread = _compute_tempo_spread_and_plateaus(
                phase_beat=phase_beat, log_tempo=log_tempo, beat_prob=beat_prob, fps=FPS, max_k=1
            )

        # 2. Steady single-tempo studio / live-drummer check (calibrated for both off_vocal and mix)
        steady_single = (
            (full_coh >= 0.45 and rms_err_ms <= 72.0 and tempo_spread <= 0.045)
            or (full_coh >= 0.40 and rms_err_ms <= 98.0 and tempo_spread <= 0.042)
            or (dom_m_raw != 4 and top_m_prob >= 0.70 and full_coh >= 0.45 and tempo_spread <= 0.055)
        )
        if cfg.constant_bpm or steady_single:
            if auto_mode and not steady_single:
                return None, (
                    f"rubato_or_low_coherence(coh={full_coh:.3f},rms={rms_err_ms:.1f}ms,"
                    f"spr={tempo_spread * 100:.1f}%)"
                )
            grid = decode_phaseit_grid(
                phase_beat=phase_beat,
                phase_bar=phase_bar,
                phase_phrase=phase_phrase,
                log_tempo=log_tempo,
                anchor_prob=anc_prob,
                elasticity=el_prob,
                beat_prob=beat_prob,
                downbeat_prob=db_prob,
                meter_prob=meter_prob,
                fps=FPS,
                mode="constant",
                anchor_thresh=0.85,
            )
            ta = build_tempo_map_from_phaseit_grid(
                grid=grid,
                full_coh=full_coh,
                rms_err_ms=rms_err_ms,
                const_bpm_raw=const_bpm_raw,
                constant_bpm=cfg.constant_bpm,
                resolution=cfg.resolution,
                bpm_multiplier=cfg.bpm_multiplier,
                auto_normalize=cfg.auto_normalize_bpm,
                bpm_norm_min=cfg.bpm_norm_min,
                bpm_norm_max=cfg.bpm_norm_max,
                backend_label=backend_lbl,
                is_clean_constant=True,
                mean_meter_probs=mean_mp,
            )
            _log_ta(ta, extra=f" spr={tempo_spread * 100:.1f}%")
            return ta, None

        # 3. Rubato / low-coherence ballad fallback in auto mode
        if auto_mode:
            return None, (
                f"rubato_or_low_coherence(coh={full_coh:.3f},rms={rms_err_ms:.1f}ms,"
                f"spr={tempo_spread * 100:.1f}%)"
            )

        # Explicit beat_backend="phaseit" non-constant elastic fallback
        grid = decode_phaseit_grid(
            phase_beat=phase_beat,
            phase_bar=phase_bar,
            phase_phrase=phase_phrase,
            log_tempo=log_tempo,
            anchor_prob=anc_prob,
            elasticity=el_prob,
            beat_prob=beat_prob,
            downbeat_prob=db_prob,
            meter_prob=meter_prob,
            fps=FPS,
            mode="elastic",
            anchor_thresh=0.85,
        )
        ta = build_tempo_map_from_phaseit_grid(
            grid=grid,
            full_coh=full_coh,
            rms_err_ms=rms_err_ms,
            const_bpm_raw=const_bpm_raw,
            constant_bpm=False,
            resolution=cfg.resolution,
            bpm_multiplier=cfg.bpm_multiplier,
            auto_normalize=cfg.auto_normalize_bpm,
            bpm_norm_min=cfg.bpm_norm_min,
            bpm_norm_max=cfg.bpm_norm_max,
            backend_label=backend_lbl,
            is_clean_constant=False,
            mean_meter_probs=mean_mp,
        )
        _log_ta(ta, extra=f" spr={tempo_spread * 100:.1f}%")
        return ta, None
    except Exception as exc:
        return None, f"phaseit_error: {type(exc).__name__}: {exc}"
