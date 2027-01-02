"""Stage 2: Beat/Tempo Tracking (beat_this) + Neural F0 (FCPE CUDA / SwiftF0) & Vibrato-Safe Note Segmentation."""
from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple
import subprocess
import tempfile

import numpy as np

from .config import PipelineConfig


BLICKS_PER_QUARTER = 705_600_000


@dataclass(frozen=True)
class TempoPoint:
    """OpenUTAU tempo event at an exact tick position."""

    position_tick: int
    bpm: float


@dataclass(frozen=True)
class MeterPoint:
    """Time signature event anchored at a 0-based bar index."""

    bar_index: int
    numerator: int = 4
    denominator: int = 4


@dataclass(frozen=True)
class RawNote:
    """Monophonic note segmented from the dry vocal pitch contour."""

    start_sec: float
    end_sec: float
    midi_note: int
    pitch_hz: float


@dataclass
class PitchTrack:
    timestamps: np.ndarray  # seconds
    pitch_hz: np.ndarray    # Hz
    confidence: np.ndarray  # 0..1
    loudness_db: np.ndarray # dBFS
    backend: str = "swiftf0"


class TimeAxis:
    """Piecewise-linear seconds <-> OpenUTAU ticks (480 PPQ) & SynthV blicks (705.6M PPQ) converter."""

    def __init__(
        self,
        tempos: List[TempoPoint],
        resolution: int = 480,
        meters: Optional[List[MeterPoint]] = None,
        backend: str = "beat_this",
        regime: str = "constant",
        coherence: Optional[float] = None,
        dominant_meter: Optional[str] = None,
        primary_bpm: Optional[float] = None,
    ) -> None:
        if not tempos:
            tempos = [TempoPoint(position_tick=0, bpm=120.0)]
        sorted_t = sorted(tempos, key=lambda t: t.position_tick)
        if sorted_t[0].position_tick != 0:
            sorted_t.insert(0, TempoPoint(position_tick=0, bpm=sorted_t[0].bpm))
        self.tempos = sorted_t
        self.resolution = resolution

        if not meters:
            norm_m = [MeterPoint(bar_index=0, numerator=4, denominator=4)]
        else:
            by_bar: dict[int, MeterPoint] = {}
            for m in sorted(meters, key=lambda x: x.bar_index):
                b_idx = max(0, int(m.bar_index))
                num = max(1, int(m.numerator))
                den = int(m.denominator) if int(m.denominator) in (2, 4, 8, 16) else 4
                by_bar[b_idx] = MeterPoint(bar_index=b_idx, numerator=num, denominator=den)
            norm_m = [by_bar[k] for k in sorted(by_bar.keys())]
            if norm_m[0].bar_index != 0:
                norm_m.insert(0, MeterPoint(bar_index=0, numerator=norm_m[0].numerator, denominator=norm_m[0].denominator))
        self.meters: List[MeterPoint] = norm_m
        self.backend: str = backend
        self.regime: str = regime
        self.coherence: Optional[float] = coherence
        self.dominant_meter: str = dominant_meter or f"{self.meters[0].numerator}/{self.meters[0].denominator}"
        self.primary_bpm: float = float(primary_bpm) if primary_bpm is not None else float(self.tempos[0].bpm)

        self.segment_start_sec: List[float] = [0.0]
        self.segment_start_blick: List[float] = [0.0]
        blicks_per_tick = float(BLICKS_PER_QUARTER) / float(self.resolution)
        for i in range(1, len(self.tempos)):
            prev = self.tempos[i - 1]
            cur = self.tempos[i]
            dticks = cur.position_tick - prev.position_tick
            dsec = (dticks / self.resolution) * (60.0 / prev.bpm)
            self.segment_start_sec.append(self.segment_start_sec[-1] + dsec)
            self.segment_start_blick.append(float(cur.position_tick) * blicks_per_tick)

    def sec_to_tick(self, sec: float) -> int:
        if sec <= 0.0:
            return 0
        idx = 0
        for i in range(len(self.segment_start_sec)):
            if self.segment_start_sec[i] <= sec:
                idx = i
            else:
                break
        seg_sec = self.segment_start_sec[idx]
        seg_tempo = self.tempos[idx]
        ticks_per_sec = (seg_tempo.bpm / 60.0) * self.resolution
        return int(round(seg_tempo.position_tick + (sec - seg_sec) * ticks_per_sec))

    def tick_to_sec(self, tick: int) -> float:
        if tick <= 0:
            return 0.0
        idx = 0
        for i in range(len(self.tempos)):
            if self.tempos[i].position_tick <= tick:
                idx = i
            else:
                break
        seg_tempo = self.tempos[idx]
        seg_sec = self.segment_start_sec[idx]
        sec_per_tick = (60.0 / seg_tempo.bpm) / self.resolution
        return seg_sec + (tick - seg_tempo.position_tick) * sec_per_tick

    def sec_to_blick(self, sec: float) -> int:
        """Exact piecewise conversion from audio seconds to SynthV blicks (705.6M/quarter)."""
        if sec <= 0.0:
            return 0
        idx = 0
        for i in range(len(self.segment_start_sec)):
            if self.segment_start_sec[i] <= sec:
                idx = i
            else:
                break
        seg_sec = self.segment_start_sec[idx]
        seg_blick = self.segment_start_blick[idx]
        blicks_per_sec = (self.tempos[idx].bpm / 60.0) * float(BLICKS_PER_QUARTER)
        return int(round(seg_blick + (sec - seg_sec) * blicks_per_sec))

    def blick_to_sec(self, blick: int) -> float:
        """Exact piecewise conversion from SynthV blicks (705.6M/quarter) to audio seconds."""
        if blick <= 0:
            return 0.0
        bf = float(blick)
        idx = 0
        for i in range(len(self.segment_start_blick)):
            if self.segment_start_blick[i] <= bf:
                idx = i
            else:
                break
        seg_blick = self.segment_start_blick[idx]
        seg_sec = self.segment_start_sec[idx]
        sec_per_blick = (60.0 / self.tempos[idx].bpm) / float(BLICKS_PER_QUARTER)
        return seg_sec + (bf - seg_blick) * sec_per_blick

    def bpm_at_tick(self, tick: int) -> float:
        if tick <= 0:
            return float(self.tempos[0].bpm)
        idx = 0
        for i in range(len(self.tempos)):
            if self.tempos[i].position_tick <= tick:
                idx = i
            else:
                break
        return float(self.tempos[idx].bpm)

    def ms_to_ticks(self, ms: float, at_tick: int = 0) -> int:
        if ms <= 0.0:
            return 0
        bpm = self.bpm_at_tick(at_tick)
        return int(round((ms / 1000.0) * (bpm / 60.0) * self.resolution))

    def tick_to_bar_beat(self, tick: int, beats_per_bar: Optional[int] = None) -> Tuple[int, float]:
        t = max(0, int(tick))
        if beats_per_bar is not None:
            total_beats = t / self.resolution
            bar = int(total_beats // beats_per_bar) + 1
            beat = (total_beats % beats_per_bar) + 1.0
            return bar, round(beat, 2)
        cur_tick = 0
        cur_bar = 0
        meters = self.meters
        for i, m in enumerate(meters):
            unit_ticks = (self.resolution * 4) // m.denominator
            bar_ticks = m.numerator * unit_ticks
            if i + 1 < len(meters):
                bars_in_seg = max(0, meters[i + 1].bar_index - m.bar_index)
                seg_ticks = bars_in_seg * bar_ticks
                if t < cur_tick + seg_ticks:
                    rem = t - cur_tick
                    b_off = rem // bar_ticks
                    beat_f = ((rem % bar_ticks) / float(unit_ticks)) + 1.0
                    return cur_bar + int(b_off) + 1, round(beat_f, 2)
                cur_tick += seg_ticks
                cur_bar += bars_in_seg
            else:
                rem = t - cur_tick
                b_off = rem // bar_ticks
                beat_f = ((rem % bar_ticks) / float(unit_ticks)) + 1.0
                return cur_bar + int(b_off) + 1, round(beat_f, 2)
        return 1, 1.0


def hz_to_midi_float(hz: float) -> float:
    if hz <= 0.0:
        return 0.0
    return 69.0 + 12.0 * float(np.log2(hz / 440.0))


def midi_to_hz(midi_num: float) -> float:
    return float(440.0 * (2.0 ** ((midi_num - 69.0) / 12.0)))


def normalize_bpm_value(
    bpm: float,
    multiplier: float = 1.0,
    auto_normalize: bool = True,
    min_bpm: float = 85.0,
    max_bpm: float = 170.0,
) -> float:
    val = float(bpm)
    if val <= 0.0:
        return 120.0
    if auto_normalize and abs(multiplier - 1.0) < 1e-6:
        while val > max_bpm and (val * 0.5) >= (min_bpm * 0.85):
            val *= 0.5
        while val < min_bpm and (val * 2.0) <= (max_bpm * 1.15):
            val *= 2.0
    else:
        val *= float(multiplier)
    return float(np.clip(val, 40.0, 300.0))


def build_tempo_map_from_beats(
    beats: np.ndarray,
    constant_bpm: bool = False,
    default_bpm: float = 120.0,
    resolution: int = 480,
    bpm_multiplier: float = 1.0,
    auto_normalize: bool = True,
    bpm_norm_min: float = 85.0,
    bpm_norm_max: float = 170.0,
) -> List[TempoPoint]:
    beats = np.asarray(beats, dtype=np.float64)
    if beats.size < 3:
        norm_def = normalize_bpm_value(
            default_bpm,
            multiplier=bpm_multiplier,
            auto_normalize=auto_normalize,
            min_bpm=bpm_norm_min,
            max_bpm=bpm_norm_max,
        )
        return [TempoPoint(position_tick=0, bpm=round(norm_def, 2))]

    diffs = np.diff(beats)
    valid = diffs[(diffs > 0.20) & (diffs < 1.50)]
    if valid.size == 0:
        norm_def = normalize_bpm_value(
            default_bpm,
            multiplier=bpm_multiplier,
            auto_normalize=auto_normalize,
            min_bpm=bpm_norm_min,
            max_bpm=bpm_norm_max,
        )
        return [TempoPoint(position_tick=0, bpm=round(norm_def, 2))]

    raw_median_bpm = float(60.0 / np.median(valid))
    median_bpm = normalize_bpm_value(
        raw_median_bpm,
        multiplier=bpm_multiplier,
        auto_normalize=auto_normalize,
        min_bpm=bpm_norm_min,
        max_bpm=bpm_norm_max,
    )
    bpm_scale = median_bpm / raw_median_bpm

    if constant_bpm:
        return [TempoPoint(position_tick=0, bpm=round(median_bpm, 2))]

    tempos: List[TempoPoint] = [TempoPoint(position_tick=0, bpm=round(median_bpm, 2))]
    step = 4
    intro_ticks = int(round(max(0.0, float(beats[0])) * (median_bpm / 60.0) * resolution))
    current_tick = intro_ticks
    step_ticks = int(round(step * bpm_scale * resolution))

    for i in range(0, len(beats) - step, step):
        dt = float(beats[i + step] - beats[i])
        if dt <= 0.0:
            continue
        local_bpm = ((60.0 * step) / dt) * bpm_scale
        if 0.80 * median_bpm <= local_bpm <= 1.20 * median_bpm:
            rounded = round(local_bpm, 2)
            if current_tick > tempos[-1].position_tick and abs(rounded - tempos[-1].bpm) >= 0.75:
                tempos.append(TempoPoint(position_tick=current_tick, bpm=rounded))
        current_tick += max(resolution, step_ticks)

    return tempos


_BEAT_THIS_CACHE: dict = {}


_BEAT_THIS_NATIVE_EXTS = {".wav", ".flac", ".ogg", ".mp3"}


def _decode_to_temp_wav(audio_path: Path) -> Optional[Path]:
    """Decode any FFmpeg-supported container (e.g. .m4a, .opus, .webm, .mp4) to a temp mono WAV."""
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", prefix="utascribe_beat_", delete=False)
    tmp_path = Path(tmp.name)
    tmp.close()
    try:
        proc = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(audio_path),
                "-ac",
                "1",
                "-ar",
                "22050",
                "-c:a",
                "pcm_s16le",
                str(tmp_path),
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if proc.returncode == 0 and tmp_path.exists() and tmp_path.stat().st_size > 1024:
            return tmp_path
    except Exception:
        pass
    try:
        tmp_path.unlink(missing_ok=True)
    except Exception:
        pass
    return None


def extract_tempo_map(
    audio_path: Path,
    cfg: PipelineConfig,
    fallback_wav: Optional[Path] = None,
) -> TimeAxis:
    """Run CPJKU/beat_this on CUDA (or CPU fallback) to build TimeAxis (cached across runs).

    Automatically falls back to ``fallback_wav`` (e.g. Stage 1 ``off_vocal.wav``) or an
    FFmpeg-decoded temporary WAV when ``audio_path`` uses a container such as ``.m4a``
    that ``beat_this`` / ``soundfile`` cannot open directly on Windows.
    """
    backend = str(getattr(cfg, "beat_backend", "beat_this") or "beat_this").strip().lower()
    fallback_note = ""
    if backend in ("phaseit", "auto"):
        from .stage2_phaseit import extract_phaseit_tempo_map

        print(f"[Stage 2A] Tracking beats, tempo & meter (PhaseIt, mode={backend})...")
        ta_pi, pi_reason = extract_phaseit_tempo_map(
            audio_path, cfg, fallback_wav=fallback_wav, auto_mode=(backend == "auto")
        )
        if ta_pi is not None:
            return ta_pi
        fallback_note = f"auto_fallback: {pi_reason}" if backend == "auto" else f"phaseit_fallback: {pi_reason}"
        print(f"[Stage 2A] Falling back to beat_this ({pi_reason}).")

    print("[Stage 2A] Tracking beats & tempo map (beat_this)...")
    tmp_wav: Optional[Path] = None
    try:
        import torch
        from beat_this.inference import File2Beats

        dev = cfg.device if (cfg.device == "cuda" and torch.cuda.is_available()) else "cpu"
        tracker = _BEAT_THIS_CACHE.get(dev)
        if tracker is None:
            tracker = File2Beats(checkpoint_path="final0", device=dev, dbn=False)
            _BEAT_THIS_CACHE[dev] = tracker

        target_path = audio_path
        ext = audio_path.suffix.lower()
        if ext not in _BEAT_THIS_NATIVE_EXTS:
            if fallback_wav is not None and fallback_wav.exists():
                target_path = fallback_wav
                print(f"          Using decoded WAV stem ({fallback_wav.name}) for {ext or 'non-WAV'} beat tracking.")
            else:
                tmp_wav = _decode_to_temp_wav(audio_path)
                if tmp_wav is not None:
                    target_path = tmp_wav
                    print(f"          Decoded {ext or 'input'} via FFmpeg for beat tracking.")

        try:
            beats, _downbeats = tracker(str(target_path))
        except Exception:
            # Retry once on fallback_wav or FFmpeg-decoded WAV if direct open failed
            retry_path: Optional[Path] = None
            if target_path == audio_path and fallback_wav is not None and fallback_wav.exists():
                retry_path = fallback_wav
                print(f"          Retrying beat_this on decoded WAV stem ({fallback_wav.name})...")
            elif tmp_wav is None:
                tmp_wav = _decode_to_temp_wav(audio_path)
                if tmp_wav is not None:
                    retry_path = tmp_wav
                    print("          Retrying beat_this via FFmpeg-decoded WAV...")
            if retry_path is None:
                raise
            beats, _downbeats = tracker(str(retry_path))

        tempos = build_tempo_map_from_beats(
            np.asarray(beats),
            constant_bpm=cfg.constant_bpm,
            default_bpm=cfg.default_bpm,
            resolution=cfg.resolution,
            bpm_multiplier=cfg.bpm_multiplier,
            auto_normalize=cfg.auto_normalize_bpm,
            bpm_norm_min=cfg.bpm_norm_min,
            bpm_norm_max=cfg.bpm_norm_max,
        )
        print(f"          Detected primary BPM: {tempos[0].bpm} ({len(tempos)} tempo point(s))")
        bt_label = f"beat_this ({fallback_note})" if fallback_note else "beat_this"
        return TimeAxis(
            tempos,
            resolution=cfg.resolution,
            backend=bt_label,
            regime="constant" if len(tempos) == 1 else "dynamic",
        )
    except Exception as exc:
        print(f"[Stage 2A] Warning: beat_this failed ({exc}); falling back to {cfg.default_bpm} BPM.")
        return TimeAxis([TempoPoint(0, cfg.default_bpm)], resolution=cfg.resolution, backend="fallback", regime="constant")
    finally:
        if tmp_wav is not None:
            try:
                tmp_wav.unlink(missing_ok=True)
            except Exception:
                pass


def compute_vibrato_median_frames(timestamps: np.ndarray, window_ms: float) -> int:
    """Convert a smoothing window in milliseconds into an odd median-filter kernel size."""
    if window_ms <= 0.0 or timestamps.size < 2:
        return 1
    diffs = np.diff(timestamps)
    pos = diffs[diffs > 0.0]
    if pos.size == 0:
        return 1
    hop_ms = float(np.median(pos)) * 1000.0
    if hop_ms <= 0.0:
        return 1
    frames = int(round(window_ms / hop_ms))
    frames = max(3, min(41, frames))
    if frames % 2 == 0:
        frames += 1
    return frames


def _compute_frame_loudness_db(mono: np.ndarray, sr: int, timestamps: np.ndarray) -> np.ndarray:
    """Compute 25 ms RMS dBFS aligned to arbitrary F0 timestamps."""
    win = max(64, int(round(0.025 * sr)))
    half = win // 2
    padded = np.pad(mono, (half, half), mode="constant")
    out = np.full(timestamps.size, -90.0, dtype=np.float64)
    for i, t in enumerate(timestamps):
        c = int(round(float(t) * sr)) + half
        if 0 <= c - half and c + half <= padded.size:
            seg = padded[c - half : c + half]
            rms = float(np.sqrt(np.mean(seg ** 2)))
            out[i] = 20.0 * np.log10(max(rms, 1e-6))
    return out


_FCPE_MODEL_CACHE: dict = {}


def _extract_raw_f0_fcpe(
    mono: np.ndarray,
    sr: int,
    cfg: PipelineConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run Fast Context-based Pitch Estimator (torchfcpe) on GPU/CUDA (cached)."""
    import torch
    from torchfcpe import spawn_bundled_infer_model

    dev = cfg.device if (cfg.device == "cuda" and torch.cuda.is_available()) else "cpu"
    model = _FCPE_MODEL_CACHE.get(dev)
    if model is None:
        model = spawn_bundled_infer_model(device=dev)
        _FCPE_MODEL_CACHE[dev] = model
    audio_t = torch.from_numpy(mono.astype(np.float32)).unsqueeze(0).unsqueeze(-1).to(dev)
    with torch.inference_mode():
        f0_t = model.infer(
            audio_t,
            sr=sr,
            decoder_mode="local_argmax",
            threshold=0.006,
            f0_min=float(cfg.fmin_hz),
            f0_max=float(cfg.fmax_hz),
            interp_uv=False,
        )
    f0_np = f0_t.squeeze().detach().cpu().numpy().astype(np.float64)
    hop_sec = 0.010  # torchfcpe default hop = 160 samples @ 16 kHz = 10 ms
    timestamps = np.arange(f0_np.size, dtype=np.float64) * hop_sec
    loudness_db = _compute_frame_loudness_db(mono, sr, timestamps)
    confidence = np.where((f0_np >= cfg.fmin_hz) & (f0_np <= cfg.fmax_hz), 0.92, 0.0)
    return timestamps, f0_np, confidence, loudness_db


def _extract_raw_f0_swiftf0(
    mono: np.ndarray,
    sr: int,
    cfg: PipelineConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run lightweight SwiftF0 fallback (note: internally clamps at 46.875-2093.75 Hz)."""
    from swift_f0 import SwiftF0

    detector = SwiftF0()
    res = detector.detect(mono, sr, fmin=cfg.fmin_hz, fmax=cfg.fmax_hz)
    return (
        np.asarray(res.timestamps, dtype=np.float64),
        np.asarray(res.pitch_hz, dtype=np.float64),
        np.asarray(res.confidence, dtype=np.float64),
        np.asarray(res.loudness_db, dtype=np.float64),
    )


def _segment_notes_hysteresis(
    timestamps: np.ndarray,
    seg_hz: np.ndarray,
    confidence: np.ndarray,
    cfg: PipelineConfig,
) -> List[RawNote]:
    """Segment vibrato-smoothed F0 contour into clean monophonic RawNotes with pitch hysteresis.

    Works identically across FCPE, RMVPE, and SwiftF0 backends.
    """
    n_frames = timestamps.size
    if n_frames < 2:
        return []

    diffs = np.diff(timestamps)
    pos_d = diffs[diffs > 0.0]
    hop_sec = float(np.median(pos_d)) if pos_d.size else 0.010
    min_dur_sec = max(0.035, float(cfg.pitch_hold_ms) / 1000.0)
    min_midi = int(round(hz_to_midi_float(cfg.fmin_hz)))
    max_midi = int(round(hz_to_midi_float(cfg.fmax_hz)))

    voiced = (confidence >= cfg.f0_confidence_threshold) & (seg_hz >= cfg.fmin_hz) & (seg_hz <= cfg.fmax_hz)
    midi_arr = np.where(voiced, 69.0 + 12.0 * np.log2(np.maximum(seg_hz, 1.0) / 440.0), 0.0)

    notes: List[RawNote] = []
    in_note = False
    start_idx = 0
    cur_midi = 0
    # Hysteresis: require >= 0.72 semitone shift from active note center to split
    for i in range(n_frames):
        if not voiced[i]:
            if in_note:
                end_t = float(timestamps[i])
                start_t = float(timestamps[start_idx])
                if (end_t - start_t) >= min_dur_sec and min_midi <= cur_midi <= max_midi:
                    med_m = float(np.median(midi_arr[start_idx:i]))
                    m_int = int(round(med_m))
                    if min_midi <= m_int <= max_midi:
                        notes.append(RawNote(start_t, end_t, m_int, midi_to_hz(med_m)))
                in_note = False
            continue

        m_val = float(midi_arr[i])
        if not in_note:
            in_note = True
            start_idx = i
            cur_midi = int(round(m_val))
        else:
            if abs(m_val - float(cur_midi)) >= 0.72:
                # Confirm pitch jump persists for at least 2 frames to avoid single-frame glitches
                if i + 1 < n_frames and voiced[i + 1] and abs(float(midi_arr[i + 1]) - float(cur_midi)) >= 0.65:
                    end_t = float(timestamps[i])
                    start_t = float(timestamps[start_idx])
                    if (end_t - start_t) >= min_dur_sec and min_midi <= cur_midi <= max_midi:
                        med_m = float(np.median(midi_arr[start_idx:i]))
                        m_int = int(round(med_m))
                        if min_midi <= m_int <= max_midi:
                            notes.append(RawNote(start_t, end_t, m_int, midi_to_hz(med_m)))
                    start_idx = i
                    cur_midi = int(round(m_val))

    if in_note:
        end_t = float(timestamps[-1]) + hop_sec
        start_t = float(timestamps[start_idx])
        if (end_t - start_t) >= min_dur_sec and min_midi <= cur_midi <= max_midi:
            med_m = float(np.median(midi_arr[start_idx:]))
            m_int = int(round(med_m))
            if min_midi <= m_int <= max_midi:
                notes.append(RawNote(start_t, end_t, m_int, midi_to_hz(med_m)))

    return notes



def _expand_note_soft_boundaries(
    notes: List[RawNote],
    timestamps: np.ndarray,
    pitch_hz: np.ndarray,
    raw_confidence: np.ndarray,
    loudness_db: np.ndarray,
    cfg: PipelineConfig,
    max_onset_pull_sec: float = 0.085,
    max_offset_hold_sec: float = 0.260,
) -> List[RawNote]:
    """v3.3.2: Studio noise-gate hysteresis on confirmed notes.

    A note must still cross the strict loudness/confidence gate to exist, so quiet bleed
    never creates false notes. Once confirmed, we expand its onset slightly earlier into
    soft phrase attacks (e.g. breathy 'I'm' / 'I was') and its offset later into natural
    vocal fade-out tails while pitch stays within +/-2.0 semitones and voice is present.
    """
    if not notes or timestamps.size < 4:
        return notes

    soft_db = float(cfg.loudness_gate_db) - 7.0
    soft_conf = max(0.28, float(cfg.f0_confidence_threshold) * 0.55)
    n_frames = timestamps.size

    # Precompute MIDI array for fast frame checks
    with np.errstate(divide="ignore", invalid="ignore"):
        midi_frames = np.where(pitch_hz > 0.0, 69.0 + 12.0 * np.log2(np.maximum(pitch_hz, 1e-6) / 440.0), 0.0)

    expanded: List[RawNote] = []
    for idx, note in enumerate(notes):
        prev_end = expanded[-1].end_sec if expanded else 0.0
        next_start = notes[idx + 1].start_sec if (idx + 1) < len(notes) else float(timestamps[-1]) + 0.05

        s_idx = int(np.searchsorted(timestamps, note.start_sec, side="left"))
        e_idx = int(np.searchsorted(timestamps, note.end_sec, side="right")) - 1
        s_idx = max(0, min(n_frames - 1, s_idx))
        e_idx = max(s_idx, min(n_frames - 1, e_idx))

        # Pull onset earlier into soft voiced attack (up to max_onset_pull_sec, never overlapping prev)
        new_start = note.start_sec
        min_start = max(prev_end, note.start_sec - max_onset_pull_sec)
        k = s_idx - 1
        while k >= 0 and float(timestamps[k]) >= min_start:
            if (
                raw_confidence[k] >= soft_conf
                and loudness_db[k] >= soft_db
                and midi_frames[k] > 0.0
                and abs(float(midi_frames[k]) - float(note.midi_note)) <= 2.2
            ):
                new_start = float(timestamps[k])
                k -= 1
            else:
                break

        # Extend offset later into natural vocal sustain/decrescendo (up to max_offset_hold_sec)
        new_end = note.end_sec
        max_end = min(next_start, note.end_sec + max_offset_hold_sec)
        k = e_idx + 1
        while k < n_frames and float(timestamps[k]) <= max_end:
            if (
                raw_confidence[k] >= soft_conf
                and loudness_db[k] >= soft_db
                and midi_frames[k] > 0.0
                and abs(float(midi_frames[k]) - float(note.midi_note)) <= 2.2
            ):
                new_end = float(timestamps[k])
                k += 1
            else:
                break

        expanded.append(RawNote(new_start, new_end, note.midi_note, note.pitch_hz))
    return expanded


_SCALE_MAJOR = (0, 2, 4, 5, 7, 9, 11)
_SCALE_MINOR = (0, 2, 3, 5, 7, 8, 10)
_NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def detect_vocal_key_scale(
    tones_and_durs: List[Tuple[int, float]],
) -> Tuple[str, set, float, np.ndarray]:
    """Detect dominant diatonic key/scale from duration-weighted vocal MIDI notes."""
    pc_hist = np.zeros(12, dtype=np.float64)
    for tone, dur in tones_and_durs:
        if dur > 0.0:
            pc_hist[int(tone) % 12] += float(dur)
    total = float(pc_hist.sum())
    if total <= 0.0:
        return "Unknown", set(range(12)), 0.0, pc_hist
    pc_hist /= total

    best_score, best_name, best_scale = 0.0, "Unknown", set(range(12))
    for root in range(12):
        for label, ivs in (("major", _SCALE_MAJOR), ("minor", _SCALE_MINOR)):
            sc_set = {(root + iv) % 12 for iv in ivs}
            sc = float(sum(pc_hist[p] for p in sc_set))
            if sc > best_score:
                best_score = sc
                best_name = f"{_NOTE_NAMES[root]} {label}"
                best_scale = sc_set
    return best_name, best_scale, best_score, pc_hist


def sanitize_raw_notes_scale_and_spikes(
    notes: List[RawNote],
    min_diatonic_ratio: float = 0.88,
) -> List[RawNote]:
    """Fix isolated F0 harmonic/subharmonic spikes and short out-of-scale passing notes.

    - Pass 1 (key-independent): Repairs short (<= 280 ms) notes inside a phrase (gap <= 150 ms)
      that leap >= 6 semitones away from both neighbors and immediately jump back.
    - Pass 2 (diatonic scale guard): When >= 88% of vocal duration lies in one key, snaps short
      (<= 220 ms) out-of-scale passing/glissando notes to the nearest in-scale neighbor/semitone
      while preserving longer intentional accidentals.
    """
    if len(notes) < 4:
        return notes

    work = [
        {"s": n.start_sec, "e": n.end_sec, "m": int(n.midi_note), "hz": float(n.pitch_hz)}
        for n in notes
    ]
    spike_fixes = 0
    scale_fixes = 0

    # Pass 1: Isolated harmonic / subharmonic spike repair within same phrase
    for i in range(1, len(work) - 1):
        prev_n, cur_n, next_n = work[i - 1], work[i], work[i + 1]
        dur_ms = (cur_n["e"] - cur_n["s"]) * 1000.0
        gap_prev = (cur_n["s"] - prev_n["e"]) * 1000.0
        gap_next = (next_n["s"] - cur_n["e"]) * 1000.0
        if dur_ms > 280.0 or gap_prev > 150.0 or gap_next > 150.0:
            continue
        d_prev = cur_n["m"] - prev_n["m"]
        d_next = cur_n["m"] - next_n["m"]
        same_side = (d_prev > 0 and d_next > 0) or (d_prev < 0 and d_next < 0)
        is_extreme_spike = (min(abs(d_prev), abs(d_next)) >= 6 and abs(prev_n["m"] - next_n["m"]) <= 5)
        is_asymmetric_dip = (dur_ms <= 200.0 and min(abs(d_prev), abs(d_next)) >= 5 and max(abs(d_prev), abs(d_next)) >= 7)
        if same_side and (is_extreme_spike or is_asymmetric_dip):
            prev_dur = prev_n["e"] - prev_n["s"]
            next_dur = next_n["e"] - next_n["s"]
            new_m = prev_n["m"] if prev_dur >= next_dur else next_n["m"]
            cur_n["m"] = new_m
            cur_n["hz"] = midi_to_hz(new_m)
            spike_fixes += 1

    # Pass 2: Diatonic scale guard on short out-of-scale glissando/passing glitches
    key_name, scale_pcs, ratio, pc_hist = detect_vocal_key_scale(
        [(w["m"], w["e"] - w["s"]) for w in work]
    )
    if ratio >= min_diatonic_ratio:
        for i, cur_n in enumerate(work):
            if (cur_n["m"] % 12) in scale_pcs:
                continue
            dur_ms = (cur_n["e"] - cur_n["s"]) * 1000.0
            if dur_ms > 220.0:
                continue
            old_m = cur_n["m"]
            cands = []
            if i > 0 and (work[i - 1]["m"] % 12) in scale_pcs and abs(work[i - 1]["m"] - old_m) <= 2:
                cands.append((abs(work[i - 1]["m"] - old_m), -(work[i - 1]["e"] - work[i - 1]["s"]), work[i - 1]["m"]))
            if i + 1 < len(work) and (work[i + 1]["m"] % 12) in scale_pcs and abs(work[i + 1]["m"] - old_m) <= 2:
                cands.append((abs(work[i + 1]["m"] - old_m), -(work[i + 1]["e"] - work[i + 1]["s"]), work[i + 1]["m"]))
            if cands:
                cands.sort()
                new_m = cands[0][2]
            else:
                up_ok = ((old_m + 1) % 12) in scale_pcs
                dn_ok = ((old_m - 1) % 12) in scale_pcs
                if up_ok and dn_ok:
                    new_m = (old_m + 1) if pc_hist[(old_m + 1) % 12] >= pc_hist[(old_m - 1) % 12] else (old_m - 1)
                elif up_ok:
                    new_m = old_m + 1
                else:
                    new_m = old_m - 1
            cur_n["m"] = new_m
            cur_n["hz"] = midi_to_hz(new_m)
            scale_fixes += 1

    if spike_fixes or scale_fixes:
        print(
            f"          [Stage 2D] Musical Scale & Spike Guard ({key_name}, {ratio*100:.1f}% in-scale): "
            f"repaired {spike_fixes} harmonic spike(s), {scale_fixes} short out-of-scale glitch(es)."
        )

    return [RawNote(w["s"], w["e"], w["m"], w["hz"]) for w in work]


def extract_pitch_and_notes(lead_dry_wav: Path, cfg: PipelineConfig) -> Tuple[PitchTrack, List[RawNote]]:
    """Run Neural F0 (FCPE CUDA with SwiftF0 fallback) + causal echo gate + full-cycle vibrato segmentation."""
    from scipy.ndimage import median_filter
    import soundfile as sf

    audio_np, sr = sf.read(str(lead_dry_wav), dtype="float32", always_2d=True)
    mono = audio_np.mean(axis=1)
    peak = float(np.max(np.abs(mono))) if mono.size else 0.0
    if peak > 1e-5:
        mono = mono / peak * 0.85

    requested = (cfg.f0_backend or "auto").lower().strip()
    backend_used = "swiftf0"
    timestamps = pitch_hz = confidence = loudness_db = None

    if requested in ("auto", "fcpe"):
        try:
            print(f"[Stage 2B] Extracting neural F0 (FCPE CUDA, {cfg.fmin_hz:.0f}-{cfg.fmax_hz:.0f} Hz)...")
            timestamps, pitch_hz, confidence, loudness_db = _extract_raw_f0_fcpe(mono, sr, cfg)
            backend_used = "fcpe"
        except Exception as exc:
            if requested == "fcpe":
                print(f"[Stage 2B] Warning: torchfcpe unavailable ({exc}); falling back to SwiftF0.")
            else:
                print(f"[Stage 2B] torchfcpe not installed ({exc}); using SwiftF0 fallback.")

    if timestamps is None:
        print(f"[Stage 2B] Extracting vocal F0 (SwiftF0, {cfg.fmin_hz:.0f}-{cfg.fmax_hz:.0f} Hz)...")
        timestamps, pitch_hz, confidence, loudness_db = _extract_raw_f0_swiftf0(mono, sr, cfg)
        backend_used = "swiftf0"

    in_band = (pitch_hz >= cfg.fmin_hz) & (pitch_hz <= cfg.fmax_hz)

    # Causal delay-echo tail suppression (lightweight safety net behind Stage 1C De-Echo)
    is_echo_tail = np.zeros(loudness_db.shape, dtype=bool)
    if cfg.echo_tail_drop_db > 0.0 and cfg.echo_tail_window_sec > 0.0 and loudness_db.size >= 5:
        diffs = np.diff(timestamps)
        pos_d = diffs[diffs > 0.0]
        hop_sec = float(np.median(pos_d)) if pos_d.size else 0.01
        win_frames = max(5, min(loudness_db.size, int(round(cfg.echo_tail_window_sec / max(hop_sec, 1e-4)))))
        padded = np.pad(loudness_db, (win_frames - 1, 0), constant_values=-120.0)
        causal_max = np.lib.stride_tricks.sliding_window_view(padded, win_frames).max(axis=1)
        is_echo_tail = (loudness_db < (causal_max - float(cfg.echo_tail_drop_db))) & (
            loudness_db < float(cfg.echo_tail_ceiling_db)
        )

    raw_confidence = np.where(in_band & (~is_echo_tail), confidence, 0.0)
    confidence = np.where((loudness_db >= cfg.loudness_gate_db) & in_band & (~is_echo_tail), confidence, 0.0)

    # Mild de-spiking (size=5) for PitchTrack / pitd curve (preserves real vibrato!)
    voiced = confidence >= cfg.f0_confidence_threshold
    if np.any(voiced):
        smoothed_hz = pitch_hz.copy()
        smoothed_hz[voiced] = median_filter(pitch_hz[voiced], size=5)
        pitch_hz = smoothed_hz

    # Full-cycle vibrato-safe copy (180 ms default = full 5.5 Hz cycle) for note segmentation ONLY
    vib_kernel = compute_vibrato_median_frames(timestamps, cfg.vibrato_seg_median_ms)
    seg_hz = pitch_hz.copy()
    if np.any(voiced) and vib_kernel > 5:
        seg_hz[voiced] = median_filter(pitch_hz[voiced], size=vib_kernel)

    notes = _segment_notes_hysteresis(timestamps, seg_hz, confidence, cfg)
    notes = _expand_note_soft_boundaries(notes, timestamps, pitch_hz, raw_confidence, loudness_db, cfg)
    notes = sanitize_raw_notes_scale_and_spikes(notes)

    track = PitchTrack(
        timestamps=timestamps,
        pitch_hz=pitch_hz,
        confidence=confidence,
        loudness_db=loudness_db,
        backend=backend_used,
    )
    print(
        f"          Extracted {len(notes)} initial pitch notes from {len(track.timestamps)} F0 frames "
        f"(backend={backend_used}, vib_win={cfg.vibrato_seg_median_ms:.0f} ms)."
    )
    return track, notes
