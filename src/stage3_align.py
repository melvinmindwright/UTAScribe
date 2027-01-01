"""Stage 3: GPU Forced Lyric Alignment (MMS_FA) + Anti-Drift Cross-Referencing."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import re
import numpy as np

from .config import PipelineConfig
from .lyrics import LyricWord
from .stage2_tempo_pitch import RawNote, TimeAxis


@dataclass(frozen=True)
class AlignedWord:
    """Single English word locked to exact acoustic timestamps."""

    word: LyricWord
    start_sec: float
    end_sec: float
    confidence: float
    syllable_spans: Tuple[Tuple[float, float], ...] = ()


@dataclass
class AlignedNote:
    """Final OpenUTAU note ready for .ustx export."""

    position_tick: int
    duration_tick: int
    tone: int
    lyric: str
    start_sec: float
    end_sec: float
    word_index: int
    confidence: float


@dataclass
class AlignmentFlag:
    """Warning entry written to alignment_report.json for quick human audit."""

    bar: int
    beat: float
    time_sec: float
    word: str
    confidence: float
    reason: str


def _apply_gentle_local_agc(
    mono: np.ndarray,
    sr: int,
    target_db: float = -16.0,
    noise_floor_db: float = -52.0,
    max_gain_db: float = 16.0,
    win_sec: float = 1.5,
) -> Tuple[np.ndarray, bool]:
    """v3.8.3: Smooth slow-windowed local RMS leveling for MMS_FA.

    Gently boosts quiet/whispered vocal passages (e.g. a soft or whispered final chorus)
    toward target_db so wav2vec2 hears them clearly alongside loud belted choruses, without
    muting bridges or distorting global waveform variance.
    """
    n_samples = int(mono.size)
    if n_samples < 256:
        return mono, False

    out = mono.astype(np.float32, copy=True)
    hop = max(1, int(round(0.050 * sr)))  # 50 ms frames
    n_frames = max(1, int(np.ceil(n_samples / float(hop))))
    padded_len = n_frames * hop
    sq = np.zeros(padded_len, dtype=np.float64)
    sq[:n_samples] = out.astype(np.float64) ** 2
    frame_ms = sq.reshape(n_frames, hop).mean(axis=1)

    # Sliding window RMS (~1.5s)
    k = max(3, int(round(win_sec / 0.050)))
    kernel = np.ones(k, dtype=np.float64) / float(k)
    smooth_rms = np.sqrt(np.convolve(frame_ms, kernel, mode="same") + 1e-12)
    rms_db = 20.0 * np.log10(smooth_rms + 1e-12)

    # Compute smooth per-frame gain (only boost active passages above noise_floor_db)
    gain_db = np.zeros(n_frames, dtype=np.float64)
    active = rms_db > noise_floor_db
    if not np.any(active):
        return out, False

    needed = np.clip(target_db - rms_db, 0.0, max_gain_db)
    # Soft ramp between noise_floor_db (-52) and -44 dBFS so noise floor is never pumped
    ramp = np.clip((rms_db - noise_floor_db) / 8.0, 0.0, 1.0)
    gain_db = needed * ramp
    # Smooth gain curve (~0.5s) to avoid pumping artifacts
    gk = max(3, int(round(0.50 / 0.050)))
    gain_db = np.convolve(gain_db, np.ones(gk, dtype=np.float64) / float(gk), mode="same")

    max_applied = float(np.max(gain_db))
    if max_applied < 1.5:
        return out, False

    gain_lin = (10.0 ** (gain_db / 20.0)).astype(np.float32)
    sample_idx = np.linspace(0.0, float(n_frames - 1), n_samples, dtype=np.float32)
    sample_gain = np.interp(sample_idx, np.arange(n_frames, dtype=np.float32), gain_lin).astype(np.float32)
    out *= sample_gain
    # Soft peak safety limiter at 0.95
    peak = float(np.max(np.abs(out)))
    if peak > 0.95:
        out *= 0.95 / peak
    return out, True


@dataclass(frozen=True)
class _VocalIsland:
    start_sec: float
    end_sec: float
    voiced_sec: float
    note_count: int


def _cluster_vocal_islands(
    raw_notes: List[RawNote] | None,
    max_gap_sec: float = 2.5,
    min_island_dur: float = 1.5,
    mono: np.ndarray | None = None,
    sr: int = 16000,
) -> List[_VocalIsland]:
    """Group singing notes into contiguous vocal islands separated by instrumental gaps.

    v3.8.3: Also scans the vocal stem's RMS envelope for quiet/whispered vocal islands
    (>= 4.0s above -48 dBFS) that have 0 pitch notes, so whispered choruses/outros are
    still discovered as distinct vocal islands.
    """
    islands: List[_VocalIsland] = []
    if raw_notes:
        sorted_notes = sorted(raw_notes, key=lambda n: n.start_sec)
        groups: List[List[RawNote]] = [[sorted_notes[0]]]
        for note in sorted_notes[1:]:
            if note.start_sec - groups[-1][-1].end_sec <= max_gap_sec:
                groups[-1].append(note)
            else:
                groups.append([note])

        for g in groups:
            s0 = g[0].start_sec
            s1 = max(n.end_sec for n in g)
            voiced = sum(max(0.0, n.end_sec - n.start_sec) for n in g)
            if (s1 - s0) >= min_island_dur or len(g) >= 3:
                islands.append(_VocalIsland(start_sec=s0, end_sec=s1, voiced_sec=voiced, note_count=len(g)))

    # Supplement with whispered/unvoiced vocal islands from waveform energy
    if mono is not None and mono.size >= sr:
        hop = max(1, int(round(0.100 * sr)))  # 100 ms frames
        n_frames = mono.size // hop
        if n_frames > 0:
            frames = mono[: n_frames * hop].reshape(n_frames, hop)
            rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)
            rms_db = 20.0 * np.log10(rms + 1e-12)
            active = rms_db > -48.0
            # Bridge pauses <= max_gap_sec
            max_gap_f = int(round(max_gap_sec / 0.100))
            segs: List[Tuple[int, int]] = []
            i = 0
            while i < n_frames:
                if not active[i]:
                    i += 1
                    continue
                j = i
                while j < n_frames and active[j]:
                    j += 1
                if segs and (i - segs[-1][1]) <= max_gap_f:
                    segs[-1] = (segs[-1][0], j)
                else:
                    segs.append((i, j))
                i = j
            for f0, f1 in segs:
                s0 = f0 * 0.100
                s1 = f1 * 0.100
                active_sec = float(np.sum(active[f0:f1])) * 0.100
                if active_sec < 4.0:
                    continue
                # Only add if this segment doesn't overlap any existing note-based island
                overlaps = any(
                    min(s1, isl.end_sec + 1.0) - max(s0, isl.start_sec - 1.0) > 0.0
                    for isl in islands
                )
                if not overlaps:
                    islands.append(
                        _VocalIsland(
                            start_sec=s0,
                            end_sec=s1,
                            voiced_sec=active_sec,
                            note_count=max(4, int(active_sec * 1.5)),
                        )
                    )
            islands.sort(key=lambda isl: isl.start_sec)

    return islands


def _detect_alignment_collapse(
    aligned_words: List[AlignedWord],
    vocal_islands: List[_VocalIsland],
) -> Tuple[bool, str]:
    """v3.8.2: Detect severe CTC alignment collapses such as:
      1. An orphan major vocal island (>= 4.0s of singing notes) left with 0 aligned words.
      2. A crammed word burst (>= 8 consecutive words at >= 4.2 words/sec & avg conf < 0.12).
    """
    if not aligned_words or not vocal_islands:
        return False, ""

    # Check 1: Orphan major vocal island (especially a missed final chorus after a long bridge)
    for idx, isl in enumerate(vocal_islands):
        if isl.voiced_sec < 3.5 and (isl.end_sec - isl.start_sec) < 4.5:
            continue
        overlapping = sum(
            1
            for aw in aligned_words
            if min(aw.end_sec, isl.end_sec + 0.5) - max(aw.start_sec, isl.start_sec - 0.5) > 0.0
        )
        if overlapping == 0:
            return (
                True,
                f"orphan vocal island #{idx + 1} ({isl.start_sec:.1f}s-{isl.end_sec:.1f}s, {isl.note_count} notes) had 0 aligned words",
            )

    # Check 2: Crammed low-confidence word burst
    win = 8
    if len(aligned_words) >= win:
        for i in range(0, len(aligned_words) - win + 1):
            chunk = aligned_words[i : i + win]
            span = max(0.05, chunk[-1].end_sec - chunk[0].start_sec)
            wps = float(win) / span
            avg_conf = sum(aw.confidence for aw in chunk) / float(win)
            if wps >= 4.2 and avg_conf < 0.12:
                return (
                    True,
                    f"crammed low-conf burst ({win} words in {span:.2f}s = {wps:.1f} w/s, conf={avg_conf:.3f} at {chunk[0].start_sec:.1f}s)",
                )

    return False, ""


def _split_words_into_stanzas(words: List[LyricWord], target_groups: int) -> List[List[LyricWord]]:
    """Group words by stanza_index; if lyrics had no blank lines, group by line_index."""
    by_stanza: Dict[int, List[LyricWord]] = {}
    for w in words:
        by_stanza.setdefault(getattr(w, "stanza_index", 0), []).append(w)
    stanzas = [by_stanza[k] for k in sorted(by_stanza.keys()) if by_stanza[k]]
    if len(stanzas) >= 2:
        return stanzas

    # No blank lines in lyrics: fall back to line groups so DP can still split across bridges
    by_line: Dict[int, List[LyricWord]] = {}
    for w in words:
        by_line.setdefault(getattr(w, "line_index", 0), []).append(w)
    lines = [by_line[k] for k in sorted(by_line.keys()) if by_line[k]]
    if len(lines) >= max(2, target_groups):
        return lines
    return stanzas


def _match_stanzas_to_islands_dp(
    stanzas: List[List[LyricWord]],
    islands: List[_VocalIsland],
) -> List[Tuple[_VocalIsland, List[LyricWord]]]:
    """Monotone DP assigning contiguous stanza groups to vocal islands by syllable-rate fit.

    Handles both S >= M (e.g. Verse + Chorus sharing one island) and M > S (skipping short
    ad-lib or instrumental-bleed islands) while strongly penalizing empty major singing islands.
    """
    S = len(stanzas)
    M = len(islands)
    if S == 0 or M == 0:
        return []

    stanza_syls = [sum(max(1, w.syllables) for w in st) for st in stanzas]
    prefix_syls = [0]
    for c in stanza_syls:
        prefix_syls.append(prefix_syls[-1] + c)

    total_syls = max(1, prefix_syls[-1])
    total_island_dur = sum(max(0.5, isl.end_sec - isl.start_sec) for isl in islands)
    # Target natural singing rate for this song (clamped to realistic 1.0..4.5 syl/s)
    target_rate = max(1.0, min(4.5, float(total_syls) / max(1.0, total_island_dur)))

    INF = 1e18
    # dp[i][j] = min cost to assign first i stanzas across first j islands
    dp = [[INF] * (M + 1) for _ in range(S + 1)]
    parent: Dict[Tuple[int, int], Tuple[int, int]] = {}
    dp[0][0] = 0.0

    for j in range(1, M + 1):
        isl = islands[j - 1]
        isl_dur = max(0.5, isl.end_sec - isl.start_sec)
        # Penalty for leaving island j-1 completely unused (tiny for short ad-lib, huge for a chorus)
        skip_cost = 1.8 * isl.voiced_sec + (12.0 if isl.voiced_sec >= 5.0 else 0.0)

        for i in range(0, S + 1):
            # Option 1: skip island j-1 (0 stanzas assigned to it)
            if dp[i][j - 1] + skip_cost < dp[i][j]:
                dp[i][j] = dp[i][j - 1] + skip_cost
                parent[(i, j)] = (i, j - 1)

            # Option 2: assign stanzas [p .. i) to island j-1
            for p in range(0, i):
                if dp[p][j - 1] >= INF * 0.5:
                    continue
                syls = prefix_syls[i] - prefix_syls[p]
                rate = float(syls) / isl_dur
                # Symmetric log-ratio cost around target_rate + strong cramming penalty (> 5.0 syl/s)
                ratio = max(rate, 0.05) / target_rate
                rate_cost = abs(float(np.log(ratio))) * (4.0 + 0.15 * isl_dur)
                if rate > 5.0:
                    rate_cost += (rate - 5.0) * 6.0
                if rate < 0.45:
                    rate_cost += (0.45 - rate) * 10.0
                cand = dp[p][j - 1] + rate_cost
                if cand < dp[i][j]:
                    dp[i][j] = cand
                    parent[(i, j)] = (p, j - 1)

    if dp[S][M] >= INF * 0.5:
        return []

    # Backtrack assignments
    assignments: List[Tuple[_VocalIsland, List[LyricWord]]] = []
    ci, cj = S, M
    while cj > 0:
        pi, pj = parent[(ci, cj)]
        if pi < ci:
            grp: List[LyricWord] = []
            for k in range(pi, ci):
                grp.extend(stanzas[k])
            assignments.append((islands[cj - 1], grp))
        ci, cj = pi, pj
    assignments.reverse()
    return assignments


def _realign_by_vocal_islands(
    emissions_2d,
    sec_per_frame: float,
    words: List[LyricWord],
    tokenizer,
    aligner,
    vocal_islands: List[_VocalIsland],
) -> List[AlignedWord]:
    """v3.8.2: Re-align lyrics per vocal island by slicing the already-computed GPU emissions."""
    stanzas = _split_words_into_stanzas(words, len(vocal_islands))
    assignments = _match_stanzas_to_islands_dp(stanzas, vocal_islands)
    if not assignments:
        return []

    num_frames = int(emissions_2d.shape[0])
    recovered: List[AlignedWord] = []
    for idx, (isl, grp_words) in enumerate(assignments):
        prev_end = assignments[idx - 1][0].end_sec if idx > 0 else 0.0
        next_start = assignments[idx + 1][0].start_sec if (idx + 1) < len(assignments) else num_frames * sec_per_frame
        win_start = max(prev_end, isl.start_sec - 0.60)
        win_end = min(next_start, isl.end_sec + 0.60)
        f0 = max(0, int(np.floor(win_start / sec_per_frame)))
        f1 = min(num_frames, int(np.ceil(win_end / sec_per_frame)))
        sub_tokens = tokenizer([w.align_token for w in grp_words])
        min_needed_frames = sum(len(t) for t in sub_tokens) + len(sub_tokens) + 4
        if (f1 - f0) <= min_needed_frames:
            return []

        sub_spans = aligner(emissions_2d[f0:f1], sub_tokens)
        for word_obj, spans in zip(grp_words, sub_spans):
            if not spans:
                continue
            start_sec = (spans[0].start + f0) * sec_per_frame
            end_sec = (spans[-1].end + f0) * sec_per_frame
            total_frames = sum(max(1, s.end - s.start) for s in spans)
            avg_score = sum(s.score * max(1, s.end - s.start) for s in spans) / float(total_frames)
            recovered.append(
                AlignedWord(
                    word=word_obj,
                    start_sec=float(start_sec),
                    end_sec=float(end_sec),
                    confidence=float(avg_score),
                )
            )
    return recovered


def _spans_to_aligned_words(
    words: List[LyricWord],
    token_spans,
    sec_per_frame: float,
) -> List[AlignedWord]:
    aligned: List[AlignedWord] = []
    for word_obj, spans in zip(words, token_spans):
        if not spans:
            continue
        start_sec = spans[0].start * sec_per_frame
        end_sec = spans[-1].end * sec_per_frame
        total_frames = sum(max(1, s.end - s.start) for s in spans)
        avg_score = sum(s.score * max(1, s.end - s.start) for s in spans) / float(total_frames)
        aligned.append(
            AlignedWord(
                word=word_obj,
                start_sec=float(start_sec),
                end_sec=float(end_sec),
                confidence=float(avg_score),
            )
        )
    return aligned


def run_mms_forced_alignment(
    lead_vocal_wav: Path,
    words: List[LyricWord],
    cfg: PipelineConfig,
    raw_notes: List[RawNote] | None = None,
    pitch_track=None,
    return_emissions: bool = False,
):
    """Align English words directly against the lead vocal stem on GPU/CUDA.

    v3.8.2 upgrades:
      1. Vocal-activity bridge muting: silences long non-vocal instrumental bridges (>= 1.5s)
         using Stage 2 singing notes & F0 so MMS_FA glides cleanly across solos/bridges.
      2. Automatic collapse & orphan-island recovery: if CTC still leaves a major singing
         island empty or crams words at impossible speed, re-aligns stanzas across vocal
         islands using the already-computed GPU emissions tensor.
    """
    if not words:
        return ([], None) if return_emissions else []

    print(f"[Stage 3A] Running GPU forced alignment (MMS_FA) on {len(words)} words ({lead_vocal_wav.name})...")
    import soundfile as sf
    import torch
    import torchaudio

    device = torch.device(
        cfg.device if (cfg.device == "cuda" and torch.cuda.is_available()) else "cpu"
    )
    bundle = torchaudio.pipelines.MMS_FA
    target_sr = bundle.sample_rate  # 16000 Hz

    audio_np, sr = sf.read(str(lead_vocal_wav), dtype="float32", always_2d=True)
    mono = audio_np.mean(axis=1)
    mono_clean, agc_applied = _apply_gentle_local_agc(mono, sr)
    if agc_applied:
        print("          Whisper-aware local AGC leveled quiet vocal passages before alignment.")

    waveform = torch.from_numpy(mono_clean).unsqueeze(0)  # [1, T]
    if sr != target_sr:
        waveform = torchaudio.functional.resample(waveform, sr, target_sr)

    model = bundle.get_model(with_star=False).to(device)
    model.eval()
    tokenizer = bundle.get_tokenizer()
    aligner = bundle.get_aligner()

    with torch.inference_mode():
        emissions, _ = model(waveform.to(device))
        emissions = torch.log_softmax(emissions, dim=-1).cpu()

    tokens = tokenizer([w.align_token for w in words])
    token_spans = aligner(emissions[0], tokens)

    num_frames = emissions.shape[1]
    audio_duration = waveform.shape[1] / float(target_sr)
    sec_per_frame = audio_duration / float(num_frames)

    aligned = _spans_to_aligned_words(words, token_spans, sec_per_frame)

    # v3.8.2: Self-checking collapse & orphan-island recovery
    vocal_islands = _cluster_vocal_islands(raw_notes, mono=mono_clean, sr=sr)
    if len(vocal_islands) >= 2 and aligned:
        collapsed, reason = _detect_alignment_collapse(aligned, vocal_islands)
        if collapsed:
            print(f"          [Recovery] Detected MMS_FA collapse ({reason}); re-aligning across {len(vocal_islands)} vocal islands...")
            try:
                recovered = _realign_by_vocal_islands(
                    emissions[0], sec_per_frame, words, tokenizer, aligner, vocal_islands
                )
                if len(recovered) == len(aligned):
                    still_collapsed, _ = _detect_alignment_collapse(recovered, vocal_islands)
                    old_conf = sum(a.confidence for a in aligned) / float(len(aligned))
                    new_conf = sum(a.confidence for a in recovered) / float(len(recovered))
                    if (not still_collapsed and new_conf >= old_conf - 0.03) or (new_conf > old_conf + 0.03):
                        print(
                            f"          [Recovery] Vocal-island alignment succeeded "
                            f"(avg confidence {old_conf:.3f} -> {new_conf:.3f})."
                        )
                        aligned = recovered
            except Exception as exc:
                print(f"          [Recovery] Vocal-island fallback skipped ({exc}); keeping primary alignment.")

    print(f"          Aligned {len(aligned)}/{len(words)} words cleanly.")
    if return_emissions:
        char_to_id: dict[str, int] = {}
        try:
            char_to_id = {str(k).lower(): int(v) for k, v in bundle.get_dict(star=None).items()}
        except Exception:
            try:
                labels = bundle.get_labels(star=None)
                char_to_id = {str(lbl).lower(): i for i, lbl in enumerate(labels)}
            except Exception:
                for ch in "abcdefghijklmnopqrstuvwxyz":
                    try:
                        toks = tokenizer([ch])
                        if toks and toks[0]:
                            char_to_id[ch] = int(toks[0][0])
                    except Exception:
                        pass
        ctc_payload = {
            "log_probs": emissions[0].numpy(),
            "sec_per_frame": float(sec_per_frame),
            "char_to_id": char_to_id,
        }
        return aligned, ctc_payload
    return aligned


_CONSONANT_INITIAL_CHARS = set("bcdfghjklmnpqrstvwxz")


def refine_pcenter_word_onsets(
    aligned_words: List[AlignedWord],
    lead_dry_wav: Path,
    pitch_track,
    cfg: PipelineConfig,
) -> Tuple[List[AlignedWord], int]:
    """Snap consonant-initial word starts forward to the acoustic vowel P-center (Morton et al. 1976).

    Speech CTC aligners (MMS_FA) place the start timestamp at the leading consonant (/k/, /s/, /t/,
    /str/, etc.) 40-150 ms before the vowel nucleus, whereas OpenUTAU and Synthesizer V anchor MIDI
    notes on the vowel P-center and pull the consonant before the beat via pre-utterance.
    """
    if (
        not cfg.enable_pcenter_snap
        or not aligned_words
        or not lead_dry_wav.exists()
        or cfg.pcenter_max_shift_ms <= 0.0
    ):
        return aligned_words, 0

    try:
        from scipy.signal import butter, sosfiltfilt
        import soundfile as sf

        audio_np, sr = sf.read(str(lead_dry_wav), dtype="float32", always_2d=True)
        mono = audio_np.mean(axis=1).astype(np.float64)
        if mono.size < 256:
            return aligned_words, 0

        # Bandpass 200-2500 Hz isolates vocalic vowel energy (suppressing sibilant/plosive bursts >3 kHz)
        nyq = 0.5 * float(sr)
        lo = max(0.005, min(0.45, 200.0 / nyq))
        hi = max(lo + 0.02, min(0.95, 2500.0 / nyq))
        sos = butter(4, [lo, hi], btype="bandpass", output="sos")
        vocalic = sosfiltfilt(sos, mono)
        env = np.abs(vocalic)
        # 10 ms moving average envelope
        win = max(8, int(round(0.010 * sr)))
        kernel = np.ones(win, dtype=np.float64) / float(win)
        smooth_env = np.convolve(env, kernel, mode="same")
    except Exception as exc:
        print(f"[Stage 3A] P-center snap skipped ({exc}).")
        return aligned_words, 0

    max_shift_sec = float(cfg.pcenter_max_shift_ms) / 1000.0
    ts_f0 = np.asarray(pitch_track.timestamps, dtype=np.float64) if pitch_track is not None else np.array([])
    conf_f0 = np.asarray(pitch_track.confidence, dtype=np.float64) if pitch_track is not None else np.array([])

    refined: List[AlignedWord] = []
    shifted_count = 0
    for aw in aligned_words:
        tok = (aw.word.align_token or aw.word.display or "").strip().lower()
        dur = aw.end_sec - aw.start_sec
        if not tok or tok[0] not in _CONSONANT_INITIAL_CHARS or dur < 0.14:
            refined.append(aw)
            continue

        # Search window: first min(max_shift_sec, 42% of word duration)
        search_end = min(aw.start_sec + max_shift_sec, aw.start_sec + 0.42 * dur)
        i0 = max(0, int(round(aw.start_sec * sr)))
        i1 = min(smooth_env.size, int(round(search_end * sr)))
        if i1 - i0 < max(16, int(0.025 * sr)):
            refined.append(aw)
            continue

        seg = smooth_env[i0:i1]
        peak_v = float(np.max(seg))
        if peak_v <= 1e-5:
            refined.append(aw)
            continue

        # Vowel P-center proxy: first sample reaching 50% of local vocalic peak energy
        above = np.where(seg >= 0.22 * peak_v)[0]
        if above.size == 0:
            refined.append(aw)
            continue
        pcenter_sec = aw.start_sec + float(above[0]) / float(sr)

        # Also check first voiced F0 frame inside the search window and take conservative earlier bound
        if ts_f0.size > 0:
            f0_mask = (ts_f0 >= aw.start_sec) & (ts_f0 <= search_end) & (conf_f0 >= cfg.f0_confidence_threshold)
            f0_idxs = np.where(f0_mask)[0]
            if f0_idxs.size > 0:
                voiced_start = float(ts_f0[f0_idxs[0]])
                pcenter_sec = min(pcenter_sec, voiced_start + 0.015)

        shift = pcenter_sec - aw.start_sec
        # Only snap meaningful consonant lead-ins (20 ms .. max_shift_sec) leaving >= 85 ms for vowel
        if 0.020 <= shift <= max_shift_sec and (aw.end_sec - pcenter_sec) >= 0.085:
            refined.append(
                AlignedWord(
                    word=aw.word,
                    start_sec=float(pcenter_sec),
                    end_sec=aw.end_sec,
                    confidence=aw.confidence,
                )
            )
            shifted_count += 1
        else:
            refined.append(aw)

    if shifted_count > 0:
        print(f"          P-center vowel-onset snap adjusted {shifted_count}/{len(aligned_words)} consonant-initial words.")
    return refined, shifted_count



_UNVOICED_ONSET_PREFIXES = ("sh", "ch", "th", "ph", "wh", "p", "t", "k", "f", "s", "h", "c", "q", "x")


def lock_fcpe_voicing_onsets(
    aligned_words: List[AlignedWord],
    pitch_track,
    cfg: PipelineConfig,
) -> Tuple[List[AlignedWord], int]:
    """v3.9.0: Lock post-rest and unvoiced-consonant word starts to the exact FCPE voicing-onset frame.

    Tightens beat feel without chopping consonant articulation time by scanning for the first
    sustained voiced frame (2+ consecutive frames with pitch_hz > 0 and confidence >= threshold).
    """
    if (
        not getattr(cfg, "enable_fcpe_onset_lock", True)
        or not aligned_words
        or pitch_track is None
    ):
        return aligned_words, 0

    ts_f0 = np.asarray(getattr(pitch_track, "timestamps", []), dtype=np.float64)
    f0_hz = np.asarray(getattr(pitch_track, "pitch_hz", []), dtype=np.float64)
    conf_f0 = np.asarray(getattr(pitch_track, "confidence", []), dtype=np.float64)
    if ts_f0.size < 4 or f0_hz.size != ts_f0.size:
        return aligned_words, 0

    max_shift_sec = max(0.01, float(getattr(cfg, "fcpe_onset_max_shift_ms", 55.0)) / 1000.0)
    conf_thresh = float(getattr(cfg, "f0_confidence_threshold", 0.55)) * 0.85
    voiced_mask = (f0_hz > 0.0) & (conf_f0 >= conf_thresh) if conf_f0.size == ts_f0.size else (f0_hz > 0.0)

    locked: List[AlignedWord] = []
    locked_count = 0
    for idx, aw in enumerate(aligned_words):
        dur = aw.end_sec - aw.start_sec
        if dur < 0.14:
            locked.append(aw)
            continue

        prev_end = locked[-1].end_sec if locked else 0.0
        gap_prev = aw.start_sec - prev_end
        tok = (aw.word.align_token or aw.word.display or "").strip().lower()
        is_post_rest = (idx == 0) or (gap_prev >= 0.12)
        is_unvoiced_onset = any(tok.startswith(p) for p in _UNVOICED_ONSET_PREFIXES)

        if not (is_post_rest or is_unvoiced_onset):
            locked.append(aw)
            continue

        win_lo = max(prev_end + 0.005 if locked else 0.0, aw.start_sec - 0.015)
        win_hi = min(aw.end_sec - 0.09, aw.start_sec + max_shift_sec, aw.start_sec + 0.40 * dur)
        if win_hi <= win_lo:
            locked.append(aw)
            continue

        i0 = int(np.searchsorted(ts_f0, win_lo, side="left"))
        i1 = int(np.searchsorted(ts_f0, win_hi, side="right"))
        if i1 - i0 < 2:
            locked.append(aw)
            continue

        onset_t = None
        for k in range(i0, i1 - 1):
            if voiced_mask[k] and voiced_mask[k + 1]:
                onset_t = float(ts_f0[k])
                break

        if onset_t is not None and abs(onset_t - aw.start_sec) >= 0.006 and (aw.end_sec - onset_t) >= 0.09:
            new_syls = aw.syllable_spans
            if new_syls:
                clamped = [
                    (max(onset_t, float(s0)), max(onset_t + 0.02, float(s1)))
                    for s0, s1 in new_syls
                ]
                clamped[0] = (onset_t, max(onset_t + 0.02, clamped[0][1]))
                new_syls = tuple(clamped)
            locked.append(
                AlignedWord(
                    word=aw.word,
                    start_sec=onset_t,
                    end_sec=aw.end_sec,
                    confidence=aw.confidence,
                    syllable_spans=new_syls,
                )
            )
            locked_count += 1
        else:
            locked.append(aw)

    if locked_count > 0:
        print(f"          [Stage 3A] FCPE voicing-onset lock tightened {locked_count} word start(s).")
    return locked, locked_count

def _fix_orphan_line_start_words(
    aligned_words: List[AlignedWord],
    raw_notes: List[RawNote],
) -> List[AlignedWord]:
    """v3.8.2: Rescue low-confidence line-start words pulled onto the previous line's reverb tail.

    Example: 'subtlety | between ... [1.55s gap] ... the evening' where 'between' (start of line 4)
    landed at conf=0.025 glued to 'subtlety' instead of right before 'the evening'.
    """
    if len(aligned_words) < 3:
        return list(aligned_words)

    out = list(aligned_words)
    sorted_notes = sorted(raw_notes, key=lambda n: n.start_sec) if raw_notes else []
    rescued = 0

    for i in range(1, len(out) - 1):
        prev_aw = out[i - 1]
        cur_aw = out[i]
        next_aw = out[i + 1]

        # Only skip high-confidence phoneme-aligned words; low-conf stranded line-starts
        # (e.g. "but" stranded 1.6s before the chorus) still need orphan rescue
        if getattr(cur_aw, "syllable_spans", ()) and cur_aw.confidence >= 0.12:
            continue

        prev_line = getattr(prev_aw.word, "line_index", 0)
        cur_line = getattr(cur_aw.word, "line_index", 0)
        next_line = getattr(next_aw.word, "line_index", 0)

        if cur_aw.confidence >= 0.12:
            continue

        gap_prev = cur_aw.start_sec - prev_aw.end_sec
        gap_next = next_aw.start_sec - cur_aw.end_sec

        # Standard case: first word of a new line followed by another word on the same line
        is_line_start = (cur_line != prev_line and next_line == cur_line)
        # Standalone/severely stranded case (e.g. "But\nYou didn't have to cut me off" at conf=0.002, gap_next=1.62s)
        is_severely_stranded = (cur_line != prev_line and cur_aw.confidence < 0.05 and gap_next >= 1.00 and gap_prev >= 0.25)
        if not (is_line_start or is_severely_stranded):
            continue

        glued_to_prev = (gap_prev <= 0.18 and gap_next >= 0.45)
        stranded_in_solo = (
            (cur_aw.confidence < 0.05 and gap_next >= 0.80)
            or (cur_aw.confidence < 0.12 and gap_next >= 1.50)
        )
        if not (glued_to_prev or stranded_in_solo):
            continue

        # Look for an unaligned singing note immediately preceding next_aw
        target_start = None
        target_end = None
        for n in reversed(sorted_notes):
            if n.end_sec <= next_aw.start_sec + 0.06 and n.start_sec >= cur_aw.end_sec + 0.25:
                if next_aw.start_sec - n.end_sec <= 0.25:
                    target_start = n.start_sec
                    target_end = min(next_aw.start_sec, n.end_sec)
                    break

        if target_start is None or target_end is None:
            est_dur = min(0.55, max(0.18, 0.28 * max(1, cur_aw.word.syllables)), gap_next - 0.04)
            target_end = next_aw.start_sec
            target_start = max(prev_aw.end_sec + 0.25, target_end - est_dur)

        if target_end - target_start >= 0.10:
            out[i] = AlignedWord(
                word=cur_aw.word,
                start_sec=float(target_start),
                end_sec=float(target_end),
                confidence=cur_aw.confidence,
                syllable_spans=(),  # Clear stale pre-rescue spans after moving across gap
            )
            rescued += 1

    if rescued > 0:
        print(f"          [Stage 3B] Orphan line-start snap rescued {rescued} drifted word(s).")
    return out


def _fix_orphan_line_end_words(
    aligned_words: List[AlignedWord],
    raw_notes: List[RawNote],
) -> List[AlignedWord]:
    """v3.8.9k: Mirror of orphan line-start rescue for line-ending words pulled across a breath gap
    onto the start of the NEXT line (e.g. 'feels so ... [1.03s gap] ... rough | no you didn't').
    """
    if len(aligned_words) < 3:
        return list(aligned_words)

    out = list(aligned_words)
    sorted_notes = sorted(raw_notes, key=lambda n: n.start_sec) if raw_notes else []
    rescued = 0

    for i in range(1, len(out) - 1):
        prev_aw = out[i - 1]
        cur_aw = out[i]
        next_aw = out[i + 1]

        prev_line = getattr(prev_aw.word, "line_index", 0)
        cur_line = getattr(cur_aw.word, "line_index", 0)
        next_line = getattr(next_aw.word, "line_index", 0)

        # Must be the final word of a lyric line, followed by a new line
        if cur_line != prev_line or next_line == cur_line:
            continue
        # v3.8.9q: Allow up to 0.45 confidence for line-end words pulled across a breath gap (e.g. "heir")
        if cur_aw.confidence >= 0.45:
            continue

        gap_prev = cur_aw.start_sec - prev_aw.end_sec
        gap_next = next_aw.start_sec - cur_aw.end_sec
        if not (gap_prev >= 0.55 and gap_next <= 0.16):
            continue

        # 1) Look for an unaligned singing note immediately following prev_aw.end_sec
        target_start = None
        target_end = None
        for n in sorted_notes:
            if n.start_sec >= prev_aw.end_sec - 0.05 and n.end_sec <= cur_aw.start_sec - 0.25:
                if n.start_sec - prev_aw.end_sec <= 0.25:
                    target_start = max(prev_aw.end_sec, n.start_sec)
                    target_end = n.end_sec
                    break

        # 2) Otherwise, if prev_aw stretched long (e.g. 'so' at 690ms swallowed 'rough'), share its tail
        if target_start is None or target_end is None:
            prev_dur = prev_aw.end_sec - prev_aw.start_sec
            if prev_dur >= 0.45:
                tail = min(0.32, max(0.18, 0.42 * prev_dur))
                split_t = prev_aw.end_sec - tail
                if split_t - prev_aw.start_sec >= 0.18:
                    prev_syls = prev_aw.syllable_spans
                    if prev_syls:
                        clamped = [(max(prev_aw.start_sec, min(split_t, float(s0))), max(prev_aw.start_sec, min(split_t, float(s1)))) for s0, s1 in prev_syls]
                        clamped[-1] = (min(clamped[-1][0], split_t), split_t)
                        prev_syls = tuple(clamped)
                    out[i - 1] = AlignedWord(
                        word=prev_aw.word,
                        start_sec=prev_aw.start_sec,
                        end_sec=float(split_t),
                        confidence=prev_aw.confidence,
                        syllable_spans=prev_syls,
                    )
                    target_start = split_t
                    target_end = prev_aw.end_sec
            if target_start is None or target_end is None:
                est_dur = min(0.38, max(0.18, 0.24 * max(1, cur_aw.word.syllables)), gap_prev - 0.15)
                target_start = prev_aw.end_sec
                target_end = prev_aw.end_sec + est_dur

        if target_end - target_start >= 0.10:
            out[i] = AlignedWord(
                word=cur_aw.word,
                start_sec=float(target_start),
                end_sec=float(target_end),
                confidence=cur_aw.confidence,
                syllable_spans=(),
            )
            rescued += 1

    if rescued > 0:
        print(f"          [Stage 3B] Orphan line-end snap rescued {rescued} drifted word(s).")
    return out


_UNSTRESSED_FUNC_WORDS = frozenset({
    "a", "an", "the", "and", "but", "or", "for", "of", "to", "in", "on", "at",
    "that", "it", "is", "was", "as", "by", "if",
})


def _fix_function_word_overstretch(
    aligned_words: List[AlignedWord],
) -> List[AlignedWord]:
    """v3.8.9n: Prevent unstressed single-syllable function words ('but', 'that', 'and', etc.)
    from over-stretching across silence or extra notes and crushing immediately following words
    into <100ms stubs (e.g. 'but' 880ms crushing 'admit that i was', or 'that' stretching 3.28s)."""
    if not aligned_words:
        return list(aligned_words)

    def _clamp_s(spans, w0: float, w1: float):
        if not spans:
            return ()
        clamped = [(max(w0, min(w1, float(s0))), max(w0, min(w1, float(s1)))) for s0, s1 in spans]
        clamped[0] = (w0, max(w0, clamped[0][1]))
        clamped[-1] = (min(clamped[-1][0], w1), w1)
        return tuple(clamped)

    out = list(aligned_words)
    n = len(out)
    i = 0
    while i < n:
        aw = out[i]
        tok = aw.word.align_token.lower()
        dur = aw.end_sec - aw.start_sec
        if tok in _UNSTRESSED_FUNC_WORDS and dur > 0.55:
            # Case A: Overstretched function word followed on the same line by crushed words
            cur_li = aw.word.line_index
            cluster_end = i
            crushed_cnt = 0
            crushed_multi = False
            for j in range(i + 1, min(n, i + 6)):
                wj = out[j]
                if wj.word.line_index != cur_li:
                    break
                gap_j = wj.start_sec - out[j - 1].end_sec
                if gap_j > 0.25:
                    break
                dj = wj.end_sec - wj.start_sec
                syl_j = max(1, wj.word.syllables)
                is_crushed = (dj < 0.115) or (syl_j >= 2 and dj < 0.155)
                if is_crushed:
                    crushed_cnt += 1
                    if syl_j >= 2 and dj < 0.115:
                        crushed_multi = True
                    cluster_end = j
                elif crushed_cnt == 0 and j == i + 1 and dj < 0.28:
                    # Allow 1 short connector (e.g. "i'll") immediately before the crushed run
                    cluster_end = j
                else:
                    break

            if (crushed_cnt >= 2 or crushed_multi) and cluster_end > i:
                span_end = out[cluster_end].end_sec
                new_end_i = aw.start_sec + min(0.28, max(0.16, dur * 0.35))
                if span_end - new_end_i >= 0.12 * (cluster_end - i):
                    out[i] = AlignedWord(
                        word=aw.word,
                        start_sec=aw.start_sec,
                        end_sec=new_end_i,
                        confidence=aw.confidence,
                        syllable_spans=_clamp_s(aw.syllable_spans, aw.start_sec, new_end_i),
                    )
                    weights = [max(1.0, float(out[k].word.syllables)) for k in range(i + 1, cluster_end + 1)]
                    tot_w = sum(weights)
                    t_cur = new_end_i
                    avail = span_end - new_end_i
                    for idx_w, k in enumerate(range(i + 1, cluster_end + 1)):
                        wk = out[k]
                        t_nxt = span_end if idx_w == len(weights) - 1 else (t_cur + avail * (weights[idx_w] / tot_w))
                        out[k] = AlignedWord(
                            word=wk.word,
                            start_sec=t_cur,
                            end_sec=t_nxt,
                            confidence=wk.confidence,
                            syllable_spans=(),
                        )
                        t_cur = t_nxt
                    i = cluster_end + 1
                    continue

            # Case B: Runaway >1.5s single-syllable function word (e.g. duet overlap belt on "that")
            if dur > 1.50:
                capped_end = aw.start_sec + 0.45
                out[i] = AlignedWord(
                    word=aw.word,
                    start_sec=aw.start_sec,
                    end_sec=capped_end,
                    confidence=aw.confidence,
                    syllable_spans=_clamp_s(aw.syllable_spans, aw.start_sec, capped_end),
                )
        i += 1
    return out


def _snap_words_to_note_boundaries(
    raw_notes: List[RawNote],
    aligned_words: List[AlignedWord],
    snap_window_sec: float = 0.14,
) -> List[AlignedWord]:
    """v3.6.1: Prevent slightly early speech-aligned word starts from chopping a tiny tail fragment
    off the previous GAME/F0 note right before a real pitch-change note boundary.

    Fixes one-note-shift glitches such as:
      - 'a secret' where 'secret' started 125 ms early on 'a' (MIDI 67) right before MIDI 69 ('se-')
      - 'our time together' where 'together' started 103 ms early on 'time' (MIDI 67) right before MIDI 69
    """
    if len(raw_notes) < 2 or len(aligned_words) < 2 or snap_window_sec <= 0.0:
        return list(aligned_words)

    def _clamp_syls(spans, w0: float, w1: float):
        if not spans:
            return ()
        clamped = [(max(w0, min(w1, float(s0))), max(w0, min(w1, float(s1)))) for s0, s1 in spans]
        clamped[0] = (w0, max(w0, clamped[0][1]))
        clamped[-1] = (min(clamped[-1][0], w1), w1)
        return tuple(clamped)

    snapped = [
        AlignedWord(
            word=aw.word,
            start_sec=aw.start_sec,
            end_sec=aw.end_sec,
            confidence=aw.confidence,
            syllable_spans=aw.syllable_spans,
        )
        for aw in aligned_words
    ]
    sorted_notes = sorted(raw_notes, key=lambda n: n.start_sec)

    for idx_aw in range(1, len(snapped)):
        aw = snapped[idx_aw]
        prev_aw = snapped[idx_aw - 1]
        ws = aw.start_sec

        # Find the raw_note containing ws
        for n_idx in range(len(sorted_notes) - 1):
            n_cur = sorted_notes[n_idx]
            n_nxt = sorted_notes[n_idx + 1]
            if not (n_cur.start_sec < ws < n_cur.end_sec):
                continue
            dist_to_end = n_cur.end_sec - ws
            gap_to_nxt = n_nxt.start_sec - n_cur.end_sec
            # Must be near the tail of n_cur, immediately before a pitch-change note n_nxt,
            # with aw clearly extending onto n_nxt and prev_aw occupying n_cur.
            if (
                dist_to_end <= min(snap_window_sec, 0.35 * max(0.0, aw.end_sec - aw.start_sec))
                and -0.01 <= gap_to_nxt <= 0.05
                and n_nxt.midi_note != n_cur.midi_note
                and aw.end_sec >= n_nxt.start_sec + 0.06
                and prev_aw.end_sec >= n_cur.start_sec - 0.02
            ):
                new_start = n_nxt.start_sec
                if aw.end_sec - new_start >= 0.06:
                    snapped[idx_aw] = AlignedWord(
                        word=aw.word,
                        start_sec=new_start,
                        end_sec=aw.end_sec,
                        confidence=aw.confidence,
                        syllable_spans=_clamp_syls(aw.syllable_spans, new_start, aw.end_sec),
                    )
                    if prev_aw.end_sec < n_cur.end_sec:
                        snapped[idx_aw - 1] = AlignedWord(
                            word=prev_aw.word,
                            start_sec=prev_aw.start_sec,
                            end_sec=n_cur.end_sec,
                            confidence=prev_aw.confidence,
                            syllable_spans=_clamp_syls(prev_aw.syllable_spans, prev_aw.start_sec, n_cur.end_sec),
                        )
            break

    # Generalized confidence-scaled backward pitch-step snap for blind <blank> words (conf < 0.08):
    # When CTC emits <blank>, Viterbi places the word start arbitrarily inside a sustained belted span.
    # If aw.start_sec lands inside an unclaimed pitch-changing note (n_cur.midi_note != n_prev.midi_note)
    # within a confidence-scaled tolerance while prev_aw already covers its syllable/duration floor
    # on preceding note(s), snap aw.start_sec to the clean pitch-step onset instead of bisecting it.
    for idx_aw in range(1, len(snapped)):
        aw = snapped[idx_aw]
        prev_aw = snapped[idx_aw - 1]
        if aw.confidence >= 0.08 or aw.syllable_spans:
            continue
        if getattr(aw.word, "line_index", 0) != getattr(prev_aw.word, "line_index", 0):
            continue
        ws = aw.start_sec
        blind_tol = 0.25 + (1.0 - aw.confidence / 0.08) * 0.50
        prev_syls = max(1, int(prev_aw.word.syllables))
        prev_floor = max(0.20, 0.16 * prev_syls)
        for n_idx in range(1, len(sorted_notes)):
            n_cur = sorted_notes[n_idx]
            n_prev = sorted_notes[n_idx - 1]
            if not (n_cur.start_sec + 0.05 < ws < n_cur.end_sec - 0.08):
                continue
            shift_s = ws - n_cur.start_sec
            if (
                shift_s <= blind_tol
                and n_cur.midi_note != n_prev.midi_note
                and prev_aw.start_sec < n_cur.start_sec - 0.02
                and (n_cur.start_sec - prev_aw.start_sec) >= prev_floor
                and (aw.end_sec - n_cur.start_sec) >= 0.10
            ):
                # Never steal a multi-syllable preceding word's remaining syllable note(s) on large snaps
                if prev_syls >= 2 and shift_s > snap_window_sec:
                    prev_notes_before = sum(
                        1
                        for pn in sorted_notes[:n_idx]
                        if pn.end_sec > prev_aw.start_sec + 0.04 and pn.start_sec < n_cur.start_sec - 0.02
                    )
                    if prev_notes_before < prev_syls:
                        break
                new_start = n_cur.start_sec
                snapped[idx_aw] = AlignedWord(
                    word=aw.word,
                    start_sec=new_start,
                    end_sec=aw.end_sec,
                    confidence=aw.confidence,
                    syllable_spans=(),
                )
                if prev_aw.end_sec > new_start:
                    snapped[idx_aw - 1] = AlignedWord(
                        word=prev_aw.word,
                        start_sec=prev_aw.start_sec,
                        end_sec=max(prev_aw.start_sec + 0.06, new_start),
                        confidence=prev_aw.confidence,
                        syllable_spans=prev_aw.syllable_spans,
                    )
            break

    return snapped


def _split_notes_at_word_boundaries(
    raw_notes: List[RawNote],
    aligned_words: List[AlignedWord],
    min_piece_sec: float = 0.04,
) -> List[RawNote]:
    """Split sustained same-pitch notes when a new aligned word starts inside them."""
    if not raw_notes or not aligned_words:
        return list(raw_notes)

    result: List[RawNote] = []

    for note in raw_notes:
        # v3.3.3: Only split a RawNote at aw[k].start_sec when an EARLIER word aw[k-1]
        # actually overlaps this note before the cut. Never slice off and discard the
        # singer's real acoustic attack on a phrase-starting word when MMS_FA is slightly late!
        cuts = []
        for idx_aw, aw in enumerate(aligned_words):
            ws = aw.start_sec
            if not ((note.start_sec + min_piece_sec) < ws < (note.end_sec - min_piece_sec)):
                continue
            if idx_aw == 0:
                continue
            prev_aw = aligned_words[idx_aw - 1]
            if prev_aw.end_sec <= note.start_sec - 0.03:
                continue
            cuts.append(ws)
        if not cuts:
            result.append(note)
            continue

        points = [note.start_sec] + sorted(cuts) + [note.end_sec]
        for a, b in zip(points[:-1], points[1:]):
            if (b - a) >= min_piece_sec:
                result.append(
                    RawNote(
                        start_sec=a,
                        end_sec=b,
                        midi_note=note.midi_note,
                        pitch_hz=note.pitch_hz,
                    )
                )
    return result


def _effective_min_ticks(time_axis: TimeAxis, at_tick: int, cfg: PipelineConfig) -> int:
    """Millisecond-aware minimum note duration so half/double-time BPMs don't break sliver checks."""
    if cfg.min_note_ms > 0.0:
        ms_ticks = time_axis.ms_to_ticks(cfg.min_note_ms, at_tick=at_tick)
        return max(15, ms_ticks)
    return max(15, int(cfg.min_note_ticks))


def _stabilize_held_notes(notes: List[AlignedNote], time_axis: TimeAxis) -> List[AlignedNote]:
    """Smooth out brief 1-2 semitone dips inside held vowels and tiny chopped lead-ins."""
    if len(notes) < 2:
        return notes

    # Pass 1: Absorb tiny chopped lead-in slivers (<= 65 ms) right before a '+~' of the same word
    pass1: List[AlignedNote] = []
    i = 0
    while i < len(notes):
        cur = notes[i]
        if i + 1 < len(notes):
            nxt = notes[i + 1]
            cur_ms = (cur.end_sec - cur.start_sec) * 1000.0
            nxt_ms = (nxt.end_sec - nxt.start_sec) * 1000.0
            # v3.1.1: Also absorb <= 90 ms consonant-bleed onset slivers before long (>= 200 ms, >= 3x)
            # held vowels even across up to 5 semitones (fixes 'heart' 47-72 ms C#5 -> 2.2s A4 voice cracks!)
            is_short_sliver = (cur_ms <= 65.0 and nxt_ms >= 120.0 and abs(nxt.tone - cur.tone) <= 2)
            is_onset_crack = (cur_ms <= 90.0 and nxt_ms >= 200.0 and nxt_ms >= 3.0 * cur_ms and abs(nxt.tone - cur.tone) <= 5)
            # v3.2.0: Also catch 100-180 ms onset cracks before long >= 1000 ms held chorus vowels (e.g. 'heart' 160ms C5 -> 2.1s A4)
            is_long_held_crack = (cur_ms <= 180.0 and nxt_ms >= 1000.0 and nxt_ms >= 6.0 * cur_ms and abs(nxt.tone - cur.tone) <= 5)
            if (
                cur.word_index >= 0
                and nxt.word_index == cur.word_index
                and nxt.lyric == "+~"
                and cur.lyric not in ("+", "+~")
                and (is_short_sliver or is_onset_crack or is_long_held_crack)
            ):
                merged_end_tick = max(
                    cur.position_tick + cur.duration_tick,
                    nxt.position_tick + nxt.duration_tick,
                )
                pass1.append(
                    AlignedNote(
                        position_tick=cur.position_tick,
                        duration_tick=merged_end_tick - cur.position_tick,
                        tone=nxt.tone,
                        lyric=cur.lyric,
                        start_sec=cur.start_sec,
                        end_sec=max(cur.end_sec, nxt.end_sec),
                        word_index=cur.word_index,
                        confidence=cur.confidence,
                    )
                )
                i += 2
                continue
        pass1.append(cur)
        i += 1

    # Pass 2: Collapse brief 1-2 semitone A -> B -> A pitch dips inside the same held word
    # (e.g. "curse" splitting into A4 -> G#4 (100 ticks) -> A4)
    out: List[AlignedNote] = []
    i = 0
    while i < len(pass1):
        if i + 2 < len(pass1):
            a, b, c = pass1[i], pass1[i + 1], pass1[i + 2]
            b_ms = (b.end_sec - b.start_sec) * 1000.0
            if (
                a.word_index >= 0
                and b.word_index == a.word_index
                and c.word_index == a.word_index
                and b.lyric == "+~"
                and c.lyric == "+~"
                and a.tone == c.tone
                and abs(b.tone - a.tone) <= 2
                and b_ms <= 160.0
            ):
                merged_end = max(
                    a.position_tick + a.duration_tick,
                    c.position_tick + c.duration_tick,
                )
                out.append(
                    AlignedNote(
                        position_tick=a.position_tick,
                        duration_tick=merged_end - a.position_tick,
                        tone=a.tone,
                        lyric=a.lyric,
                        start_sec=a.start_sec,
                        end_sec=max(a.end_sec, c.end_sec),
                        word_index=a.word_index,
                        confidence=a.confidence,
                    )
                )
                i += 3
                continue
        out.append(pass1[i])
        i += 1

    return out


def _clamp_short_note_pitch_spikes(
    notes: List[AlignedNote],
    cfg: PipelineConfig,
) -> List[AlignedNote]:
    """Clamp isolated >N-semitone pitch spikes on ultra-short consonant-heavy notes.

    Example: a 65 ms breathy 'h' onset on 'hear' spiking +4..6 semitones above both
    adjacent phrase notes ('will' and 'me'). Snaps to the pitch-closer neighbor so
    the corrected note stays diatonic to the sung phrase.
    """
    if len(notes) < 3 or cfg.short_note_spike_max_ms <= 0.0:
        return notes

    max_ms = float(cfg.short_note_spike_max_ms)
    thresh = int(max(1, cfg.short_note_spike_semitones))

    for i in range(1, len(notes) - 1):
        cur = notes[i]
        if cur.word_index < 0:
            continue
        dur_ms = (cur.end_sec - cur.start_sec) * 1000.0
        prev_n = notes[i - 1]
        next_n = notes[i + 1]
        same_word_mid = (
            cur.lyric in ("+", "+~")
            and prev_n.word_index == cur.word_index
            and next_n.word_index == cur.word_index
            and prev_n.tone == next_n.tone
        )
        eff_max_ms = max(max_ms, 170.0) if same_word_mid else max_ms
        if dur_ms > eff_max_ms:
            continue
        # Only compare against neighbors within the same musical phrase (<= 0.65 s away)
        if (cur.start_sec - prev_n.end_sec) > 0.65 or (next_n.start_sec - cur.end_sec) > 0.65:
            continue
        if abs(prev_n.tone - next_n.tone) > 4:
            continue
        d_prev = cur.tone - prev_n.tone
        d_next = cur.tone - next_n.tone
        # True isolated spike: strictly above both neighbors or strictly below both
        if d_prev * d_next > 0 and min(abs(d_prev), abs(d_next)) > thresh:
            cur.tone = prev_n.tone if abs(d_prev) <= abs(d_next) else next_n.tone

    return notes



def _fix_sliver_and_syllable_glitches(
    notes: List[AlignedNote],
    word_syllables: Dict[int, int],
    time_axis: TimeAxis,
    cfg: PipelineConfig,
    phoneme_aligned_words: set | None = None,
) -> List[AlignedNote]:
    phoneme_aligned_words = phoneme_aligned_words or set()
    """v3.1.0 guards for compressed contractions, 1-syllable re-articulations, pinched words & truncated tails.

    Fixes four observed real-world vocal synth artifacts:
      1. Single-syllable guard ("when-en"): 1-syllable words never emit '+' and absorb brief
         <= 140 ms same-word '+~' dips/tails within +/-2 semitones.
      2. Same-pitch sliver rebalance ("isn't" 51 ms + '+' 409 ms -> 45% / 55% split):
         prevents DiffSinger/UTAU from crushing the first syllable of a contraction.
      3. Pinched short-word borrow ("caught" 610 ms + "my" 45 ms -> borrow up to 75 ms):
         ensures fast function words reach >= 115 ms when preceded by a held note.
      4. Truncated multi-syllable rescue ("apart" 110 ms before 550 ms rest -> extend up to 320 ms):
         gives 2+ syllable words enough vowel room to sing all syllables cleanly.
    """
    if not notes:
        return notes

    # Pass 0 (v3.1.1): Reassign stolen '+~' continuation to a pinched next word when pitch matches next word
    # Example: "caught" (577ms, p67) + "+~" (134ms, p69) + "my" (45ms, p69) -> "caught" (577ms, p67) + "my" (179ms, p69)
    p0: List[AlignedNote] = []
    idx = 0
    while idx < len(notes):
        cur = notes[idx]
        if (
            idx + 1 < len(notes)
            and p0
            and cur.lyric == "+~"
            and cur.word_index >= 0
            and cur.word_index == p0[-1].word_index
        ):
            nxt = notes[idx + 1]
            prev = p0[-1]
            nxt_ms = (nxt.end_sec - nxt.start_sec) * 1000.0
            cur_ms = (cur.end_sec - cur.start_sec) * 1000.0
            gap_to_nxt_ms = (nxt.start_sec - cur.end_sec) * 1000.0
            prev_ms = (prev.end_sec - prev.start_sec) * 1000.0
            prev_syl = word_syllables.get(prev.word_index, 1)
            tone_diff = abs(cur.tone - prev.tone)
            # Case 1 (v3.8.7 widened): Pinched next word (< 130 ms) preceded by a stolen '+~' on nxt's exact pitch
            is_pinched_stolen = (nxt_ms < 130.0 and cur_ms <= 260.0 and tone_diff >= 1)
            # Case 2 (v3.8.6): >= 3-semitone jump from short 1-syl word onto nxt's exact pitch ("am -> falling")
            is_jump_stolen = (prev_syl <= 1 and prev_ms <= 450.0 and cur_ms <= 450.0 and tone_diff >= 3)
            # Case 3 (v3.8.7): >= 2-semitone step from short 1-syl word where stolen '+~' is longer than nxt ("that -> i")
            is_step_stolen = (prev_syl <= 1 and prev_ms <= 350.0 and cur_ms <= 380.0 and tone_diff >= 2 and cur_ms > nxt_ms)
            # Case 4 (v3.8.7): Big >= 4-semitone leap on a held phrase tail directly into a pinched next word ("breathe -> i")
            is_leap_stolen = (tone_diff >= 4 and cur_ms <= 650.0 and nxt_ms <= 180.0)
            # Case 5 (v3.9.1): Held chorus-note leap-steal ("else -> - (2.0s@54) -> does (0.2s@54)")
            nxt_syl = word_syllables.get(nxt.word_index, 1)
            is_held_leap_stolen = (
                prev_syl <= 1
                and nxt_syl <= 1
                and tone_diff >= 3
                and cur_ms >= 3.0 * max(1.0, nxt_ms)
                and cur_ms >= 500.0
            )
            if (
                nxt.word_index >= 0
                and nxt.word_index != cur.word_index
                and nxt.lyric not in ("+", "+~")
                and -15.0 <= gap_to_nxt_ms <= 45.0
                and cur.tone == nxt.tone
                and (is_pinched_stolen or is_jump_stolen or is_step_stolen or is_leap_stolen or is_held_leap_stolen)
            ):
                # Merge cur into nxt (giving nxt its stolen onset!)
                merged_end_tick = max(cur.position_tick + cur.duration_tick, nxt.position_tick + nxt.duration_tick)
                p0.append(
                    AlignedNote(
                        position_tick=cur.position_tick,
                        duration_tick=merged_end_tick - cur.position_tick,
                        tone=nxt.tone,
                        lyric=nxt.lyric,
                        start_sec=cur.start_sec,
                        end_sec=max(cur.end_sec, nxt.end_sec),
                        word_index=nxt.word_index,
                        confidence=nxt.confidence,
                    )
                )
                idx += 2
                continue
        p0.append(cur)
        idx += 1
    notes = p0

    # Pass 1: Single-syllable guard — never allow '+' on 1-syl words; absorb brief <= 140 ms '+~' within +/-2 st
    p1: List[AlignedNote] = []
    for n in notes:
        syl = word_syllables.get(n.word_index, 1)
        if n.word_index >= 0 and syl <= 1 and n.lyric == "+":
            n.lyric = "+~"

        if (
            p1
            and n.word_index >= 0
            and syl <= 1
            and n.lyric == "+~"
            and p1[-1].word_index == n.word_index
            and abs(n.tone - p1[-1].tone) <= 2
        ):
            dur_ms = (n.end_sec - n.start_sec) * 1000.0
            gap_ms = (n.start_sec - p1[-1].end_sec) * 1000.0
            if dur_ms <= 140.0 and gap_ms <= 60.0:
                prev = p1[-1]
                new_end_tick = max(prev.position_tick + prev.duration_tick, n.position_tick + n.duration_tick)
                prev.duration_tick = new_end_tick - prev.position_tick
                prev.end_sec = max(prev.end_sec, n.end_sec)
                continue
        p1.append(n)

    # Pass 1b (v3.3.4): General same-pitch onset fragment merge before melodic pitch-change syllable
    # Fixes 2+ syllable words (e.g. "never", "second", "nothing") where a split on the same onset
    # pitch (combined <= 340 ms) consumes '+' too early instead of placing syllable 2 on the held
    # melodic pitch change (including across a brief <= 100 ms passing transition note).
    p1b: List[AlignedNote] = []
    idx_1b = 0
    while idx_1b < len(p1):
        merged_1b = False
        if idx_1b + 2 < len(p1):
            a, b = p1[idx_1b], p1[idx_1b + 1]
            syl_a = word_syllables.get(a.word_index, 1)
            a_ms = (a.end_sec - a.start_sec) * 1000.0
            b_ms = (b.end_sec - b.start_sec) * 1000.0
            # v3.9.1: Also catch inverted 2-syl same-pitch splits even for phoneme-aligned words
            # (e.g. "shyness" 183ms@54 + "+" 450ms@54 + "+~" 291ms@53 -> "shy-" 633ms@54 + "+" 291ms@53)
            is_inverted_2syl = (
                syl_a == 2
                and a_ms < 220.0
                and b_ms >= 1.8 * a_ms
                and (a_ms + b_ms) <= 800.0
            )
            if (
                a.word_index >= 0
                and ((a.word_index not in phoneme_aligned_words and (a_ms + b_ms) <= 340.0) or is_inverted_2syl)
                and syl_a >= 2
                and b.word_index == a.word_index
                and a.lyric not in ("+", "+~")
                and b.lyric == "+"
                and a.tone == b.tone
            ):
                c = p1[idx_1b + 2]
                c_ms = (c.end_sec - c.start_sec) * 1000.0
                # Case A: direct next note is the held melodic syllable (>= 200 ms on a different pitch)
                if c.word_index == a.word_index and c.lyric == "+~" and c.tone != a.tone and c_ms >= 200.0:
                    merged_end_tick = max(a.position_tick + a.duration_tick, b.position_tick + b.duration_tick)
                    a.duration_tick = merged_end_tick - a.position_tick
                    a.end_sec = max(a.end_sec, b.end_sec)
                    c.lyric = "+"
                    p1b.append(a)
                    p1b.append(c)
                    idx_1b += 3
                    merged_1b = True
                # Case B: one brief <= 100 ms passing transition note sits before the held melodic syllable
                elif (
                    idx_1b + 3 < len(p1)
                    and c.word_index == a.word_index
                    and c.lyric == "+~"
                    and c_ms <= 100.0
                ):
                    d = p1[idx_1b + 3]
                    d_ms = (d.end_sec - d.start_sec) * 1000.0
                    if d.word_index == a.word_index and d.lyric == "+~" and d.tone != a.tone and d_ms >= 200.0:
                        merged_end_tick = max(
                            a.position_tick + a.duration_tick,
                            c.position_tick + c.duration_tick,
                        )
                        a.duration_tick = merged_end_tick - a.position_tick
                        a.end_sec = max(a.end_sec, c.end_sec)
                        d.lyric = "+"
                        p1b.append(a)
                        p1b.append(d)
                        idx_1b += 4
                        merged_1b = True
        if not merged_1b:
            p1b.append(p1[idx_1b])
            idx_1b += 1
    p1 = p1b

    # Pass 2 (v3.6.0): Multi-syllable sliver rebalance before '+' of the same word (same-pitch AND cross-pitch).
    # Fixes crushed 50-85 ms syllables right before long '+' notes (e.g. "happy" 67ms+580ms, "every" 72ms+180ms,
    # "records" 50ms+311ms, "remember" mid-word 70ms+281ms).
    for i in range(len(p1) - 1):
        cur = p1[i]
        nxt = p1[i + 1]
        if (
            cur.word_index >= 0
            and nxt.word_index == cur.word_index
            and cur.lyric != "+~"
            and nxt.lyric == "+"
        ):
            cur_ms = (cur.end_sec - cur.start_sec) * 1000.0
            nxt_ms = (nxt.end_sec - nxt.start_sec) * 1000.0
            total_ms = (nxt.end_sec - cur.start_sec) * 1000.0
            same_pitch = (cur.tone == nxt.tone)
            # Compute full word span so ratio-based checks see slow held multi-syllable words
            w_end_idx = i + 1
            while w_end_idx + 1 < len(p1) and p1[w_end_idx + 1].word_index == cur.word_index:
                w_end_idx += 1
            word_total_ms = (p1[w_end_idx].end_sec - cur.start_sec) * 1000.0 if cur.lyric != "+" else total_ms

            # v3.9.3: Include immediately following '+~' ties in syllable 2's effective duration
            syl2_tied_end_sec = nxt.end_sec
            t_scan = i + 2
            while t_scan < len(p1) and p1[t_scan].word_index == cur.word_index and p1[t_scan].lyric == "+~":
                syl2_tied_end_sec = p1[t_scan].end_sec
                t_scan += 1
            syl2_tied_ms = (syl2_tied_end_sec - nxt.start_sec) * 1000.0

            is_first_sliver = (cur.lyric != "+" and cur_ms < 95.0 and nxt_ms >= 150.0 and total_ms >= 220.0)
            is_mid_sliver = (cur.lyric == "+" and cur_ms < 105.0 and nxt_ms >= 180.0 and total_ms >= 250.0)
            # v3.9.3: Ratio-based crushed first syllable on slow/legato multi-syllable words
            # (e.g. "paralyzed", "dreaming", "comfort" 161ms/3116ms, "content" 123ms + 231ms + 764ms)
            is_ratio_crushed = (
                cur.lyric != "+"
                and cur_ms < 210.0
                and word_total_ms >= 600.0
                and (cur_ms / max(1.0, word_total_ms)) < 0.16
                and syl2_tied_ms >= 3.0 * max(1.0, cur_ms)
                and nxt_ms >= 180.0
            )
            if is_first_sliver or is_mid_sliver or is_ratio_crushed:
                total_ticks = (nxt.position_tick + nxt.duration_tick) - cur.position_tick
                if total_ticks >= 60:
                    if same_pitch:
                        if is_mid_sliver:
                            target_first_ms = min(200.0, total_ms * 0.35)
                            first_ticks = max(30, time_axis.ms_to_ticks(target_first_ms, at_tick=cur.position_tick))
                        elif is_ratio_crushed:
                            # Same-pitch multi-syllable equalizer: give syllable 1 ~30% up to 480ms
                            target_first_ms = min(480.0, max(240.0, total_ms * 0.25))
                            first_ticks = max(30, time_axis.ms_to_ticks(target_first_ms, at_tick=cur.position_tick))
                        else:
                            first_ticks = max(30, int(round(total_ticks * 0.45)))
                    else:
                        if is_ratio_crushed:
                            # v3.9.5: Use full tied word duration for target (e.g. "journey" 1.8s -> ~380ms,
                            # "content" 1.1s -> ~240ms) and allow tighter keep-floor (115ms) on '+' when tied.
                            has_long_ties = syl2_tied_ms > nxt_ms + 200.0
                            min_nxt_keep = 115.0 if has_long_ties else 200.0
                            max_borrow_ms = max(0.0, nxt_ms - min_nxt_keep)
                            target_base = max(total_ms * 0.38, word_total_ms * 0.22) if has_long_ties else (total_ms * 0.38)
                            target_first_ms = min(cur_ms + max_borrow_ms, min(390.0, max(260.0, target_base)))
                            first_ticks = max(30, time_axis.ms_to_ticks(target_first_ms, at_tick=cur.position_tick))
                        else:
                            # Cross-pitch: gently expand sliver to ~120 ms while keeping nxt >= 110 ms
                            max_borrow_ms = max(0.0, nxt_ms - 110.0)
                            target_first_ms = min(cur_ms + max_borrow_ms, min(125.0, total_ms * 0.42))
                            first_ticks = max(30, time_axis.ms_to_ticks(target_first_ms, at_tick=cur.position_tick))
                    second_ticks = total_ticks - first_ticks
                    if second_ticks >= 30 and first_ticks > cur.duration_tick:
                        split_sec = cur.start_sec + (nxt.end_sec - cur.start_sec) * (first_ticks / float(total_ticks))
                        cur.duration_tick = first_ticks
                        cur.end_sec = split_sec
                        nxt.position_tick = cur.position_tick + first_ticks
                        nxt.duration_tick = second_ticks
                        nxt.start_sec = split_sec

    # Pass 2F (v3.9.3): Same-pitch 3-syllable middle-syllable cap (prevents holding unstressed middle schwas
    # like "paralyzed" 480ms + 2202ms + 1139ms all on p=61 -> caps middle syl to ~320ms, shifts hold to final syl).
    for i in range(len(p1) - 2):
        s0, s1, s2 = p1[i], p1[i + 1], p1[i + 2]
        if (
            s0.word_index >= 0
            and s1.word_index == s0.word_index
            and s2.word_index == s0.word_index
            and s0.lyric not in ("+", "+~")
            and s1.lyric == "+"
            and s2.lyric == "+"
            and s0.tone == s1.tone == s2.tone
        ):
            s1_ms = (s1.end_sec - s1.start_sec) * 1000.0
            s2_ms = (s2.end_sec - s2.start_sec) * 1000.0
            if s1_ms > 600.0 and s1_ms > s2_ms:
                target_s1_ms = 320.0
                new_s1_ticks = max(30, time_axis.ms_to_ticks(target_s1_ms, at_tick=s1.position_tick))
                pair_end_tick = s2.position_tick + s2.duration_tick
                if new_s1_ticks < s1.duration_tick and (pair_end_tick - (s1.position_tick + new_s1_ticks)) >= 60:
                    s1.duration_tick = new_s1_ticks
                    new_split_sec = s1.start_sec + (target_s1_ms / 1000.0)
                    s1.end_sec = new_split_sec
                    s2.position_tick = s1.position_tick + new_s1_ticks
                    s2.duration_tick = pair_end_tick - s2.position_tick
                    s2.start_sec = new_split_sec

    # Pass 2D (v3.6.6 — runs BEFORE Pass 2B): Same-pitch trailing '+~' stub handoff to next word.
    # Must run before multi-syllable de-dup so a tiny trailing '+~' stub on the next word's pitch
    # (e.g. "without" 180ms@71 + "+" 200ms@71 + "+~" 45ms@67 before "a" 165ms@67, or "ruined" +~ 95ms@71
    # before "everything" 305ms@71) is handed to the next word instead of causing Pass 2B to merge
    # the real syllables and promote the tiny stub into a primary '+' syllable.
    p2d: List[AlignedNote] = []
    idx_2d = 0
    while idx_2d < len(p1):
        cur = p1[idx_2d]
        if (
            idx_2d + 1 < len(p1)
            and cur.lyric == "+~"
            and cur.word_index >= 0
            and p1[idx_2d + 1].word_index >= 0
            and p1[idx_2d + 1].word_index != cur.word_index
            and p1[idx_2d + 1].lyric not in ("+", "+~")
            and cur.tone == p1[idx_2d + 1].tone
        ):
            nxt = p1[idx_2d + 1]
            cur_ms = (cur.end_sec - cur.start_sec) * 1000.0
            gap_ms = (nxt.start_sec - cur.end_sec) * 1000.0
            if cur_ms <= 170.0 and -10.0 <= gap_ms <= 35.0:
                nxt_end_tick = nxt.position_tick + nxt.duration_tick
                nxt.position_tick = cur.position_tick
                nxt.duration_tick = nxt_end_tick - cur.position_tick
                nxt.start_sec = cur.start_sec
                idx_2d += 1
                continue
        p2d.append(cur)
        idx_2d += 1
    p1 = p2d

    # Pass 2E (v3.6.6): Stolen-syllable trailing '+~' handoff to under-supplied multi-syllable next word.
    # When Wav2Vec2's word boundary lands late before a multi-syllable word (e.g. "wait" 180ms@69 + "+~" 200ms@64
    # before 3-syllable "another" with only 2 notes 210ms@67 + 200ms@69), transfer the trailing '+~' note
    # to become the first syllable of the next word and shift its existing notes to '+'.
    idx_2e = 0
    while idx_2e < len(p1) - 1:
        cur = p1[idx_2e]
        nxt = p1[idx_2e + 1]
        if (
            cur.lyric == "+~"
            and cur.word_index >= 0
            and nxt.word_index >= 0
            and nxt.word_index != cur.word_index
            and nxt.lyric not in ("+", "+~")
        ):
            nxt_w = nxt.word_index
            nxt_syl = word_syllables.get(nxt_w, 1)
            if nxt_syl >= 2:
                # Count how many notes currently belong to nxt_w
                nxt_end = idx_2e + 1
                while nxt_end < len(p1) and p1[nxt_end].word_index == nxt_w:
                    nxt_end += 1
                nxt_count = nxt_end - (idx_2e + 1)
                cur_ms = (cur.end_sec - cur.start_sec) * 1000.0
                gap_ms = (nxt.start_sec - cur.end_sec) * 1000.0
                if (
                    nxt_count < nxt_syl
                    and 60.0 <= cur_ms <= 360.0
                    and -10.0 <= gap_ms <= 45.0
                ):
                    cur.word_index = nxt_w
                    cur.lyric = nxt.lyric
                    nxt.lyric = "+"
                    # Re-check in case there is another preceding '+~' and nxt_w is still under-supplied
                    if idx_2e > 0:
                        idx_2e -= 1
                        continue
        idx_2e += 1

    # Pass 2B (v3.6.6): Generalized multi-syllable same-pitch de-duplication.
    # Whenever a multi-syllable word (syllables >= 2) still has more notes than syllables AND contains
    # adjacent same-pitch notes (e.g. "remember" 140ms@72+230ms@72, "ruined" 250ms@72+150ms@72,
    # "never" 116ms@67+400ms@67), merge the same-pitch pair and re-label '+' / '+~' cleanly.
    # Guard: never merge two healthy notes if doing so would promote a tiny different-pitch trailing
    # sliver (< 90 ms) into a primary '+' syllable.
    p2b: List[AlignedNote] = []
    idx_2b = 0
    while idx_2b < len(p1):
        cur = p1[idx_2b]
        w_idx = cur.word_index
        if w_idx < 0:
            p2b.append(cur)
            idx_2b += 1
            continue
        j = idx_2b + 1
        while j < len(p1) and p1[j].word_index == w_idx:
            j += 1
        group = list(p1[idx_2b:j])
        n_syl = word_syllables.get(w_idx, 1)
        if n_syl >= 2 and len(group) > n_syl and w_idx not in phoneme_aligned_words:
            merged_any = False
            k = 0
            while len(group) > n_syl and k < len(group) - 1:
                a = group[k]
                b = group[k + 1]
                gap_s = b.start_sec - a.end_sec
                # Check if the note that would be promoted into slot (n_syl - 1) is a tiny sliver
                promoted_idx = n_syl
                promoted_sliver = False
                if promoted_idx < len(group) and promoted_idx > k + 1:
                    p_note = group[promoted_idx]
                    p_ms = (p_note.end_sec - p_note.start_sec) * 1000.0
                    if p_ms < 90.0 and p_note.tone != a.tone:
                        promoted_sliver = True
                if a.tone == b.tone and -0.02 <= gap_s <= 0.08 and not promoted_sliver:
                    merged_end_tick = max(a.position_tick + a.duration_tick, b.position_tick + b.duration_tick)
                    a.duration_tick = merged_end_tick - a.position_tick
                    a.end_sec = max(a.end_sec, b.end_sec)
                    group.pop(k + 1)
                    merged_any = True
                else:
                    k += 1
            if merged_any:
                for gi in range(1, len(group)):
                    group[gi].lyric = "+" if gi < n_syl else "+~"
        p2b.extend(group)
        idx_2b = j
    p1 = p2b

    # Pass 2C (v3.6.4): Phrase-initial pinched-word forward borrow
    # When a phrase starts after a rest (>= 200 ms) with a pinched short word (< 115 ms, e.g. "I" 84ms)
    # right before a long word (>= 240 ms, e.g. "never" 332-516ms), borrow up to 80 ms from the next word's front.
    for i in range(len(p1) - 1):
        cur = p1[i]
        nxt = p1[i + 1]
        if cur.word_index < 0 or cur.lyric in ("+", "+~"):
            continue
        if nxt.word_index < 0 or nxt.word_index == cur.word_index or nxt.lyric in ("+", "+~"):
            continue
        is_phrase_start = (i == 0) or ((cur.start_sec - p1[i - 1].end_sec) >= 0.20)
        if not is_phrase_start:
            continue
        cur_ms = (cur.end_sec - cur.start_sec) * 1000.0
        nxt_ms = (nxt.end_sec - nxt.start_sec) * 1000.0
        gap_ms = (nxt.start_sec - cur.end_sec) * 1000.0
        if cur_ms < 115.0 and nxt_ms >= 240.0 and -10.0 <= gap_ms <= 35.0:
            need_ms = min(80.0, max(0.0, 165.0 - cur_ms))
            max_give_ms = max(0.0, nxt_ms - 180.0)
            borrow_ms = min(need_ms, max_give_ms)
            if borrow_ms >= 15.0:
                borrow_ticks = time_axis.ms_to_ticks(borrow_ms, at_tick=nxt.position_tick)
                min_nxt_ticks = time_axis.ms_to_ticks(180.0, at_tick=nxt.position_tick)
                if borrow_ticks > 0 and (nxt.duration_tick - borrow_ticks) >= min_nxt_ticks:
                    cur.duration_tick += borrow_ticks
                    cur.end_sec = cur.end_sec + borrow_ms / 1000.0
                    nxt.position_tick += borrow_ticks
                    nxt.duration_tick -= borrow_ticks
                    nxt.start_sec = cur.end_sec

    # Pass 3: Pinched short-word borrow ("caught" 610 ms + "my" 45 ms -> borrow up to 75 ms from prev tail)
    for i in range(1, len(p1)):
        cur = p1[i]
        prev = p1[i - 1]
        if cur.word_index < 0 or cur.lyric in ("+", "+~"):
            continue
        cur_ms = (cur.end_sec - cur.start_sec) * 1000.0
        prev_ms = (prev.end_sec - prev.start_sec) * 1000.0
        gap_ms = (cur.start_sec - prev.end_sec) * 1000.0
        is_pinched_short = (cur_ms < 95.0 and prev_ms >= 320.0)
        is_pinched_same_pitch_content = (
            len(cur.lyric) >= 4
            and cur_ms < 180.0
            and prev.lyric == "+"
            and prev.tone == cur.tone
            and prev_ms >= 380.0
        )
        is_pinched_after_tie = (
            cur_ms < 140.0
            and prev.lyric == "+~"
            and prev.tone == cur.tone
            and prev_ms >= 250.0
        )
        if (is_pinched_short or is_pinched_same_pitch_content or is_pinched_after_tie) and -10.0 <= gap_ms <= 40.0:
            target_cur = 280.0 if is_pinched_same_pitch_content else (185.0 if is_pinched_after_tie else 115.0)
            cap_borrow = 120.0 if is_pinched_same_pitch_content else 75.0
            need_ms = min(cap_borrow, max(0.0, target_cur - cur_ms))
            min_prev_keep = 180.0 if is_pinched_after_tie else 220.0
            max_give_ms = max(0.0, prev_ms - min_prev_keep)
            borrow_ms = min(need_ms, max_give_ms)
            if borrow_ms >= 15.0:
                borrow_ticks = time_axis.ms_to_ticks(borrow_ms, at_tick=prev.position_tick)
                min_prev_ticks = time_axis.ms_to_ticks(200.0, at_tick=prev.position_tick)
                if prev.duration_tick - borrow_ticks >= min_prev_ticks and borrow_ticks > 0:
                    prev.duration_tick -= borrow_ticks
                    prev.end_sec = max(prev.start_sec + 0.20, prev.end_sec - borrow_ms / 1000.0)
                    cur.position_tick = prev.position_tick + prev.duration_tick
                    cur.duration_tick += borrow_ticks
                    cur.start_sec = prev.end_sec

    # Pass 4 (v3.3.0): General Multi-Syllable Enunciation Floor
    # Ensures 2+ syllable words (whether 1 note or split across multiple notes) get enough total
    # duration (~155 ms/syllable, e.g. 310 ms for 2-syl, 465 ms for 3-syl) so SynthV / OpenUTAU
    # can enunciate every syllable clearly instead of mumbling ("affection" in 210 ms before 2s rest).
    _SHORT_FUNC_WORDS = {
        "a", "an", "the", "of", "to", "in", "on", "at", "by", "for",
        "my", "your", "our", "or", "and", "but", "as", "is", "was",
    }
    i = 0
    while i < len(p1):
        cur = p1[i]
        if cur.word_index < 0 or cur.lyric in ("+", "+~"):
            i += 1
            continue
        # Collect contiguous notes belonging to this word
        j = i + 1
        while j < len(p1) and p1[j].word_index == cur.word_index:
            j += 1
        syl = word_syllables.get(cur.word_index, 1)
        if syl >= 2:
            first_n = p1[i]
            last_n = p1[j - 1]
            total_ms = (last_n.end_sec - first_n.start_sec) * 1000.0
            min_enunc_ms = min(650.0, max(165.0, 155.0 * syl))
            # v3.3.3: For phrase-ending 3+ syl words before a long rest or end-of-song, ensure final syllable holds >= 320 ms
            last_ms = (last_n.end_sec - last_n.start_sec) * 1000.0
            end_gap_ms = (p1[j].start_sec - last_n.end_sec) * 1000.0 if j < len(p1) else 800.0
            if syl >= 3 and end_gap_ms >= 500.0 and last_ms < 320.0:
                min_enunc_ms = max(min_enunc_ms, total_ms + (320.0 - last_ms))
            if total_ms < min_enunc_ms:
                # 4a. Expand last note into trailing open silence if available
                if j < len(p1):
                    nxt = p1[j]
                    gap_ms = (nxt.start_sec - last_n.end_sec) * 1000.0
                    gap_ticks = nxt.position_tick - (last_n.position_tick + last_n.duration_tick)
                else:
                    gap_ms = 600.0
                    gap_ticks = time_axis.ms_to_ticks(600.0, at_tick=last_n.position_tick)
                if gap_ms >= 120.0 and gap_ticks > 0:
                    need_ms = min_enunc_ms - total_ms
                    avail_ms = max(0.0, gap_ms - 60.0)
                    add_ms = min(need_ms, avail_ms)
                    if add_ms >= 15.0:
                        add_ticks = time_axis.ms_to_ticks(add_ms, at_tick=last_n.position_tick)
                        safe_margin = time_axis.ms_to_ticks(60.0, at_tick=last_n.position_tick)
                        add_ticks = min(add_ticks, max(0, gap_ticks - safe_margin))
                        if add_ticks > 0:
                            last_n.duration_tick += add_ticks
                            last_n.end_sec += add_ms / 1000.0
                            total_ms += add_ms

                # 4b. If still pinched (< 130 ms/syl) and preceded by a bloated 1-syl function word, borrow tail
                if total_ms < min(420.0, 130.0 * syl) and i > 0:
                    prev = p1[i - 1]
                    prev_syl = word_syllables.get(prev.word_index, 1)
                    prev_ms = (prev.end_sec - prev.start_sec) * 1000.0
                    gap_prev_ms = (first_n.start_sec - prev.end_sec) * 1000.0
                    if (
                        prev.word_index >= 0
                        and prev_syl == 1
                        and prev.lyric.lower() in _SHORT_FUNC_WORDS
                        and prev_ms >= 360.0
                        and -15.0 <= gap_prev_ms <= 40.0
                    ):
                        borrow_ms = min(120.0, min_enunc_ms - total_ms, prev_ms - 220.0)
                        if borrow_ms >= 20.0:
                            borrow_ticks = time_axis.ms_to_ticks(borrow_ms, at_tick=prev.position_tick)
                            min_prev_ticks = time_axis.ms_to_ticks(220.0, at_tick=prev.position_tick)
                            if prev.duration_tick - borrow_ticks >= min_prev_ticks and borrow_ticks > 0:
                                prev.duration_tick -= borrow_ticks
                                prev.end_sec = max(prev.start_sec + 0.22, prev.end_sec - borrow_ms / 1000.0)
                                first_n.position_tick = prev.position_tick + prev.duration_tick
                                first_n.duration_tick += borrow_ticks
                                first_n.start_sec = prev.end_sec
        i = j

    # Pass 5 (v3.3.0): CTC Pre-Breath Contraction Drift Rescue
    # When an ultra-low-confidence (< 0.02) 1-syllable leading function/contraction word
    # (e.g., "i'm", "i'll", "the", "a") gets stuck onto the same-pitch sustain tail ('+~')
    # of the previous phrase with a >= 450 ms breath gap before its own phrase, return the
    # sustain tail to the previous word and relocate the drifted word right before its phrase.
    _PHRASE_LEAD_CONTRACTIONS = {
        "i'm", "i'll", "i've", "we're", "you're", "it's", "that's", "she's", "he's",
    }
    _PHRASE_LEAD_ARTICLES = {"i", "the", "a", "and", "but"}
    for i in range(1, len(p1) - 1):
        prev = p1[i - 1]
        cur = p1[i]
        nxt = p1[i + 1]
        if (
            cur.word_index < 0
            or cur.lyric in ("+", "+~")
            or prev.word_index < 0
            or prev.word_index == cur.word_index
            or nxt.word_index < 0
            or nxt.word_index == cur.word_index
        ):
            continue
        cur_syl = word_syllables.get(cur.word_index, 1)
        cur_ms = (cur.end_sec - cur.start_sec) * 1000.0
        gap_prev_ms = (cur.start_sec - prev.end_sec) * 1000.0
        gap_nxt_ms = (nxt.start_sec - cur.end_sec) * 1000.0
        low_tok = cur.lyric.lower()
        is_contraction_drift = (
            low_tok in _PHRASE_LEAD_CONTRACTIONS
            and cur.confidence < 0.35
            and prev.lyric in ("+", "+~")
            and cur_ms >= 120.0
            and gap_nxt_ms >= 500.0
        )
        is_article_drift = (
            low_tok in _PHRASE_LEAD_ARTICLES
            and cur.confidence < 0.02
            and prev.lyric == "+~"
            and cur_ms >= 280.0
            and gap_nxt_ms >= 450.0
        )
        if (
            cur_syl == 1
            and cur.tone == prev.tone
            and -15.0 <= gap_prev_ms <= 45.0
            and (is_contraction_drift or is_article_drift)
        ):
            # Return the stolen sustain tail to prev
            orig_end_tick = cur.position_tick + cur.duration_tick
            prev.duration_tick = orig_end_tick - prev.position_tick
            prev.end_sec = max(prev.end_sec, cur.end_sec)
            # Relocate cur right before nxt (leaving breath gap after prev)
            target_dur_ms = min(180.0, max(120.0, gap_nxt_ms * 0.30))
            target_dur_ticks = max(
                _effective_min_ticks(time_axis, nxt.position_tick, cfg),
                time_axis.ms_to_ticks(target_dur_ms, at_tick=nxt.position_tick),
            )
            new_pos_tick = max(orig_end_tick + time_axis.ms_to_ticks(120.0, at_tick=orig_end_tick), nxt.position_tick - target_dur_ticks)
            if new_pos_tick < nxt.position_tick:
                cur.position_tick = new_pos_tick
                cur.duration_tick = nxt.position_tick - new_pos_tick
                cur.end_sec = nxt.start_sec
                cur.start_sec = max(prev.end_sec + 0.12, nxt.start_sec - (target_dur_ms / 1000.0))
                cur.tone = nxt.tone

    # Pass 6 (v3.3.4): Collapse rapid monotone multi-syllable '+' chains on a single pitch
    # When a 3+ syllable word has 3 consecutive notes all on the EXACT same pitch with short
    # onset pieces (<= 175 ms each, total <= 700 ms), SynthV sounds choppy/spoken; merging into
    # one smooth note lets SynthV's native English syllable timing sing it naturally.
    p6: List[AlignedNote] = []
    i = 0
    while i < len(p1):
        cur = p1[i]
        if cur.word_index >= 0 and cur.word_index not in phoneme_aligned_words and cur.lyric not in ("+", "+~"):
            j = i + 1
            while j < len(p1) and p1[j].word_index == cur.word_index:
                j += 1
            grp = p1[i:j]
            if (
                len(grp) >= 3
                and all(n.tone == grp[0].tone for n in grp)
                and all(n.lyric == "+" for n in grp[1:])
            ):
                tot_ms = (grp[-1].end_sec - grp[0].start_sec) * 1000.0
                if tot_ms <= 700.0 and all((n.end_sec - n.start_sec) * 1000.0 <= 175.0 for n in grp[:-1]):
                    end_tick = grp[-1].position_tick + grp[-1].duration_tick
                    grp[0].duration_tick = end_tick - grp[0].position_tick
                    grp[0].end_sec = grp[-1].end_sec
                    p6.append(grp[0])
                    i = j
                    continue
        p6.append(cur)
        i += 1
    return p6


def _bridge_legato_gaps(
    notes: List[AlignedNote],
    time_axis: TimeAxis,
    cfg: PipelineConfig,
) -> List[AlignedNote]:
    """Close tiny intra-phrase consonant gaps for smooth legato and pad ultra-short words."""
    if len(notes) < 2:
        return notes

    max_bridge_ms = max(0.0, float(cfg.legato_bridge_max_ms))
    short_max_ms = max(0.0, float(cfg.short_note_spike_max_ms))
    min_pad_ms = max(0.0, float(cfg.short_word_min_pad_ms))

    for i in range(len(notes) - 1):
        cur = notes[i]
        nxt = notes[i + 1]
        if cur.word_index < 0 or nxt.word_index < 0:
            continue

        cur_end = cur.position_tick + cur.duration_tick
        gap_ticks = nxt.position_tick - cur_end
        if gap_ticks <= 0:
            continue

        max_bridge_ticks = (
            time_axis.ms_to_ticks(max_bridge_ms, at_tick=cur.position_tick)
            if max_bridge_ms > 0.0
            else 0
        )

        # Case 1: Tiny intra-phrase consonant gap (<= 160 ms) -> bridge full legato
        if max_bridge_ticks > 0 and gap_ticks <= max_bridge_ticks:
            cur.duration_tick = nxt.position_tick - cur.position_tick
            cur.end_sec = max(cur.end_sec, nxt.start_sec)
            continue

        # Case 2: Ultra-short real word (< 95 ms) followed by a longer rest -> pad to ~110 ms
        # so OpenUTAU has enough vowel length to pronounce it cleanly without swallowing it
        if min_pad_ms > 0.0 and cur.lyric not in ("+", "+~"):
            short_max_ticks = time_axis.ms_to_ticks(short_max_ms, at_tick=cur.position_tick)
            target_pad_ticks = time_axis.ms_to_ticks(min_pad_ms, at_tick=cur.position_tick)
            if cur.duration_tick < short_max_ticks and cur.duration_tick < target_pad_ticks:
                extra = min(gap_ticks, target_pad_ticks - cur.duration_tick)
                if extra > 0:
                    cur.duration_tick += extra
                    if gap_ticks > 0:
                        frac = extra / float(gap_ticks)
                        cur.end_sec = cur.end_sec + frac * max(0.0, nxt.start_sec - cur.end_sec)

    return notes


def _estimate_phoneme_density_floor_ms(word: str, syl: int) -> Tuple[float, float]:
    """v3.8.9p: Estimate minimum articulation duration (thresh_ms, target_ms) from phoneme/consonant load.

    SynthV needs more time to articulate multi-consonant words ('friends', 'change', 'cry',
    'treat', 'loved', 'there's') than open 1-phoneme vowels ('a', 'i', 'oh').
    """
    clean = re.sub(r"[^a-z]", "", (word or "").lower())
    syl_n = max(1, int(syl or 1))
    if not clean:
        return (105.0, 125.0)
    # Count rough phoneme units: collapse common digraphs so 'sh'/'th'/'ch'/'ng'/'oo'/'ee' count as 1
    collapsed = re.sub(r"(ch|sh|th|ph|wh|ng|ck|gh|qu|ee|oo|ea|ai|ay|oa|ou|ow|ie|igh)", "X", clean)
    # Remove silent trailing 'e' on 1-syl words like 'change', 'love', 'like', 'make'
    if syl_n == 1 and len(collapsed) >= 3 and collapsed.endswith("e") and collapsed[-2] not in "aeiouyX":
        collapsed = collapsed[:-1]
    n_units = max(1, len(collapsed))
    # Count consonant letters/digraphs (onset/coda articulation load)
    n_cons = sum(1 for ch in collapsed if ch not in "aeiouy")
    if syl_n == 1:
        if n_units <= 2 and n_cons <= 1:
            # 'a', 'i', 'to', 'be', 'do', 'so', 'no', 'me', 'we', 'my', 'oh'
            return (110.0, 130.0)
        if n_units <= 3 and n_cons <= 2:
            # 'the', 'you', 'and', 'get', 'can', 'for', 'now', 'say', 'was', 'but'
            return (125.0, 145.0)
        if n_cons >= 4 or n_units >= 5:
            # 'friends', 'change', 'there's', 'things', 'stand', 'wrong', 'loved', 'treat'
            return (160.0, 185.0)
        # 3-consonant / cluster monosyllables: 'cry', 'shut', 'felt', 'club', 'need', 'love', 'don't'
        return (145.0, 170.0)
    elif syl_n == 2:
        base_th = 175.0 + min(35.0, max(0, n_cons - 3) * 8.0)
        return (base_th, base_th + 25.0)
    else:
        base_th = 80.0 * syl_n + min(40.0, max(0, n_cons - syl_n) * 6.0)
        return (base_th, base_th + 30.0)


def _post_mapping_stage3b_cleanup(
    notes: List[AlignedNote],
    word_syllables: Dict[int, int],
    fallback_word_indices: set,
    time_axis: TimeAxis,
    cfg: PipelineConfig,
    word_line_indices: Optional[Dict[int, int]] = None,
    word_texts: Optional[Dict[int, str]] = None,
) -> List[AlignedNote]:
    """v3.8.9p GIGA Stage 3B Post-Mapping Suite:
      Pass 1:  Normalize misplaced '+~' ('-') before '+' inside multi-syllable words.
      Pass 2:  Trim/re-pitch trailing '+~' pitch-bleed tails (|jump|>=3st matching next word).
      Pass 2B: Scrub isolated mid-note harmonic/octave spikes inside held '+~' ties (e.g. +7st/±12st).
      Pass 3:  Fix fallback-note pitch direction after rests, clamp to local median, and expand choked stubs.
      Pass 4:  Bidirectional function-word overstretch cap (leading AND trailing steals on monotone runs).
      Pass 5:  Phoneme-density-aware bidirectional elastic rebalancer (3 sweeps, silence + neighbor surplus).
      Pass 5B: Intra-word crushed-syllable equalizer (balances <100ms '+' syllables inside long words).
    """
    if not notes:
        return notes

    def _sync_note_times(n: AlignedNote) -> None:
        n.start_sec = float(time_axis.tick_to_sec(n.position_tick))
        n.end_sec = float(time_axis.tick_to_sec(n.position_tick + n.duration_tick))

    def _group_words(note_list: List[AlignedNote]) -> List[List[AlignedNote]]:
        groups: List[List[AlignedNote]] = []
        for n in note_list:
            if n.word_index >= 0 and n.lyric in ("+", "+~") and groups and groups[-1][0].word_index == n.word_index:
                groups[-1].append(n)
            else:
                groups.append([n])
        return groups

    groups = _group_words(list(notes))

    # --- Pass 0 (v3.9.8): Sub-80ms trailing '+' stub absorption ---
    # Prevents vocal hiccups like "empty" (52ms '+' @ 68) or "nightly" (100ms -> 80ms) on fast tracks.
    for grp in groups:
        if grp[0].word_index < 0 or len(grp) < 2:
            continue
        if grp[-1].lyric == "+":
            tail_ms = (grp[-1].end_sec - grp[-1].start_sec) * 1000.0
            if tail_ms < 80.0 and abs(grp[-1].tone - grp[-2].tone) <= 6:
                end_t = grp[-1].position_tick + grp[-1].duration_tick
                grp[-2].duration_tick = max(grp[-2].duration_tick, end_t - grp[-2].position_tick)
                _sync_note_times(grp[-2])
                grp.pop()

    # --- Pass 1: Normalize misplaced '+~' before '+' (skip >=6-note multi-phrase swallows) ---
    for grp in groups:
        if grp[0].word_index < 0 or len(grp) < 2 or len(grp) >= 6:
            continue
        while len(grp) >= 2 and grp[1].lyric == "+~" and ((grp[0].end_sec - grp[0].start_sec) * 1000.0) < 85.0:
            g0, g1 = grp[0], grp[1]
            new_end_t = max(g0.position_tick + g0.duration_tick, g1.position_tick + g1.duration_tick)
            g0.duration_tick = new_end_t - g0.position_tick
            g0.tone = g1.tone
            _sync_note_times(g0)
            grp.pop(1)
        toks = [n.lyric for n in grp]
        if "+~" in toks[1:] and "+" in toks[1:]:
            first_slur = next(k for k in range(1, len(toks)) if toks[k] == "+~")
            last_plus = max(k for k in range(1, len(toks)) if toks[k] == "+")
            if first_slur < last_plus:
                n_plus = sum(1 for t in toks[1:] if t == "+")
                exp_syl = max(1, word_syllables.get(grp[0].word_index, 1))
                target_plus = min(len(grp) - 1, max(n_plus, exp_syl - 1))
                for k in range(1, len(grp)):
                    grp[k].lyric = "+" if k <= target_plus else "+~"

    # --- Pass 1B (v3.9.5): Post-normalization ratio-crushed onset rebalance ---
    # Catches slow legato words whose syllable 2 was normalized from '+~' -> '+' in Pass 1
    # (e.g. "comfort" 161ms@61 + 559ms@65 + ties totaling 3116ms -> expands "com-" to ~360ms).
    for grp in groups:
        if grp[0].word_index < 0 or len(grp) < 2 or grp[1].lyric != "+":
            continue
        g0, g1 = grp[0], grp[1]
        g0_ms = (g0.end_sec - g0.start_sec) * 1000.0
        g1_ms = (g1.end_sec - g1.start_sec) * 1000.0
        w_tot_ms = (grp[-1].end_sec - g0.start_sec) * 1000.0
        syl2_end_s = g1.end_sec
        for k_t in range(2, len(grp)):
            if grp[k_t].lyric == "+~":
                syl2_end_s = grp[k_t].end_sec
            else:
                break
        syl2_tied_ms = (syl2_end_s - g1.start_sec) * 1000.0
        if (
            g0_ms < 210.0
            and w_tot_ms >= 600.0
            and (g0_ms / max(1.0, w_tot_ms)) < 0.16
            and syl2_tied_ms >= 3.0 * max(1.0, g0_ms)
            and g1_ms >= 180.0
            and abs((g1.start_sec - g0.end_sec) * 1000.0) <= 25.0
        ):
            has_ties = syl2_tied_ms > g1_ms + 200.0
            min_g1_keep = 115.0 if has_ties else 200.0
            max_borrow = max(0.0, g1_ms - min_g1_keep)
            pair_ms = (g1.end_sec - g0.start_sec) * 1000.0
            tgt_base = max(pair_ms * 0.38, w_tot_ms * 0.22) if has_ties else (pair_ms * 0.38)
            tgt_g0_ms = min(g0_ms + max_borrow, min(390.0, max(260.0, tgt_base)))
            add_ms = tgt_g0_ms - g0_ms
            if add_ms >= 20.0:
                tk_add = time_axis.ms_to_ticks(add_ms, at_tick=g0.position_tick)
                tk_add = min(tk_add, max(0, g1.duration_tick - 30))
                if tk_add > 0:
                    g0.duration_tick += tk_add
                    _sync_note_times(g0)
                    g1.position_tick += tk_add
                    g1.duration_tick -= tk_add
                    _sync_note_times(g1)

    # --- Pass 2: Trailing pitch-bleed tail trimmer (|jump|>=3st matching next word's pitch) ---
    for i in range(len(groups) - 1):
        grp = groups[i]
        nxt_grp = groups[i + 1]
        if grp[0].word_index < 0 or nxt_grp[0].word_index < 0 or len(grp) < 2:
            continue
        tail = grp[-1]
        prev = grp[-2]
        nxt0 = nxt_grp[0]
        if tail.lyric != "+~":
            continue
        tail_ms = (tail.end_sec - tail.start_sec) * 1000.0
        gap_ms = (nxt0.start_sec - tail.end_sec) * 1000.0
        if (
            abs(tail.tone - prev.tone) >= 3
            and abs(tail.tone - nxt0.tone) <= 1
            and -5.0 <= gap_ms <= 200.0
            and tail_ms <= 550.0
        ):
            nxt_dur_ms = (nxt_grp[-1].end_sec - nxt0.start_sec) * 1000.0
            if tail_ms <= 260.0 and nxt_dur_ms < 160.0 and gap_ms <= 20.0:
                end_nxt = nxt0.position_tick + nxt0.duration_tick
                nxt0.position_tick = tail.position_tick
                nxt0.duration_tick = max(15, end_nxt - nxt0.position_tick)
                _sync_note_times(nxt0)
                grp.pop()
            else:
                end_tail = tail.position_tick + tail.duration_tick
                prev.duration_tick = max(prev.duration_tick, end_tail - prev.position_tick)
                _sync_note_times(prev)
                grp.pop()

    # --- Pass 2B: Mid-note harmonic/octave spike scrubber inside held '+~' ties ---
    # Fixes brief +5..+14st harmonic/reverb glitches like 'long' [61, 62, 69(120ms), 61].
    for grp in groups:
        if grp[0].word_index < 0 or len(grp) < 3 or len(grp) >= 8:
            continue
        k = 1
        while k < len(grp) - 1:
            cur_n = grp[k]
            prev_n = grp[k - 1]
            next_n = grp[k + 1]
            cur_ms = (cur_n.end_sec - cur_n.start_sec) * 1000.0
            if (
                cur_n.lyric == "+~"
                and cur_ms <= 260.0
                and abs(cur_n.tone - prev_n.tone) >= 5
                and abs(cur_n.tone - next_n.tone) >= 5
                and abs(prev_n.tone - next_n.tone) <= 2
            ):
                # Merge the harmonic spike cleanly into prev_n
                prev_n.duration_tick = max(
                    prev_n.duration_tick,
                    (cur_n.position_tick + cur_n.duration_tick) - prev_n.position_tick,
                )
                _sync_note_times(prev_n)
                grp.pop(k)
                continue
            k += 1

    # --- Pass 2C (v3.9.6): Sub-harmonic / backing-harmony pitch-drop guard ---
    # 1. Intra-word onset drop: e.g. "time" 61->68, "second" 63->71
    for grp in groups:
        if grp[0].word_index < 0 or len(grp) < 2:
            continue
        if (grp[1].tone - grp[0].tone) >= 5 and ((grp[0].end_sec - grp[0].start_sec) * 1000.0) <= 450.0:
            grp[0].tone = grp[1].tone
    # 2. Unstressed mid-word trough: e.g. "looking" 68 -> 63 -> "for" 68
    for i in range(len(groups) - 1):
        grp = groups[i]
        if grp[0].word_index < 0 or len(grp) < 2:
            continue
        nxt_grp = groups[i + 1]
        if nxt_grp[0].word_index < 0:
            continue
        same_ln_nxt = (
            word_line_indices is None
            or word_line_indices.get(grp[0].word_index, -1) == word_line_indices.get(nxt_grp[0].word_index, -2)
        )
        if same_ln_nxt and ((nxt_grp[0].start_sec - grp[-1].end_sec) * 1000.0) <= 120.0:
            if (
                grp[-1].lyric == "+"
                and (grp[0].tone - grp[-1].tone) >= 5
                and (nxt_grp[0].tone - grp[-1].tone) >= 5
                and abs(grp[0].tone - nxt_grp[0].tone) <= 2
            ):
                grp[-1].tone = grp[0].tone
    # 3. Phrase-aware pickup pitch-drop clamp: 1-2 short pickup words sitting >= 6st below their same-line anchor
    #    (e.g. "the day" 59,59 -> "turns" 68; "a cheap" 63,63 -> "facade" 71; "there's" 61 -> "nothing" 68)
    for i in range(len(groups) - 1):
        grp = groups[i]
        nxt_grp = groups[i + 1]
        if grp[0].word_index < 0 or nxt_grp[0].word_index < 0:
            continue
        wi = grp[0].word_index
        nwi = nxt_grp[0].word_index
        same_ln = (
            word_line_indices is None
            or word_line_indices.get(wi, -1) == word_line_indices.get(nwi, -2)
        )
        gap_nxt_ms = (nxt_grp[0].start_sec - grp[-1].end_sec) * 1000.0
        dur_ms = (grp[-1].end_sec - grp[0].start_sec) * 1000.0
        if same_ln and gap_nxt_ms <= 150.0 and dur_ms <= 520.0 and (nxt_grp[0].tone - grp[0].tone) >= 6:
            # Confirm it's a phrase pickup (first word on line, or preceded by a rest >= 250ms, or preceded by another dipped pickup)
            prev_is_boundary = (
                i == 0
                or ((grp[0].start_sec - groups[i - 1][-1].end_sec) * 1000.0) >= 250.0
                or (
                    word_line_indices is not None
                    and word_line_indices.get(wi, -1) != word_line_indices.get(groups[i - 1][0].word_index, -2)
                )
            )
            prev_is_same_dipped_pickup = (
                i > 0
                and abs(groups[i - 1][0].tone - grp[0].tone) <= 1
                and ((groups[i - 1][-1].end_sec - groups[i - 1][0].start_sec) * 1000.0) <= 320.0
                and (
                    i - 1 == 0
                    or ((groups[i - 1][0].start_sec - groups[i - 2][-1].end_sec) * 1000.0) >= 250.0
                    or (
                        word_line_indices is not None
                        and word_line_indices.get(groups[i - 1][0].word_index, -1) != word_line_indices.get(groups[i - 2][0].word_index, -2)
                    )
                )
            )
            if prev_is_boundary or prev_is_same_dipped_pickup:
                anchor_t = nxt_grp[0].tone
                for n in grp:
                    n.tone = anchor_t
                if prev_is_same_dipped_pickup:
                    for n in groups[i - 1]:
                        n.tone = anchor_t

    # --- Pass 2D (v3.9.8): Pitch-outlier & octave-fold guard on non-melismatic notes ---
    # Catches sharp spikes/dips (e.g. "it" p=77 above "then" p=70, "toll" p=74 above tie p=70,
    # "aside" '+' p=61, "you" p=61 before "lied" p=68, "it"/"up" p=58) while leaving melismas intact.
    for i, grp in enumerate(groups):
        if grp[0].word_index < 0:
            continue
        prev_t = groups[i - 1][-1].tone if i > 0 else None
        next_t = groups[i + 1][0].tone if (i + 1) < len(groups) else None
        nbrs = [t for t in (prev_t, next_t) if t is not None]
        if not nbrs:
            continue
        med_nbr = float(np.median(nbrs))
        for k, n in enumerate(grp):
            dur_ms_n = (n.end_sec - n.start_sec) * 1000.0
            diff_med = n.tone - med_nbr
            # Octave-fold check (11-13 semitones off)
            if abs(abs(diff_med) - 12.0) <= 1.0 and dur_ms_n <= 600.0:
                n.tone = int(round(med_nbr))
                continue
            # Sharp upward spike on short/non-melismatic word or tie (>= +6st, <= 520ms)
            if diff_med >= 6.0 and dur_ms_n <= 520.0 and (len(grp) <= 2 or n.lyric in ("+", "+~")):
                n.tone = int(round(med_nbr))
                continue
            # Sharp downward drop on short pickup/tie (<= -6st, <= 520ms)
            if diff_med <= -6.0 and dur_ms_n <= 520.0 and (len(grp) <= 2 or n.lyric in ("+", "+~")):
                # Only clamp if neighbor is on same line (when line map is available)
                same_ln_check = True
                if word_line_indices is not None:
                    wi_n = grp[0].word_index
                    if i > 0 and word_line_indices.get(groups[i - 1][0].word_index, -1) == word_line_indices.get(wi_n, -2):
                        same_ln_check = True
                    elif (i + 1) < len(groups) and word_line_indices.get(groups[i + 1][0].word_index, -1) == word_line_indices.get(wi_n, -2):
                        same_ln_check = True
                    else:
                        same_ln_check = False
                if same_ln_check:
                    n.tone = int(round(med_nbr))

    # --- Pass 3: Phrase-aware fallback-note pitch direction fix, right-anchoring & choked post-rest rescue ---
    _FALLBACK_FUNC_WORDS = frozenset({"a", "an", "the", "i", "i'm", "with", "in", "to", "of", "on", "for", "and", "but", "or"})
    if fallback_word_indices:
        for i, grp in enumerate(groups):
            wi = grp[0].word_index
            if wi < 0 or wi not in fallback_word_indices:
                continue
            gap_prev_ms = ((grp[0].start_sec - groups[i - 1][-1].end_sec) * 1000.0) if i > 0 else 9999.0
            gap_next_ms = ((groups[i + 1][0].start_sec - grp[-1].end_sec) * 1000.0) if (i + 1) < len(groups) else 9999.0
            prev_tone = groups[i - 1][-1].tone if i > 0 else None
            next_tone = groups[i + 1][0].tone if (i + 1) < len(groups) else None
            same_line_next = (
                (i + 1) < len(groups)
                and (
                    word_line_indices is None
                    or word_line_indices.get(wi, -1) == word_line_indices.get(groups[i + 1][0].word_index, -2)
                )
            )
            # Phrase-aware pitch inheritance: ONLY inherit next_tone when next word is on the SAME lyric line and within 350ms
            if (
                next_tone is not None
                and same_line_next
                and gap_next_ms <= 350.0
                and (prev_tone is None or (gap_prev_ms > 200.0 and gap_prev_ms > 2.0 * max(1.0, gap_next_ms)))
            ):
                for n in grp:
                    n.tone = next_tone
                # v3.9.6: Right-anchor short function-word fallback pickups flush against next word (eliminates "AYY ... street")
                if len(grp) == 1 and grp[0].lyric.strip().lower() in _FALLBACK_FUNC_WORDS:
                    cur_ms_fb = (grp[0].end_sec - grp[0].start_sec) * 1000.0
                    if gap_next_ms >= 35.0 or cur_ms_fb > 210.0:
                        tgt_dur_ms = min(180.0, max(120.0, cur_ms_fb))
                        nxt_start_tick = groups[i + 1][0].position_tick
                        tgt_ticks = max(30, time_axis.ms_to_ticks(tgt_dur_ms, at_tick=nxt_start_tick))
                        new_start_tick = nxt_start_tick - tgt_ticks
                        if i > 0:
                            min_start_tick = groups[i - 1][-1].position_tick + groups[i - 1][-1].duration_tick + 20
                            new_start_tick = max(new_start_tick, min_start_tick)
                        if nxt_start_tick - new_start_tick >= 30:
                            grp[0].position_tick = new_start_tick
                            grp[0].duration_tick = nxt_start_tick - new_start_tick
                            _sync_note_times(grp[0])
            nbr_tones = [
                groups[k][0].tone
                for k in range(max(0, i - 4), min(len(groups), i + 5))
                if k != i and groups[k][0].word_index >= 0 and groups[k][0].word_index not in fallback_word_indices
            ]
            if len(nbr_tones) >= 2:
                loc_med = float(np.median(nbr_tones))
                if abs(grp[0].tone - loc_med) > 5.0:
                    cands = [t for t in (next_tone, prev_tone) if t is not None]
                    if cands:
                        best_t = min(cands, key=lambda t: abs(t - loc_med))
                        for n in grp:
                            n.tone = best_t
            # v3.9.1: Mid-gap fallback island rescue (e.g. non-rhotic "heir" stranded in ~1.5s rest between "and" and "of").
            # If a single-note fallback word sits isolated in a rest (gap_prev >= 450ms, gap_next >= 250ms),
            # pull it left onto the preceding phrase—carving a long trailing '+~' hold off prev if present.
            if i > 0 and len(grp) == 1 and gap_prev_ms >= 450.0 and gap_next_ms >= 250.0:
                prev_grp = groups[i - 1]
                prev_last = prev_grp[-1]
                if len(prev_grp) >= 2 and prev_last.lyric == "+~" and ((prev_last.end_sec - prev_last.start_sec) * 1000.0) >= 350.0:
                    # Hand the trailing '+~' hold directly to the stranded fallback word
                    grp[0].position_tick = prev_last.position_tick
                    grp[0].duration_tick = prev_last.duration_tick
                    grp[0].tone = prev_last.tone
                    _sync_note_times(grp[0])
                    prev_grp.pop()
                    continue
                else:
                    # Snap right after prev_grp's end so it closes the left phrase cleanly
                    prev_end_tick = prev_last.position_tick + prev_last.duration_tick
                    grp[0].position_tick = prev_end_tick
                    grp[0].tone = prev_last.tone
                    _sync_note_times(grp[0])
                    continue

            # Expand choked fallback stubs (<260ms) gently left into long silence (>600ms)
            cur_ms = (grp[-1].end_sec - grp[0].start_sec) * 1000.0
            if cur_ms < 260.0 and gap_prev_ms > 600.0:
                add_ms = min(320.0 - cur_ms, gap_prev_ms - 300.0)
                if add_ms >= 20.0:
                    tk_shift = time_axis.ms_to_ticks(add_ms, at_tick=grp[0].position_tick)
                    if i > 0:
                        min_pos = groups[i - 1][-1].position_tick + groups[i - 1][-1].duration_tick + 20
                        tk_shift = min(tk_shift, max(0, grp[0].position_tick - min_pos))
                    if tk_shift > 0:
                        grp[0].position_tick -= tk_shift
                        grp[0].duration_tick += tk_shift
                        _sync_note_times(grp[0])

    # --- Pass 4: Bidirectional post-tail-attachment function-word overstretch cap ---
    # 4A: Leading overstretched function word stealing from following crushed run ('but 880ms -> admit/that/i/was')
    i = 0
    while i < len(groups):
        grp = groups[i]
        if grp[0].word_index < 0:
            i += 1
            continue
        tok = grp[0].lyric.lower().strip("'")
        dur_ms = (grp[-1].end_sec - grp[0].start_sec) * 1000.0
        if tok in _UNSTRESSED_FUNC_WORDS and dur_ms > 380.0:
            cluster_end = i
            crushed_cnt = 0
            crushed_multi = False
            for j in range(i + 1, min(len(groups), i + 6)):
                if groups[j][0].word_index < 0:
                    break
                gap_j_ms = (groups[j][0].start_sec - groups[j - 1][-1].end_sec) * 1000.0
                if gap_j_ms > 120.0:
                    break
                dj = (groups[j][-1].end_sec - groups[j][0].start_sec) * 1000.0
                sj = max(1, word_syllables.get(groups[j][0].word_index, 1))
                th_j, _ = _estimate_phoneme_density_floor_ms(groups[j][0].lyric, sj)
                is_cr = dj < th_j
                if is_cr:
                    crushed_cnt += 1
                    if sj >= 2 and dj < 140.0:
                        crushed_multi = True
                    cluster_end = j
                elif crushed_cnt == 0 and j == i + 1 and dj < 260.0:
                    cluster_end = j
                else:
                    break

            if cluster_end > i and (crushed_cnt >= 2 or crushed_multi or (crushed_cnt >= 1 and dur_ms > 650.0)):
                new_fn_ms = min(260.0, max(180.0, dur_ms * 0.34))
                new_fn_ticks = max(20, time_axis.ms_to_ticks(new_fn_ms, at_tick=grp[0].position_tick))
                cluster_end_tick = groups[cluster_end][-1].position_tick + groups[cluster_end][-1].duration_tick
                new_fn_end_tick = grp[0].position_tick + new_fn_ticks
                avail_ticks = cluster_end_tick - new_fn_end_tick
                n_follow = cluster_end - i
                if avail_ticks >= n_follow * max(20, time_axis.ms_to_ticks(110.0, at_tick=new_fn_end_tick)):
                    core = grp[0]
                    core.duration_tick = new_fn_ticks
                    _sync_note_times(core)
                    groups[i] = [core]
                    weights = [max(1.0, float(word_syllables.get(groups[k][0].word_index, 1))) for k in range(i + 1, cluster_end + 1)]
                    tot_w = sum(weights)
                    t_cur = new_fn_end_tick
                    for w_idx_rel, k in enumerate(range(i + 1, cluster_end + 1)):
                        gk = groups[k]
                        t_nxt = cluster_end_tick if w_idx_rel == len(weights) - 1 else (t_cur + int(round(avail_ticks * (weights[w_idx_rel] / tot_w))))
                        span_t = max(20, t_nxt - t_cur)
                        syl_k = max(1, word_syllables.get(gk[0].word_index, 1))
                        base_n = gk[0]
                        if syl_k >= 2 and span_t >= syl_k * max(15, time_axis.ms_to_ticks(50.0, at_tick=t_cur)):
                            new_sub: List[AlignedNote] = []
                            st_c = t_cur
                            for s_i in range(syl_k):
                                st_e = t_nxt if s_i == syl_k - 1 else (t_cur + int(round(span_t * ((s_i + 1) / float(syl_k)))))
                                nn = AlignedNote(
                                    position_tick=st_c,
                                    duration_tick=max(15, st_e - st_c),
                                    tone=base_n.tone,
                                    lyric=base_n.lyric if s_i == 0 else "+",
                                    start_sec=0.0,
                                    end_sec=0.0,
                                    word_index=base_n.word_index,
                                    confidence=base_n.confidence,
                                )
                                _sync_note_times(nn)
                                new_sub.append(nn)
                                st_c = st_e
                            groups[k] = new_sub
                        else:
                            base_n.position_tick = t_cur
                            base_n.duration_tick = span_t
                            _sync_note_times(base_n)
                            groups[k] = [base_n]
                        t_cur = t_nxt
                    i = cluster_end + 1
                    continue

            # Runaway >1.35s single-syllable function word (e.g. 'that' 1893ms)
            if dur_ms > 1350.0:
                cap_ticks = max(20, time_axis.ms_to_ticks(520.0, at_tick=grp[0].position_tick))
                core = grp[0]
                core.duration_tick = cap_ticks
                _sync_note_times(core)
                groups[i] = [core]
        i += 1

    # 4B: Trailing overstretched function word stealing from preceding crushed monotone run
    # (e.g. 'i 120 / am 120 / the 61 / son 140 -> and 949ms' on pitch 46)
    for i in range(2, len(groups)):
        grp = groups[i]
        if grp[0].word_index < 0:
            continue
        tok = grp[0].lyric.lower().strip("'")
        dur_ms = (grp[-1].end_sec - grp[0].start_sec) * 1000.0
        if tok not in _UNSTRESSED_FUNC_WORDS or dur_ms < 620.0:
            continue
        cluster_start = i
        crushed_cnt = 0
        for j in range(i - 1, max(-1, i - 6), -1):
            if groups[j][0].word_index < 0:
                break
            gap_j_ms = (groups[j + 1][0].start_sec - groups[j][-1].end_sec) * 1000.0
            if gap_j_ms > 80.0:
                break
            if abs(groups[j][-1].tone - grp[0].tone) > 2:
                break
            dj = (groups[j][-1].end_sec - groups[j][0].start_sec) * 1000.0
            sj = max(1, word_syllables.get(groups[j][0].word_index, 1))
            th_j, _ = _estimate_phoneme_density_floor_ms(groups[j][0].lyric, sj)
            if dj < th_j + 20.0:
                crushed_cnt += 1
                cluster_start = j
            else:
                break
        if crushed_cnt >= 2 and cluster_start < i:
            new_fn_ms = min(380.0, max(260.0, dur_ms * 0.42))
            new_fn_ticks = max(20, time_axis.ms_to_ticks(new_fn_ms, at_tick=grp[0].position_tick))
            fn_end_tick = grp[-1].position_tick + grp[-1].duration_tick
            new_fn_start_tick = fn_end_tick - new_fn_ticks
            cluster_start_tick = groups[cluster_start][0].position_tick
            avail_ticks = new_fn_start_tick - cluster_start_tick
            n_prev = i - cluster_start
            if avail_ticks >= n_prev * max(20, time_axis.ms_to_ticks(130.0, at_tick=cluster_start_tick)):
                # Weight preceding words by their phoneme-density target so content words ('son') get more than 'the'
                weights = []
                for k in range(cluster_start, i):
                    sk = max(1, word_syllables.get(groups[k][0].word_index, 1))
                    _, tgt_k = _estimate_phoneme_density_floor_ms(groups[k][0].lyric, sk)
                    weights.append(tgt_k)
                tot_w = sum(weights)
                t_cur = cluster_start_tick
                for w_rel, k in enumerate(range(cluster_start, i)):
                    gk = groups[k]
                    t_nxt = new_fn_start_tick if w_rel == len(weights) - 1 else (t_cur + int(round(avail_ticks * (weights[w_rel] / tot_w))))
                    span_t = max(20, t_nxt - t_cur)
                    base_n = gk[0]
                    base_n.position_tick = t_cur
                    base_n.duration_tick = span_t
                    _sync_note_times(base_n)
                    groups[k] = [base_n]
                    t_cur = t_nxt
                core = grp[0]
                core.position_tick = new_fn_start_tick
                core.duration_tick = new_fn_ticks
                _sync_note_times(core)
                groups[i] = [core]

    # --- Pass 5: Phoneme-density-aware bidirectional elastic rebalancer (3 sweeps) ---
    for _sweep in range(3):
        for i, grp in enumerate(groups):
            if grp[0].word_index < 0:
                continue
            syl = max(1, word_syllables.get(grp[0].word_index, 1))
            thresh_ms, target_ms = _estimate_phoneme_density_floor_ms(grp[0].lyric, syl)
            cur_ms = (grp[-1].end_sec - grp[0].start_sec) * 1000.0
            if cur_ms >= thresh_ms:
                continue
            needed_ms = target_ms - cur_ms

            # 5a. Expand left into silence first if preceded by a rest >35ms
            gap_prev_ms = ((grp[0].start_sec - groups[i - 1][-1].end_sec) * 1000.0) if i > 0 else 9999.0
            if gap_prev_ms > 35.0 and needed_ms > 0.0:
                take_sil = min(needed_ms, gap_prev_ms - 25.0)
                if take_sil >= 8.0:
                    tk_shift = time_axis.ms_to_ticks(take_sil, at_tick=grp[0].position_tick)
                    if i > 0:
                        min_pos = groups[i - 1][-1].position_tick + groups[i - 1][-1].duration_tick + 10
                        tk_shift = min(tk_shift, max(0, grp[0].position_tick - min_pos))
                    if tk_shift > 0:
                        grp[0].position_tick -= tk_shift
                        grp[0].duration_tick += tk_shift
                        _sync_note_times(grp[0])
                        needed_ms = max(0.0, target_ms - (grp[-1].end_sec - grp[0].start_sec) * 1000.0)

            # 5a-right. Expand right into silence if followed by a rest >35ms
            gap_next_ms = ((groups[i + 1][0].start_sec - grp[-1].end_sec) * 1000.0) if (i + 1) < len(groups) else 9999.0
            if gap_next_ms > 35.0 and needed_ms > 5.0:
                take_sil_r = min(needed_ms, gap_next_ms - 25.0)
                if take_sil_r >= 8.0:
                    tk_ext = time_axis.ms_to_ticks(take_sil_r, at_tick=grp[-1].position_tick)
                    if (i + 1) < len(groups):
                        max_end = groups[i + 1][0].position_tick - 10
                        tk_ext = min(tk_ext, max(0, max_end - (grp[-1].position_tick + grp[-1].duration_tick)))
                    if tk_ext > 0:
                        grp[-1].duration_tick += tk_ext
                        _sync_note_times(grp[-1])
                        needed_ms = max(0.0, target_ms - (grp[-1].end_sec - grp[0].start_sec) * 1000.0)

            if needed_ms <= 5.0:
                continue

            # 5b. Borrow proportionally from left AND right touching neighbors above their own density floor
            left_surp = 0.0
            if i > 0 and groups[i - 1][0].word_index >= 0:
                gp_ms = (grp[0].start_sec - groups[i - 1][-1].end_sec) * 1000.0
                if -5.0 <= gp_ms <= 30.0:
                    l_grp = groups[i - 1]
                    l_tot = (l_grp[-1].end_sec - l_grp[0].start_sec) * 1000.0
                    l_syl = max(1, word_syllables.get(l_grp[0].word_index, 1))
                    l_floor, _ = _estimate_phoneme_density_floor_ms(l_grp[0].lyric, l_syl)
                    l_bnd = (l_grp[-1].end_sec - l_grp[-1].start_sec) * 1000.0
                    left_surp = max(0.0, min(l_tot - l_floor, l_bnd - 110.0, l_tot * 0.35))

            right_surp = 0.0
            if (i + 1) < len(groups) and groups[i + 1][0].word_index >= 0:
                gn_ms = (groups[i + 1][0].start_sec - grp[-1].end_sec) * 1000.0
                if -5.0 <= gn_ms <= 30.0:
                    r_grp = groups[i + 1]
                    r_tot = (r_grp[-1].end_sec - r_grp[0].start_sec) * 1000.0
                    r_syl = max(1, word_syllables.get(r_grp[0].word_index, 1))
                    r_floor, _ = _estimate_phoneme_density_floor_ms(r_grp[0].lyric, r_syl)
                    r_bnd = (r_grp[0].end_sec - r_grp[0].start_sec) * 1000.0
                    right_surp = max(0.0, min(r_tot - r_floor, r_bnd - 110.0, r_tot * 0.35))

            tot_surp = left_surp + right_surp
            if tot_surp < 8.0:
                continue
            borrow = min(needed_ms, tot_surp)
            take_l = borrow * (left_surp / tot_surp) if left_surp > 0.0 else 0.0
            take_r = borrow - take_l

            if take_l >= 5.0:
                tk_l = time_axis.ms_to_ticks(take_l, at_tick=grp[0].position_tick)
                l_last = groups[i - 1][-1]
                tk_l = min(tk_l, max(0, l_last.duration_tick - 20))
                if tk_l > 0:
                    l_last.duration_tick -= tk_l
                    _sync_note_times(l_last)
                    grp[0].position_tick = l_last.position_tick + l_last.duration_tick
                    grp[0].duration_tick += tk_l
                    _sync_note_times(grp[0])

            if take_r >= 5.0:
                tk_r = time_axis.ms_to_ticks(take_r, at_tick=grp[-1].position_tick)
                r_first = groups[i + 1][0]
                tk_r = min(tk_r, max(0, r_first.duration_tick - 20))
                if tk_r > 0:
                    grp[-1].duration_tick += tk_r
                    _sync_note_times(grp[-1])
                    r_first.position_tick += tk_r
                    r_first.duration_tick -= tk_r
                    _sync_note_times(r_first)

            # Split previously crushed multi-syl word if it now has enough room
            new_tot_ms = (grp[-1].end_sec - grp[0].start_sec) * 1000.0
            if syl >= 2 and len(grp) == 1 and new_tot_ms >= 65.0 * syl:
                base_n = grp[0]
                t0 = base_n.position_tick
                tot_t = base_n.duration_tick
                new_sub = []
                st_c = t0
                for s_i in range(syl):
                    st_e = (t0 + tot_t) if s_i == syl - 1 else (t0 + int(round(tot_t * ((s_i + 1) / float(syl)))))
                    nn = AlignedNote(
                        position_tick=st_c,
                        duration_tick=max(15, st_e - st_c),
                        tone=base_n.tone,
                        lyric=base_n.lyric if s_i == 0 else "+",
                        start_sec=0.0,
                        end_sec=0.0,
                        word_index=base_n.word_index,
                        confidence=base_n.confidence,
                    )
                    _sync_note_times(nn)
                    new_sub.append(nn)
                    st_c = st_e
                groups[i] = new_sub

    # --- Pass 5B: Intra-word crushed-syllable equalizer ---
    # If a multi-note word has a tiny <105ms syllable next to a >240ms syllable/tail, share up to 35ms
    for grp in groups:
        if grp[0].word_index < 0 or len(grp) < 2 or len(grp) >= 6:
            continue
        for k in range(len(grp)):
            dk = (grp[k].end_sec - grp[k].start_sec) * 1000.0
            if dk >= 105.0 or grp[k].lyric == "+~":
                continue
            need = 115.0 - dk
            # Borrow from right neighbor inside the same word if it is long (>240ms) and touching
            if k + 1 < len(grp):
                dr = (grp[k + 1].end_sec - grp[k + 1].start_sec) * 1000.0
                if dr > 240.0 and abs((grp[k + 1].start_sec - grp[k].end_sec) * 1000.0) <= 10.0:
                    take = min(need, dr - 180.0, 35.0)
                    if take >= 8.0:
                        tk = time_axis.ms_to_ticks(take, at_tick=grp[k].position_tick)
                        tk = min(tk, max(0, grp[k + 1].duration_tick - 20))
                        if tk > 0:
                            grp[k].duration_tick += tk
                            _sync_note_times(grp[k])
                            grp[k + 1].position_tick += tk
                            grp[k + 1].duration_tick -= tk
                            _sync_note_times(grp[k + 1])

    # --- Pass 3B (v3.9.7): CMU stress guard (iambic prefix cap & trochaic onset expansion) ---
    try:
        from .stage3_syntax import get_word_stress_pattern
    except Exception:
        get_word_stress_pattern = None  # type: ignore

    if get_word_stress_pattern is not None:
        _wt = word_texts or {}
        for i, grp in enumerate(groups):
            wi = grp[0].word_index
            if wi < 0 or len(grp) < 2:
                continue
            pat = get_word_stress_pattern(_wt.get(wi, grp[0].lyric))
            if not pat:
                continue
            # Iambic (0-1, e.g. fa-CADE): cap unstressed syllable 1 if > 240ms and longer than syllable 2
            if pat.startswith("01") and grp[1].lyric == "+":
                g0_ms = (grp[0].end_sec - grp[0].start_sec) * 1000.0
                g1_ms = (grp[1].end_sec - grp[1].start_sec) * 1000.0
                if g0_ms > 240.0 and g0_ms > g1_ms:
                    tgt_ms = max(140.0, min(220.0, g1_ms * 0.85))
                    trim_ms = g0_ms - tgt_ms
                    tk_trim = time_axis.ms_to_ticks(trim_ms, at_tick=grp[0].position_tick)
                    if tk_trim > 0 and (grp[0].duration_tick - tk_trim) >= 35:
                        grp[0].duration_tick -= tk_trim
                        _sync_note_times(grp[0])
                        grp[1].position_tick -= tk_trim
                        grp[1].duration_tick += tk_trim
                        _sync_note_times(grp[1])
            # Trochaic (1-0, e.g. NEV-er): expand stressed syllable 1 if unstressed tail is >= 2.5x longer
            elif pat.startswith("10") and grp[1].lyric == "+":
                g0_ms = (grp[0].end_sec - grp[0].start_sec) * 1000.0
                tail_ms = sum((n.end_sec - n.start_sec) * 1000.0 for n in grp[1:])
                if tail_ms >= 2.5 * max(1.0, g0_ms) and (g0_ms + tail_ms) >= 500.0:
                    tgt_ms = min(560.0, (g0_ms + tail_ms) * 0.42)
                    add_ms = tgt_ms - g0_ms
                    if add_ms >= 25.0:
                        tk_add = time_axis.ms_to_ticks(add_ms, at_tick=grp[0].position_tick)
                        tk_add = min(tk_add, max(0, grp[1].duration_tick - 45))
                        if tk_add > 0:
                            grp[0].duration_tick += tk_add
                            _sync_note_times(grp[0])
                            grp[1].position_tick += tk_add
                            grp[1].duration_tick -= tk_add
                            _sync_note_times(grp[1])

    # --- Pass 3C (v3.9.7): Cross-word pre-hold content-word borrow ---
    # When a short 1-syllable content word (e.g. "night", "day", "cheap") is < 180ms and sits
    # flush against a long (>= 600ms) following word ("turns", "facade"), borrow 65ms from nxt_grp[0].
    for i in range(len(groups) - 1):
        grp = groups[i]
        nxt_grp = groups[i + 1]
        wi = grp[0].word_index
        nwi = nxt_grp[0].word_index
        if wi < 0 or nwi < 0 or len(grp) != 1:
            continue
        same_ln = (
            word_line_indices is None
            or word_line_indices.get(wi, -1) == word_line_indices.get(nwi, -2)
        )
        if not same_ln:
            continue
        tok = grp[0].lyric.strip().lower()
        if tok in ("a", "an", "the", "i", "i'm", "in", "on", "at", "to", "of", "for", "and", "but", "or", "with"):
            continue
        cur_ms = (grp[0].end_sec - grp[0].start_sec) * 1000.0
        gap_ms = (nxt_grp[0].start_sec - grp[0].end_sec) * 1000.0
        nxt_tot_ms = (nxt_grp[-1].end_sec - nxt_grp[0].start_sec) * 1000.0
        nxt0_ms = (nxt_grp[0].end_sec - nxt_grp[0].start_sec) * 1000.0
        if cur_ms < 180.0 and -5.0 <= gap_ms <= 35.0 and nxt_tot_ms >= 600.0 and nxt0_ms >= 220.0:
            borrow_ms = min(65.0, nxt0_ms - 180.0)
            if borrow_ms >= 15.0:
                tk_b = time_axis.ms_to_ticks(borrow_ms, at_tick=nxt_grp[0].position_tick)
                if tk_b > 0 and (nxt_grp[0].duration_tick - tk_b) >= 45:
                    grp[0].duration_tick += tk_b
                    _sync_note_times(grp[0])
                    nxt_grp[0].position_tick += tk_b
                    nxt_grp[0].duration_tick -= tk_b
                    _sync_note_times(nxt_grp[0])

    # --- Pass 3D (v3.9.8): Minimum duration floor for squeezed single-note content words ---
    # Guards words inside multi-word low-confidence drift runs (e.g. "below" 160ms, "it" 129ms)
    # when an adjacent note has >= 350ms to spare.
    _FUNC_SKIP = frozenset({"a", "an", "the", "i", "in", "on", "at", "to", "of", "for", "and", "but", "or", "it", "is"})
    for i, grp in enumerate(groups):
        wi = grp[0].word_index
        if wi < 0 or len(grp) != 1:
            continue
        tok = grp[0].lyric.strip().lower()
        if tok in _FUNC_SKIP or len(tok) < 3:
            continue
        dur_ms_g = (grp[0].end_sec - grp[0].start_sec) * 1000.0
        if dur_ms_g < 190.0 and (i + 1) < len(groups):
            nxt_g = groups[i + 1]
            gap_ms_g = (nxt_g[0].start_sec - grp[0].end_sec) * 1000.0
            nxt0_ms_g = (nxt_g[0].end_sec - nxt_g[0].start_sec) * 1000.0
            if -5.0 <= gap_ms_g <= 30.0 and nxt0_ms_g >= 380.0:
                add_g = min(65.0, nxt0_ms_g - 260.0)
                if add_g >= 15.0:
                    tk_g = time_axis.ms_to_ticks(add_g, at_tick=nxt_g[0].position_tick)
                    if tk_g > 0 and (nxt_g[0].duration_tick - tk_g) >= 50:
                        grp[0].duration_tick += tk_g
                        _sync_note_times(grp[0])
                        nxt_g[0].position_tick += tk_g
                        nxt_g[0].duration_tick -= tk_g
                        _sync_note_times(nxt_g[0])

    # --- Pass 3E: Post-mapping line-start island rescue ---
    # Catches a new-line word glued to the previous line's held tail before a real breath rest
    # (e.g., "goodbyes + | i ... [rest] ... don't" or "fly | clipped ... [rest] ... wings")
    # and slides it across the rest to sit flush against its own phrase.
    if word_line_indices and len(groups) >= 3:
        island_rescued = 0
        for i in range(1, len(groups) - 1):
            g_prev = groups[i - 1]
            g_cur = groups[i]
            g_nxt = groups[i + 1]
            if len(g_cur) != 1 or g_prev[0].word_index < 0 or g_cur[0].word_index < 0 or g_nxt[0].word_index < 0:
                continue
            li_prev = word_line_indices.get(g_prev[0].word_index, -1)
            li_cur = word_line_indices.get(g_cur[0].word_index, -2)
            li_nxt = word_line_indices.get(g_nxt[0].word_index, -3)
            if li_cur == li_prev or li_cur != li_nxt:
                continue
            cur_n = g_cur[0]
            prev_tail = g_prev[-1]
            nxt_head = g_nxt[0]
            gap_prev_ms = (cur_n.start_sec - prev_tail.end_sec) * 1000.0
            gap_next_ms = (nxt_head.start_sec - cur_n.end_sec) * 1000.0
            glued_tail_steal = (gap_prev_ms <= 120.0 and gap_next_ms >= 350.0)
            stranded_island = (
                gap_next_ms >= 800.0
                and gap_prev_ms < 0.35 * gap_next_ms
                and (cur_n.word_index in fallback_word_indices or gap_prev_ms <= 350.0)
            )
            if glued_tail_steal or stranded_island:
                # 1. Only return the stolen tail to prev_tail when cur_n was actually glued to it
                if glued_tail_steal:
                    if cur_n.tone == prev_tail.tone:
                        prev_tail.duration_tick = max(
                            prev_tail.duration_tick,
                            (cur_n.position_tick + cur_n.duration_tick) - prev_tail.position_tick,
                        )
                        _sync_note_times(prev_tail)
                    else:
                        g_prev.append(
                            AlignedNote(
                                position_tick=cur_n.position_tick,
                                duration_tick=cur_n.duration_tick,
                                tone=cur_n.tone,
                                lyric="+~",
                                start_sec=cur_n.start_sec,
                                end_sec=cur_n.end_sec,
                                word_index=prev_tail.word_index,
                                confidence=prev_tail.confidence,
                            )
                        )
                # 2. Slide cur_n across the breath rest to sit flush before nxt_head
                orig_ms = max(160.0, (cur_n.end_sec - cur_n.start_sec) * 1000.0)
                place_ms = min(orig_ms, 360.0, max(160.0, gap_next_ms - 120.0))
                tk_dur = max(60, time_axis.ms_to_ticks(place_ms, at_tick=nxt_head.position_tick))
                new_pos = max(g_prev[-1].position_tick + g_prev[-1].duration_tick + 60, nxt_head.position_tick - tk_dur)
                cur_n.position_tick = new_pos
                cur_n.duration_tick = max(60, nxt_head.position_tick - new_pos)
                cur_n.tone = nxt_head.tone
                _sync_note_times(cur_n)
                island_rescued += 1
        if island_rescued > 0:
            print(f"          [Stage 3B] Post-mapping island rescue moved {island_rescued} stranded line-start word(s).")

    # --- Pass 3F: Bloated article handoff & short function-word pitch-spike clamp ---
    _ARTICLES_3F = frozenset({"a", "an", "the"})
    _FUNC_SPIKE_3F = frozenset({"a", "an", "the", "on", "in", "of", "to", "at", "by", "for", "and", "or"})
    for i in range(len(groups) - 1):
        g_cur = groups[i]
        g_nxt = groups[i + 1]
        if len(g_cur) == 1 and g_cur[0].word_index >= 0 and g_nxt[0].word_index >= 0:
            cur_n = g_cur[0]
            w_txt = cur_n.lyric.strip().lower()
            cur_ms = (cur_n.end_sec - cur_n.start_sec) * 1000.0
            gap_ms = (g_nxt[0].start_sec - cur_n.end_sec) * 1000.0
            # 3F-1: Bloated article (>= 650ms) stealing the first syllable's pitch from a following 2-syl word
            if (
                w_txt in _ARTICLES_3F
                and cur_ms >= 650.0
                and -5.0 <= gap_ms <= 35.0
                and len(g_nxt) == 2
                and g_nxt[0].tone == g_nxt[1].tone
                and g_nxt[0].tone != cur_n.tone
            ):
                cap_tk = max(60, time_axis.ms_to_ticks(200.0, at_tick=cur_n.position_tick))
                orig_cur_end = cur_n.position_tick + cur_n.duration_tick
                if orig_cur_end - (cur_n.position_tick + cap_tk) >= 120:
                    cur_n.duration_tick = cap_tk
                    _sync_note_times(cur_n)
                    # Merge g_nxt's two flat notes into syllable 2 ('+'), and give the stolen pitch to syllable 1
                    nxt_end = g_nxt[1].position_tick + g_nxt[1].duration_tick
                    stolen_pos = cur_n.position_tick + cur_n.duration_tick
                    g_nxt[1].position_tick = g_nxt[0].position_tick
                    g_nxt[1].duration_tick = max(60, nxt_end - g_nxt[0].position_tick)
                    _sync_note_times(g_nxt[1])
                    g_nxt[0].position_tick = stolen_pos
                    g_nxt[0].duration_tick = max(60, g_nxt[1].position_tick - stolen_pos)
                    g_nxt[0].tone = cur_n.tone
                    _sync_note_times(g_nxt[0])

    # 3F-2: Clamp sharp V/^ pitch spikes on short (<= 220ms) function words (e.g. bound 65 -> on 68 -> a 63)
    for i in range(1, len(groups) - 1):
        g_cur = groups[i]
        if len(g_cur) != 1 or g_cur[0].word_index < 0:
            continue
        cur_n = g_cur[0]
        if cur_n.lyric.strip().lower() not in _FUNC_SPIKE_3F:
            continue
        cur_ms = (cur_n.end_sec - cur_n.start_sec) * 1000.0
        if cur_ms > 220.0:
            continue
        p_prev = groups[i - 1][-1].tone
        p_next = groups[i + 1][0].tone
        d_prev = cur_n.tone - p_prev
        d_next = cur_n.tone - p_next
        if (d_prev >= 3 and d_next >= 4) or (d_prev <= -3 and d_next <= -4):
            cur_n.tone = p_prev

    # --- Pass 3G: Function-word continuation handoff & same-line melisma unpack ---
    _is_en_3g = str(getattr(locals().get("cfg"), "vocal_language", "en") or "en").lower().startswith("en")
    _FUNC_HANDOFF_3G = (
        frozenset({"and", "or", "but", "if", "so", "to", "in", "of", "on", "the", "a", "an", "for", "with"})
        if _is_en_3g else frozenset()
    )
    for i in range(len(groups) - 1):
        g_cur = groups[i]
        g_nxt = groups[i + 1]
        if len(g_cur) == 2 and g_cur[0].word_index >= 0 and g_nxt[0].word_index >= 0:
            w_txt = g_cur[0].lyric.strip().lower()
            if (
                w_txt in _FUNC_HANDOFF_3G
                and g_cur[1].lyric in ("-", "+~")
                and g_cur[1].tone == g_nxt[0].tone
                and g_cur[1].tone != g_cur[0].tone
            ):
                gap_ms = (g_nxt[0].start_sec - g_cur[1].end_sec) * 1000.0
                if -5.0 <= gap_ms <= 80.0:
                    stolen = g_cur.pop(1)
                    nxt_end = g_nxt[0].position_tick + g_nxt[0].duration_tick
                    g_nxt[0].position_tick = stolen.position_tick
                    g_nxt[0].duration_tick = max(60, nxt_end - stolen.position_tick)
                    _sync_note_times(g_nxt[0])

    # 3G-2: Same-line stolen-melisma unpack across long rest (>= 1.5s)
    if word_line_indices and len(groups) >= 3:
        unpacked_count = 0
        for i in range(len(groups) - 1):
            g_src = groups[i]
            if len(g_src) < 3 or g_src[0].word_index < 0:
                continue
            if not all(n.lyric in ("-", "+~") for n in g_src[1:]):
                continue
            src_li = word_line_indices.get(g_src[0].word_index, -1)
            gap_after_ms = (groups[i + 1][0].start_sec - g_src[-1].end_sec) * 1000.0
            if gap_after_ms < 1500.0:
                continue
            stranded = []
            for j in range(i + 1, min(len(groups), i + 1 + len(g_src) - 1)):
                gj = groups[j]
                if len(gj) == 1 and gj[0].word_index >= 0 and word_line_indices.get(gj[0].word_index, -2) == src_li:
                    stranded.append(gj)
                else:
                    break
            if len(stranded) >= 2:
                k = len(stranded)
                last_orig_end_sec = stranded[-1][0].end_sec
                donor_notes = g_src[1 : 1 + k]
                del g_src[1 : 1 + k]
                for gj, dn in zip(stranded, donor_notes):
                    gj[0].position_tick = dn.position_tick
                    gj[0].duration_tick = dn.duration_tick
                    gj[0].tone = dn.tone
                    _sync_note_times(gj[0])
                unpacked_count += k

                # Also pull back a complete short trailing line (1-3 words, e.g. "she sang")
                # that was glued (<= 300ms) to the displaced words across the instrumental break.
                after_idx = i + 1 + k
                if after_idx < len(groups) and groups[after_idx][0].word_index >= 0:
                    trail_gap_ms = (groups[after_idx][0].start_sec - last_orig_end_sec) * 1000.0
                    trail_li = word_line_indices.get(groups[after_idx][0].word_index, -3)
                    if -20.0 <= trail_gap_ms <= 300.0 and trail_li != src_li:
                        trail_groups = []
                        t_idx = after_idx
                        while t_idx < len(groups) and len(trail_groups) <= 3:
                            gt = groups[t_idx]
                            if gt[0].word_index >= 0 and word_line_indices.get(gt[0].word_index, -4) == trail_li:
                                trail_groups.append(gt)
                                t_idx += 1
                            else:
                                break
                        # Only pull if it's a complete standalone short line (1-3 words)
                        if 1 <= len(trail_groups) <= 3 and all(len(gt) == 1 for gt in trail_groups):
                            cursor_tk = stranded[-1][0].position_tick + stranded[-1][0].duration_tick + max(60, time_axis.ms_to_ticks(120.0, at_tick=stranded[-1][0].position_tick))
                            for gt in trail_groups:
                                dur_ms = min(650.0, max(180.0, (gt[0].end_sec - gt[0].start_sec) * 1000.0))
                                dur_tk = max(60, time_axis.ms_to_ticks(dur_ms, at_tick=cursor_tk))
                                gt[0].position_tick = cursor_tk
                                gt[0].duration_tick = dur_tk
                                _sync_note_times(gt[0])
                                cursor_tk += dur_tk
                            unpacked_count += len(trail_groups)
        if unpacked_count > 0:
            print(f"          [Stage 3B] Unpacked {unpacked_count} same-line word(s) from stolen melisma tail(s).")


    # --- Pass 3H: Multi-word line-prefix rescue & interior '+' octave-drop clamp ---
    # 3H-1: Rescue 2-3 word line-start prefixes glued to the previous line's tail before a >=1.5s rest
    # when the rest of the same lyric line sits on the other side of the break.
    if word_line_indices and len(groups) >= 4:
        prefix_rescued = 0
        i = 1
        while i < len(groups) - 2:
            g_prev = groups[i - 1]
            g_start = groups[i]
            if g_prev[0].word_index < 0 or g_start[0].word_index < 0:
                i += 1
                continue
            li_prev = word_line_indices.get(g_prev[0].word_index, -1)
            li_cur = word_line_indices.get(g_start[0].word_index, -2)
            if li_cur == li_prev:
                i += 1
                continue
            gap_prev_ms = (g_start[0].start_sec - g_prev[-1].end_sec) * 1000.0
            if gap_prev_ms > 120.0:
                i += 1
                continue

            # Collect 2-3 consecutive 1-note words on li_cur before a >=1.5s rest
            prefix = []
            j = i
            while j < len(groups) and len(prefix) < 3:
                gj = groups[j]
                if len(gj) != 1 or gj[0].word_index < 0 or word_line_indices.get(gj[0].word_index, -3) != li_cur:
                    break
                if prefix and (gj[0].start_sec - prefix[-1][0].end_sec) * 1000.0 > 250.0:
                    break
                prefix.append(gj)
                j += 1

            if len(prefix) >= 2 and j < len(groups) and groups[j][0].word_index >= 0:
                gap_after_ms = (groups[j][0].start_sec - prefix[-1][0].end_sec) * 1000.0
                if gap_after_ms >= 1500.0 and word_line_indices.get(groups[j][0].word_index, -4) == li_cur:
                    # Collect the remaining groups on li_cur after the break
                    post_groups = []
                    m = j
                    while m < len(groups) and groups[m][0].word_index >= 0 and word_line_indices.get(groups[m][0].word_index, -5) == li_cur:
                        post_groups.append(groups[m])
                        m += 1
                    # Drop synthetic fallback notes (no real GAME pitch) before redistributing
                    _fb_times = []
                    for _fl in (locals().get("flags") or []):
                        if isinstance(_fl, dict) and _fl.get("reason") == "no_pitch_note_detected_fallback_inserted":
                            _t = _fl.get("time_sec")
                            if _t is not None:
                                _fb_times.append(float(_t))
                    _raw_post = [n for g in post_groups for n in g]
                    post_notes = [
                        n for n in _raw_post
                        if not getattr(n, "is_fallback", False)
                        and not (len(_raw_post) > 1 and any(abs(n.start_sec - _ft) <= 0.08 for _ft in _fb_times))
                    ]
                    if not post_notes:
                        post_notes = _raw_post
                    all_line_groups = prefix + post_groups
                    # If dropping a fallback left 1 fewer real note than words, split the longest real note
                    if len(post_notes) == len(all_line_groups) - 1 and len(post_notes) >= 2:
                        import copy as _copy_3h
                        _li_max = max(range(len(post_notes)), key=lambda idx: post_notes[idx].duration_tick)
                        _orig = post_notes[_li_max]
                        _half = max(60, _orig.duration_tick // 2)
                        _rem = max(60, _orig.duration_tick - _half)
                        _orig.duration_tick = _half
                        _sync_note_times(_orig)
                        _dup = _copy_3h.copy(_orig)
                        _dup.position_tick = _orig.position_tick + _half
                        _dup.duration_tick = _rem
                        _sync_note_times(_dup)
                        post_notes.insert(_li_max + 1, _dup)
                    if len(post_notes) >= len(all_line_groups) and all(len(g) == 1 or all(x.lyric in ("-", "+~") for x in g[1:]) for g in post_groups):
                        # Redistribute post-break notes across the full line
                        for idx_g, gg in enumerate(all_line_groups):
                            dn = post_notes[idx_g]
                            gg[0].position_tick = dn.position_tick
                            gg[0].duration_tick = dn.duration_tick
                            gg[0].tone = dn.tone
                            _sync_note_times(gg[0])
                            if len(gg) > 1:
                                del gg[1:]
                        # Attach any leftover trailing '-' notes to the last word of the line
                        for extra_n in post_notes[len(all_line_groups):]:
                            extra_n.word_index = all_line_groups[-1][0].word_index
                            extra_n.lyric = "-"
                            all_line_groups[-1].append(extra_n)
                    else:
                        # Slide prefix flush before the first post-break word
                        anchor_tk = post_groups[0][0].position_tick
                        anchor_tone = post_groups[0][0].tone
                        step_tk = max(60, time_axis.ms_to_ticks(220.0, at_tick=anchor_tk))
                        start_tk = max(g_prev[-1].position_tick + g_prev[-1].duration_tick + 60, anchor_tk - step_tk * len(prefix))
                        for idx_p, gp in enumerate(prefix):
                            gp[0].position_tick = start_tk + idx_p * step_tk
                            gp[0].duration_tick = step_tk
                            gp[0].tone = anchor_tone
                            _sync_note_times(gp[0])
                    prefix_rescued += len(prefix)
                    i = m
                    continue
            i += 1
        if prefix_rescued > 0:
            print(f"          [Stage 3B] Multi-word prefix rescue moved {prefix_rescued} stranded word(s) across instrumental break.")

    # 3H-2: Clamp single-syllable ~1-octave downward pitch glitches on interior '+' syllables
    # (e.g., "following" dropping 65 -> 53 -> 62)
    oct_fixed = 0
    for g in groups:
        if len(g) >= 3:
            for m in range(1, len(g) - 1):
                if g[m].lyric == "+":
                    d_prev = g[m - 1].tone - g[m].tone
                    d_next = g[m + 1].tone - g[m].tone
                    if 10 <= d_prev <= 14 and 8 <= d_next <= 14:
                        g[m].tone += 12
                        oct_fixed += 1
    if oct_fixed > 0:
        print(f"          [Stage 3B] Clamped {oct_fixed} interior-syllable octave-drop glitch(es).")

    # --- Pass 4 (v3.9.6): Line-boundary breath carve ---
    # When a held phrase-ending note (>= 600ms) is glued (< 60ms gap) directly into the next lyric line
    # (e.g. "again | a night turns"), trim 100ms off the tail for a clean breath reset.
    if word_line_indices:
        for i in range(len(groups) - 1):
            g_cur = groups[i]
            g_nxt = groups[i + 1]
            wi = g_cur[0].word_index
            nwi = g_nxt[0].word_index
            if wi < 0 or nwi < 0:
                continue
            if word_line_indices.get(wi, -1) != word_line_indices.get(nwi, -2):
                tail_n = g_cur[-1]
                tail_ms = (tail_n.end_sec - tail_n.start_sec) * 1000.0
                gap_ms = (g_nxt[0].start_sec - tail_n.end_sec) * 1000.0
                if tail_ms >= 600.0 and -5.0 <= gap_ms < 60.0:
                    trim_ms = 100.0 - max(0.0, gap_ms)
                    tk_trim = time_axis.ms_to_ticks(trim_ms, at_tick=tail_n.position_tick + tail_n.duration_tick)
                    if tk_trim > 0 and (tail_n.duration_tick - tk_trim) >= 60:
                        tail_n.duration_tick -= tk_trim
                        _sync_note_times(tail_n)

    flat: List[AlignedNote] = []
    for grp in groups:
        flat.extend(grp)
    return flat
def cross_reference_lyrics_and_notes(
    raw_notes: List[RawNote],
    aligned_words: List[AlignedWord],
    time_axis: TimeAxis,
    cfg: PipelineConfig,
    pitch_track=None,
    skipped_spans: Optional[List[Tuple[float, float]]] = None,
) -> Tuple[List[AlignedNote], List[AlignmentFlag]]:
    """Cross-reference pitch notes with aligned words by timestamp overlap.

    Anti-drift design:
      - Never maps lyrics 1-to-1 by index.
      - Each note inherits the aligned word with maximum temporal overlap.
      - Multiple notes inside one word automatically receive OpenUTAU EN to JA
        syntax: first note -> word, next syllable(s) -> '+', melisma -> '+~'.
      - Optionally retains isolated unlisted ad-lib vocal islands labeled 'a'.
      - Stabilizes held vowels against brief 1-2 semitone pitch-flutter splits.
      - Guarantees strict monophonic non-overlapping tick boundaries.
    """
    aligned_words = _fix_orphan_line_start_words(aligned_words, raw_notes)
    aligned_words = _fix_orphan_line_end_words(aligned_words, raw_notes)
    from .stage3_syntax import fix_syntactic_phrase_boundaries
    aligned_words, _syntax_rescued = fix_syntactic_phrase_boundaries(aligned_words, raw_notes, cfg)
    aligned_words = _fix_function_word_overstretch(aligned_words)
    snap_ms = float(getattr(cfg, "game_boundary_snap_ms", 140.0))
    if getattr(cfg, "note_extractor", "heuristic") == "heuristic":
        snap_ms = min(snap_ms, 90.0)
    # v3.8.9n: HubertFA provides 10ms singing-trained boundaries; keep note-boundary snap tight
    # (40ms) so legacy 140ms MMS_FA snapping doesn't shove fast words late onto GAME pitch edges.
    if any(bool(aw.syllable_spans) for aw in aligned_words):
        snap_ms = min(snap_ms, 40.0)
    aligned_words = _snap_words_to_note_boundaries(
        raw_notes, aligned_words, snap_window_sec=snap_ms / 1000.0
    )
    split_notes = _split_notes_at_word_boundaries(
        raw_notes, aligned_words, min_piece_sec=cfg.min_word_split_gap_sec
    )

    # Map each note to its best-overlapping aligned word
    word_to_notes: Dict[int, List[RawNote]] = {aw.word.index: [] for aw in aligned_words}
    unmatched_notes: List[RawNote] = []

    for note in split_notes:
        best_aw = None
        best_overlap = 0.0
        for aw in aligned_words:
            overlap = min(note.end_sec, aw.end_sec) - max(note.start_sec, aw.start_sec)
            if overlap > best_overlap:
                best_overlap = overlap
                best_aw = aw
        if best_aw is not None and best_overlap > 0.0:
            word_to_notes[best_aw.word.index].append(note)
        else:
            # Allow a tiny tolerance (50 ms) for consonant onset right before vowel
            nearest_aw = None
            nearest_dist = 0.05
            note_mid = 0.5 * (note.start_sec + note.end_sec)
            for aw in aligned_words:
                dist = min(abs(note_mid - aw.start_sec), abs(note_mid - aw.end_sec))
                if dist < nearest_dist:
                    nearest_dist = dist
                    nearest_aw = aw
            if nearest_aw is not None:
                word_to_notes[nearest_aw.word.index].append(note)
            else:
                unmatched_notes.append(note)

    # v3.0.6: Recover contiguous held-vowel / pitch-glide tails that extend past a spiky CTC word_end
    # (e.g., "go" sung 34.89s-35.48s where MMS_FA ends the token at 35.00s and pitch drops on the vowel).
    # Only attaches notes before the next word starts and within 120 ms of the preceding note (no breath gap).
    if unmatched_notes and aligned_words:
        sorted_aws = sorted(aligned_words, key=lambda a: a.start_sec)
        remaining_unmatched: List[RawNote] = []
        for note in sorted(unmatched_notes, key=lambda n: n.start_sec):
            if skipped_spans:
                n_mid = 0.5 * (note.start_sec + note.end_sec)
                if any(sp0 <= n_mid <= sp1 for sp0, sp1 in skipped_spans):
                    remaining_unmatched.append(note)
                    continue
            prev_idx = -1
            for idx_a, aw in enumerate(sorted_aws):
                if aw.start_sec <= note.start_sec:
                    prev_idx = idx_a
                else:
                    break
            attached = False
            if prev_idx >= 0:
                prev_aw = sorted_aws[prev_idx]
                next_start = sorted_aws[prev_idx + 1].start_sec if (prev_idx + 1) < len(sorted_aws) else float("inf")
                if note.start_sec < next_start - 0.02 and note.end_sec <= next_start + 0.04:
                    prev_notes = word_to_notes[prev_aw.word.index]
                    prev_end = max((pn.end_sec for pn in prev_notes), default=prev_aw.end_sec)
                    gap_sec = note.start_sec - prev_end
                    # v3.3.2: Multi-syllable words with unvoiced consonant clusters (/kʃ/ in "reflection"/
                    # "affection", /pʃ/, /st/) have 120-260 ms unvoiced gaps before their held final syllable.
                    needs_more_syls = prev_aw.word.syllables >= 2 and len(prev_notes) < prev_aw.word.syllables
                    max_attach_gap = 0.28 if needs_more_syls else 0.12
                    # v3.5.2 Instrumental-Bleed Tail Guard: never chain an instrumental guitar/synth solo
                    # (e.g., 20s / 32 notes) onto a phrase-final word during a long rest before the next verse.
                    max_tail_sec = 3.5
                    max_word_notes = max(4, prev_aw.word.syllables + 4)
                    already_past_cap = (prev_end - prev_aw.end_sec) >= max_tail_sec
                    if (
                        -0.02 <= gap_sec <= max_attach_gap
                        and (not already_past_cap)
                        and len(prev_notes) < max_word_notes
                    ):
                        tail_cap_end = prev_aw.end_sec + max_tail_sec
                        if note.end_sec > tail_cap_end:
                            if tail_cap_end - note.start_sec >= 0.08:
                                trimmed = RawNote(
                                    start_sec=note.start_sec,
                                    end_sec=tail_cap_end,
                                    midi_note=note.midi_note,
                                    pitch_hz=note.pitch_hz,
                                )
                                word_to_notes[prev_aw.word.index].append(trimmed)
                                attached = True
                        else:
                            word_to_notes[prev_aw.word.index].append(note)
                            attached = True
            if not attached:
                remaining_unmatched.append(note)
        unmatched_notes = remaining_unmatched

    # v3.3.0: Pre-pass for missing-note words whose timestamp falls inside the NEXT word's note
    # (e.g., fast function word "a" swallowed by "month": "to a month" -> "to month a-a-a").
    # Split the FRONT of the next word's first note so word order stays strictly monotonic and
    # the next word keeps its sustained '+~' tails.
    for idx_w, aw in enumerate(aligned_words):
        if word_to_notes[aw.word.index]:
            continue
        if idx_w + 1 < len(aligned_words):
            next_aw = aligned_words[idx_w + 1]
            next_list = sorted(word_to_notes[next_aw.word.index], key=lambda n: n.start_sec)
            if next_list:
                n_first = next_list[0]
                n_dur = n_first.end_sec - n_first.start_sec
                # If the next word's first note starts before/at aw's window, carve the front for aw
                if n_first.start_sec <= aw.end_sec + 0.03 and n_first.start_sec <= aw.start_sec + 0.08:
                    if n_dur >= 0.12:
                        split_dur = min(0.13, max(0.055, n_dur * 0.42))
                        split_t = n_first.start_sec + split_dur
                        front_piece = RawNote(
                            start_sec=n_first.start_sec,
                            end_sec=split_t,
                            midi_note=n_first.midi_note,
                            pitch_hz=n_first.pitch_hz,
                        )
                        back_piece = RawNote(
                            start_sec=split_t,
                            end_sec=n_first.end_sec,
                            midi_note=n_first.midi_note,
                            pitch_hz=n_first.pitch_hz,
                        )
                        word_to_notes[aw.word.index] = [front_piece]
                        next_list[0] = back_piece
                        word_to_notes[next_aw.word.index] = next_list
        # v3.6.0: Symmetric tail-carve when a phrase-final or fast word is swallowed by the PREVIOUS
        # word's long note (e.g. "to" 1250 ms eating "know").
        if not word_to_notes[aw.word.index] and idx_w > 0:
            prev_aw = aligned_words[idx_w - 1]
            prev_list = sorted(word_to_notes[prev_aw.word.index], key=lambda n: n.start_sec)
            if prev_list:
                n_last = prev_list[-1]
                n_dur = n_last.end_sec - n_last.start_sec
                if n_dur >= 0.35 and (n_last.start_sec + 0.14 <= aw.start_sec <= n_last.end_sec + 0.15):
                    # Carve at least 220 ms (or 45% of n_last) for the swallowed word, keeping >= 140 ms on prev
                    carve_start = min(aw.start_sec, n_last.end_sec - min(0.32, n_dur * 0.45))
                    carve_start = max(n_last.start_sec + 0.14, carve_start)
                    if n_last.end_sec - carve_start >= 0.10:
                        head_piece = RawNote(
                            start_sec=n_last.start_sec,
                            end_sec=carve_start,
                            midi_note=n_last.midi_note,
                            pitch_hz=n_last.pitch_hz,
                        )
                        tail_piece = RawNote(
                            start_sec=carve_start,
                            end_sec=n_last.end_sec,
                            midi_note=n_last.midi_note,
                            pitch_hz=n_last.pitch_hz,
                        )
                        prev_list[-1] = head_piece
                        word_to_notes[prev_aw.word.index] = prev_list
                        word_to_notes[aw.word.index] = [tail_piece]

    aligned_notes: List[AlignedNote] = []
    flags: List[AlignmentFlag] = []
    fallback_word_indices: set[int] = set()

    for aw in aligned_words:
        notes_for_word = sorted(word_to_notes[aw.word.index], key=lambda n: n.start_sec)
        start_tick_word = time_axis.sec_to_tick(aw.start_sec)
        bar, beat = time_axis.tick_to_bar_beat(start_tick_word)

        if aw.confidence < cfg.low_confidence_threshold:
            flags.append(
                AlignmentFlag(
                    bar=bar,
                    beat=beat,
                    time_sec=round(aw.start_sec, 3),
                    word=aw.word.display,
                    confidence=round(aw.confidence, 3),
                    reason="low_alignment_confidence",
                )
            )

        if not notes_for_word:
            fallback_tone = aligned_notes[-1].tone if aligned_notes else 60
            # v3.0.4: Sample real median voiced F0 from pitch_track inside this word's window
            # before ever falling back to the previous note's stale pitch!
            if pitch_track is not None and getattr(pitch_track, "timestamps", None) is not None and pitch_track.timestamps.size > 0:
                ts_f = pitch_track.timestamps
                hz_f = pitch_track.pitch_hz
                cf_f = pitch_track.confidence
                w_mask = (
                    (ts_f >= max(0.0, aw.start_sec - 0.02))
                    & (ts_f <= aw.end_sec + 0.02)
                    & (hz_f >= cfg.fmin_hz)
                    & (hz_f <= cfg.fmax_hz)
                    & (cf_f >= max(0.25, cfg.f0_confidence_threshold * 0.6))
                )
                if np.any(w_mask):
                    med_hz = float(np.median(hz_f[w_mask]))
                    if med_hz > 0.0:
                        fallback_tone = int(round(69.0 + 12.0 * np.log2(med_hz / 440.0)))
            s_tick = time_axis.sec_to_tick(aw.start_sec)
            min_t = _effective_min_ticks(time_axis, s_tick, cfg)
            raw_e_tick = max(s_tick + min_t, time_axis.sec_to_tick(aw.end_sec))
            e_tick = min(raw_e_tick, s_tick + cfg.resolution * 2)
            aligned_notes.append(
                AlignedNote(
                    position_tick=s_tick,
                    duration_tick=e_tick - s_tick,
                    tone=fallback_tone,
                    lyric=aw.word.display,
                    start_sec=aw.start_sec,
                    end_sec=aw.end_sec,
                    word_index=aw.word.index,
                    confidence=aw.confidence,
                )
            )
            fallback_word_indices.add(aw.word.index)
            flags.append(
                AlignmentFlag(
                    bar=bar,
                    beat=beat,
                    time_sec=round(aw.start_sec, 3),
                    word=aw.word.display,
                    confidence=round(aw.confidence, 3),
                    reason="no_pitch_note_detected_fallback_inserted",
                )
            )
            continue

        use_real_syls = len(aw.syllable_spans) >= 2
        syllable_budget = max(len(aw.syllable_spans), max(1, aw.word.syllables)) if use_real_syls else max(1, aw.word.syllables)

        # v3.8.9n: Split under-split multi-syllable words at HubertFA's acoustic syllable boundaries
        # (40ms floor), and if still under-split (e.g. GAME merged 'com-pa' or 'ad-dic-ted' on one
        # pitch), subdivide the longest note so every syllable gets its own '+' note.
        if use_real_syls and len(notes_for_word) < syllable_budget:
            expanded_notes: List[RawNote] = []
            for n in notes_for_word:
                split_pts: List[float] = []
                for s_idx_sp in range(1, len(aw.syllable_spans)):
                    sp_start = aw.syllable_spans[s_idx_sp][0]
                    if (sp_start - n.start_sec) >= 0.040 and (n.end_sec - sp_start) >= 0.040:
                        if not split_pts or (sp_start - split_pts[-1]) >= 0.040:
                            split_pts.append(sp_start)
                if not split_pts:
                    expanded_notes.append(n)
                else:
                    pts = [n.start_sec] + split_pts + [n.end_sec]
                    for p_i in range(len(pts) - 1):
                        expanded_notes.append(
                            RawNote(
                                start_sec=pts[p_i],
                                end_sec=pts[p_i + 1],
                                midi_note=n.midi_note,
                                pitch_hz=n.pitch_hz,
                            )
                        )
            notes_for_word = expanded_notes

        # Guarantee multi-syllable words with enough total duration (>= 45ms/syl) aren't left
        # crammed onto fewer notes than their syllables (fixes 'company', 'addicted', 'resignation').
        while syllable_budget >= 2 and len(notes_for_word) < syllable_budget:
            longest_idx = max(range(len(notes_for_word)), key=lambda k: notes_for_word[k].end_sec - notes_for_word[k].start_sec)
            ln = notes_for_word[longest_idx]
            ln_dur = ln.end_sec - ln.start_sec
            if ln_dur < 0.090:
                break
            mid_t = ln.start_sec + 0.5 * ln_dur
            notes_for_word = (
                notes_for_word[:longest_idx]
                + [
                    RawNote(start_sec=ln.start_sec, end_sec=mid_t, midi_note=ln.midi_note, pitch_hz=ln.pitch_hz),
                    RawNote(start_sec=mid_t, end_sec=ln.end_sec, midi_note=ln.midi_note, pitch_hz=ln.pitch_hz),
                ]
                + notes_for_word[longest_idx + 1 :]
            )

        # v3.8.9o: Melisma & clipped-word flags are computed post-cleanup so report matches .svp 1:1.

        # Map each note to its true HubertFA syllable index without ever skipping syllables
        # (fixes 'together' getting 'together, +, -' instead of 'together, +, +').
        note_syl_indices: List[int] = []
        if use_real_syls:
            n_notes = len(notes_for_word)
            if n_notes <= syllable_budget:
                note_syl_indices = list(range(n_notes))
            else:
                cur_s = 0
                for idx, n in enumerate(notes_for_word):
                    if idx == 0:
                        note_syl_indices.append(0)
                        continue
                    rem_notes = n_notes - idx
                    rem_syls = (syllable_budget - 1) - cur_s
                    if rem_syls >= rem_notes:
                        # Must advance syllable on every remaining note to place all syllables
                        cur_s = min(syllable_budget - 1, cur_s + 1)
                        note_syl_indices.append(cur_s)
                        continue
                    best_s = cur_s
                    best_ov = -1.0
                    # Clamp jump to at most +1 syllable per note so no syllable is skipped
                    max_s = min(len(aw.syllable_spans) - 1, cur_s + 1)
                    for s_i in range(cur_s, max_s + 1):
                        sp0, sp1 = aw.syllable_spans[s_i]
                        ov = max(0.0, min(n.end_sec, sp1) - max(n.start_sec, sp0))
                        if ov > best_ov:
                            best_ov = ov
                            best_s = s_i
                    cur_s = best_s
                    note_syl_indices.append(cur_s)

        # v3.8.3: For 2-syllable words spanning >= 3 notes where note 0 is a tiny lead-in scoop
        # (<= 160 ms) into a longer note (>= 250 ms), hold syllable 1 via '+~' across the scoop
        # and place the 2nd syllable ('+') near the word's duration midpoint (fixes 'nightmare').
        second_syl_idx = 1
        if (not use_real_syls) and syllable_budget == 2 and len(notes_for_word) >= 3:
            d0 = notes_for_word[0].end_sec - notes_for_word[0].start_sec
            d1 = notes_for_word[1].end_sec - notes_for_word[1].start_sec
            if d0 <= 0.16 and d1 >= 0.25:
                word_start = notes_for_word[0].start_sec
                word_mid = word_start + 0.50 * (notes_for_word[-1].end_sec - word_start)
                best_k = 2
                best_dist = float("inf")
                for k_i in range(2, len(notes_for_word)):
                    dist = abs(notes_for_word[k_i].start_sec - word_mid)
                    if dist < best_dist:
                        best_dist = dist
                        best_k = k_i
                second_syl_idx = best_k

        for idx, n in enumerate(notes_for_word):
            if idx == 0:
                lyric_str = aw.word.display
            elif use_real_syls:
                lyric_str = "+" if note_syl_indices[idx] > note_syl_indices[idx - 1] else "+~"
            elif syllable_budget == 2 and second_syl_idx > 1:
                lyric_str = "+" if idx == second_syl_idx else "+~"
            elif idx < syllable_budget:
                lyric_str = "+"
            else:
                lyric_str = "+~"

            s_tick = time_axis.sec_to_tick(n.start_sec)
            min_t = _effective_min_ticks(time_axis, s_tick, cfg)
            e_tick = max(s_tick + min_t, time_axis.sec_to_tick(n.end_sec))
            aligned_notes.append(
                AlignedNote(
                    position_tick=s_tick,
                    duration_tick=e_tick - s_tick,
                    tone=n.midi_note,
                    lyric=lyric_str,
                    start_sec=n.start_sec,
                    end_sec=n.end_sec,
                    word_index=aw.word.index,
                    confidence=aw.confidence,
                )
            )

    # Optionally retain truly isolated unlisted ad-lib vocal islands (never trailing breath/reverb tails!)
    if cfg.keep_adlibs and unmatched_notes:
        iso_gap = max(0.0, float(cfg.adlib_min_isolation_sec))
        for ad in unmatched_notes:
            dur_sec = ad.end_sec - ad.start_sec
            if dur_sec < cfg.adlib_min_duration_sec:
                continue
            # Reject if within adlib_min_isolation_sec of any aligned word OR placed lyric note tail
            too_close = any(
                (ad.start_sec < aw.end_sec + iso_gap) and (ad.end_sec > aw.start_sec - iso_gap)
                for aw in aligned_words
            ) or any(
                (ad.start_sec < n.end_sec + iso_gap) and (ad.end_sec > n.start_sec - iso_gap)
                for n in aligned_notes
                if n.word_index >= 0
            )
            if too_close:
                continue
            # v3.9.0: Choose natural held vowel ("oo"/"oh"/"a") based on pitch register & duration when auto_vowel is on
            _adlib_vowel = cfg.adlib_lyric
            if getattr(cfg, "adlib_auto_vowel", True):
                if ad.midi_note >= 69 and dur_sec >= 0.45:
                    _adlib_vowel = "oo"
                elif ad.midi_note <= 55:
                    _adlib_vowel = "oh"
                else:
                    _adlib_vowel = "a"
            s_tick = time_axis.sec_to_tick(ad.start_sec)
            min_t = _effective_min_ticks(time_axis, s_tick, cfg)
            e_tick = max(s_tick + min_t, time_axis.sec_to_tick(ad.end_sec))
            bar, beat = time_axis.tick_to_bar_beat(s_tick)
            aligned_notes.append(
                AlignedNote(
                    position_tick=s_tick,
                    duration_tick=e_tick - s_tick,
                    tone=ad.midi_note,
                    lyric=_adlib_vowel,
                    start_sec=ad.start_sec,
                    end_sec=ad.end_sec,
                    word_index=-1,
                    confidence=0.5,
                )
            )
            flags.append(
                AlignmentFlag(
                    bar=bar,
                    beat=beat,
                    time_sec=round(ad.start_sec, 3),
                    word=f"[ad-lib:{_adlib_vowel}]",
                    confidence=0.5,
                    reason="unlisted_adlib_retained",
                )
            )

    # v3.3.0: Enforce strict monotonic lyric-word order so a fallback word can NEVER
    # leapfrog after the following word or hijack its sustained '+'/'+~' tails.
    lyric_notes = [n for n in aligned_notes if n.word_index >= 0]
    adlib_notes = [n for n in aligned_notes if n.word_index < 0]
    lyric_notes.sort(key=lambda x: (x.word_index, x.position_tick))
    # Ensure monotonic position_tick across strictly ordered lyric notes
    for idx_m in range(1, len(lyric_notes)):
        if lyric_notes[idx_m].position_tick < lyric_notes[idx_m - 1].position_tick:
            lyric_notes[idx_m].position_tick = lyric_notes[idx_m - 1].position_tick
            lyric_notes[idx_m].start_sec = max(lyric_notes[idx_m].start_sec, lyric_notes[idx_m - 1].start_sec)
            if lyric_notes[idx_m].end_sec < lyric_notes[idx_m].start_sec + 0.045:
                lyric_notes[idx_m].end_sec = lyric_notes[idx_m].start_sec + 0.045
    # Interleave truly isolated ad-libs chronologically without breaking word continuation groups
    if adlib_notes:
        adlib_notes.sort(key=lambda x: x.position_tick)
        merged_order: List[AlignedNote] = []
        ad_i = 0
        for ln in lyric_notes:
            if ln.lyric not in ("+", "+~"):
                while ad_i < len(adlib_notes) and adlib_notes[ad_i].position_tick < ln.position_tick:
                    merged_order.append(adlib_notes[ad_i])
                    ad_i += 1
            merged_order.append(ln)
        merged_order.extend(adlib_notes[ad_i:])
        aligned_notes = merged_order
    else:
        aligned_notes = lyric_notes
    aligned_notes = _stabilize_held_notes(aligned_notes, time_axis)

    cleaned: List[AlignedNote] = []
    for note in aligned_notes:
        if not cleaned:
            if note.lyric in ("+", "+~"):
                continue
            cleaned.append(note)
            continue
        prev = cleaned[-1]
        prev_end = prev.position_tick + prev.duration_tick

        if note.lyric == "+~" and note.tone == prev.tone and note.word_index == prev.word_index:
            max_same_gap = time_axis.ms_to_ticks(
                max(40.0, float(cfg.max_continuation_gap_ms)), at_tick=prev.position_tick
            )
            if (note.position_tick - prev_end) <= max_same_gap:
                new_end = max(prev_end, note.position_tick + note.duration_tick)
                prev.duration_tick = new_end - prev.position_tick
                prev.end_sec = max(prev.end_sec, note.end_sec)
                continue

        min_t = _effective_min_ticks(time_axis, prev.position_tick, cfg)
        if note.position_tick < prev_end:
            if note.word_index < 0 and prev.word_index >= 0:
                orig_end = note.position_tick + note.duration_tick
                if orig_end <= prev_end:
                    continue
                note.position_tick = prev_end
                note.duration_tick = max(min_t, orig_end - prev_end)
                cleaned.append(note)
                continue

            new_prev_dur = note.position_tick - prev.position_tick
            if new_prev_dur >= min_t:
                prev.duration_tick = new_prev_dur
                cleaned.append(note)
            else:
                note.position_tick = prev.position_tick + prev.duration_tick
                cleaned.append(note)
        else:
            if note.lyric in ("+", "+~") and note.position_tick > prev_end:
                gap_ticks = note.position_tick - prev_end
                # v3.3.2: Allow up to 280 ms unvoiced consonant-cluster gap for '+' (new syllable,
                # e.g. re-flec-[/kʃ/]-tion) so held final syllables are never amputated!
                limit_ms = (
                    max(280.0, float(cfg.max_continuation_gap_ms))
                    if note.lyric == "+"
                    else max(40.0, float(cfg.max_continuation_gap_ms))
                )
                max_cont_ticks = time_axis.ms_to_ticks(limit_ms, at_tick=prev.position_tick)
                if gap_ticks <= max_cont_ticks:
                    prev.duration_tick = note.position_tick - prev.position_tick
                    prev.end_sec = max(prev.end_sec, note.start_sec)
                    cleaned.append(note)
                else:
                    # Orphan continuation after a real silence is an echo or
                    # pre-onset breath before the next word — drop it instead of stretching prev!
                    continue
                continue
            cleaned.append(note)

    word_syllables = {
        aw.word.index: (len(aw.syllable_spans) if len(aw.syllable_spans) >= 2 else max(1, aw.word.syllables))
        for aw in aligned_words
    }
    phoneme_aligned_words = {aw.word.index for aw in aligned_words if len(aw.syllable_spans) >= 2}
    cleaned = _fix_sliver_and_syllable_glitches(
        cleaned, word_syllables, time_axis, cfg, phoneme_aligned_words=phoneme_aligned_words
    )

    # v3.8.6: Trim phantom instrumental/reverb tail notes on held '+~' continuations (> 1.5s)
    # using real voiced loudness & F0 confidence from pitch_track (prevents 5-20s guitar-solo bleed tails).
    if (
        cleaned
        and pitch_track is not None
        and getattr(pitch_track, "timestamps", None) is not None
        and pitch_track.timestamps.size > 0
    ):
        ts_t = pitch_track.timestamps
        cf_t = pitch_track.confidence
        db_t = pitch_track.loudness_db
        global_voiced_db = db_t[cf_t >= 0.35]
        ref_db = float(np.percentile(global_voiced_db, 85)) if global_voiced_db.size > 10 else -20.0
        tail_db_floor = ref_db - 28.0
        trimmed_cleaned: List[AlignedNote] = []
        trimmed_tails = 0
        for idx_t, n in enumerate(cleaned):
            dur_s = n.end_sec - n.start_sec
            if dur_s <= 1.50:
                trimmed_cleaned.append(n)
                continue
            mask = (ts_t >= n.start_sec) & (ts_t <= n.end_sec)
            if not np.any(mask):
                if n.lyric == "+~" and dur_s > 3.5:
                    trimmed_tails += 1
                    continue
                trimmed_cleaned.append(n)
                continue
            seg_ts = ts_t[mask]
            seg_active = (cf_t[mask] >= 0.30) & (db_t[mask] >= tail_db_floor)
            active_ratio = float(np.mean(seg_active))
            if n.lyric == "+~" and active_ratio < 0.15:
                # Almost entirely unvoiced/silent instrumental bleed -> drop phantom '+~' tail
                trimmed_tails += 1
                continue
            # Walk forward from start and stop at the first sustained unvoiced gap >= 0.45s
            last_voiced_t = n.start_sec
            unvoiced_run_start = None
            cut_t = None
            for t_val, is_act in zip(seg_ts, seg_active):
                if is_act:
                    last_voiced_t = float(t_val)
                    unvoiced_run_start = None
                else:
                    if unvoiced_run_start is None:
                        unvoiced_run_start = float(t_val)
                    elif (float(t_val) - unvoiced_run_start) >= 0.45 and (last_voiced_t - n.start_sec) >= 0.15:
                        cut_t = last_voiced_t + 0.12
                        break
            if cut_t is None and np.any(seg_active):
                last_act = float(seg_ts[seg_active][-1])
                if (n.end_sec - last_act) >= 0.45:
                    cut_t = last_act + 0.12
            if cut_t is not None and cut_t < n.end_sec - 0.25:
                new_end_s = max(n.start_sec + 0.12, min(n.end_sec, cut_t))
                new_end_tick = max(
                    n.position_tick + _effective_min_ticks(time_axis, n.position_tick, cfg),
                    time_axis.sec_to_tick(new_end_s),
                )
                n.end_sec = new_end_s
                n.duration_tick = new_end_tick - n.position_tick
                trimmed_tails += 1
            trimmed_cleaned.append(n)
        cleaned = trimmed_cleaned
        if trimmed_tails > 0:
            print(f"          [Stage 3B] Trimmed {trimmed_tails} phantom/bleed held-note tail(s).")

    # v3.8.7b: Final orphan-continuation guard — never leave a floating '+' or '+~' after a gap
    # (e.g., if a preceding long '+~' tail was trimmed or dropped), because OpenUtau.Cli's
    # DiffSingerEnglishPhonemizer rejects any unattached '+~' as an unrecognized phoneme.
    if cleaned:
        final_notes: List[AlignedNote] = []
        dropped_orphans = 0
        for n in cleaned:
            if n.lyric in ("+", "+~"):
                if not final_notes:
                    dropped_orphans += 1
                    continue
                prev_end = final_notes[-1].position_tick + final_notes[-1].duration_tick
                if n.position_tick > prev_end:
                    gap_ticks = n.position_tick - prev_end
                    max_snap = time_axis.ms_to_ticks(40.0, at_tick=final_notes[-1].position_tick)
                    if gap_ticks <= max_snap:
                        final_notes[-1].duration_tick = n.position_tick - final_notes[-1].position_tick
                        final_notes[-1].end_sec = max(final_notes[-1].end_sec, n.start_sec)
                    else:
                        dropped_orphans += 1
                        continue
            final_notes.append(n)
        if dropped_orphans > 0:
            print(f"          [Stage 3B] Dropped {dropped_orphans} orphaned continuation note(s).")
        cleaned = final_notes

    # v3.6.4: Phrase-initial acoustic attack recovery (fixes late soft vowel starts like 'I', 'our' after rests)
    if (
        cleaned
        and pitch_track is not None
        and getattr(pitch_track, "timestamps", None) is not None
        and pitch_track.timestamps.size > 0
    ):
        ts_p = pitch_track.timestamps
        hz_p = pitch_track.pitch_hz
        cf_p = pitch_track.confidence
        db_p = pitch_track.loudness_db
        for idx_c, note in enumerate(cleaned):
            if note.lyric in ("+", "+~"):
                continue
            prev_end_sec = cleaned[idx_c - 1].end_sec if idx_c > 0 else 0.0
            rest_before = note.start_sec - prev_end_sec
            if idx_c > 0 and rest_before < 0.25:
                continue
            # v3.6.5: Look back up to 380 ms with +/-6 semitone scoop tolerance for high-note phrase attacks
            max_back = min(0.38, max(0.0, rest_before - 0.06)) if idx_c > 0 else min(0.38, note.start_sec)
            if max_back < 0.03:
                continue
            win_lo = note.start_sec - max_back
            win_hi = note.start_sec
            mask = (ts_p >= win_lo) & (ts_p < win_hi)
            idxs = np.where(mask)[0]
            if idxs.size == 0:
                continue
            # Walk backward from note.start_sec while frames have real voiced pitch (allowing vocal scoop)
            earliest_t = note.start_sec
            unvoiced_run = 0
            for fi in idxs[::-1]:
                f_hz = float(hz_p[fi])
                f_cf = float(cf_p[fi])
                f_db = float(db_p[fi])
                if f_hz >= cfg.fmin_hz and f_cf >= 0.25 and f_db >= -50.0:
                    f_midi = 69.0 + 12.0 * np.log2(f_hz / 440.0)
                    if abs(f_midi - note.tone) <= 6.0:
                        earliest_t = float(ts_p[fi])
                        unvoiced_run = 0
                        continue
                unvoiced_run += 1
                if unvoiced_run >= 3:
                    break
            shift_sec = note.start_sec - earliest_t
            if shift_sec >= 0.025:
                new_tick = time_axis.sec_to_tick(earliest_t)
                if idx_c > 0:
                    min_tick = cleaned[idx_c - 1].position_tick + cleaned[idx_c - 1].duration_tick + 15
                    new_tick = max(new_tick, min_tick)
                if new_tick < note.position_tick:
                    delta_ticks = note.position_tick - new_tick
                    note.position_tick = new_tick
                    note.duration_tick += delta_ticks
                    note.start_sec = time_axis.tick_to_sec(new_tick)
    cleaned = _clamp_short_note_pitch_spikes(cleaned, cfg)
    cleaned = _bridge_legato_gaps(cleaned, time_axis, cfg)
    word_line_indices = {aw.word.index: getattr(aw.word, "line_index", 0) for aw in aligned_words}
    word_texts = {aw.word.index: (aw.word.display or aw.word.align_token or "").strip() for aw in aligned_words}
    cleaned = _post_mapping_stage3b_cleanup(
        cleaned,
        word_syllables,
        fallback_word_indices,
        time_axis,
        cfg,
        word_line_indices=word_line_indices,
        word_texts=word_texts,
    )

    # v3.8.9o: Compute melisma & clipped-word QA flags on the FINAL cleaned notes (1:1 with exported .svp)
    final_groups: Dict[int, List[AlignedNote]] = {}
    for n in cleaned:
        if n.word_index >= 0:
            final_groups.setdefault(n.word_index, []).append(n)
    for w_idx, grp in final_groups.items():
        syl_b = max(1, word_syllables.get(w_idx, 1))
        bar, beat = time_axis.tick_to_bar_beat(grp[0].position_tick)
        if len(grp) > syl_b + 2:
            flags.append(
                AlignmentFlag(
                    bar=bar,
                    beat=beat,
                    time_sec=round(grp[0].start_sec, 3),
                    word=grp[0].lyric,
                    confidence=round(grp[0].confidence, 3),
                    reason=f"heavy_melisma_or_pitch_jitter ({len(grp)} notes for ~{syl_b} syl)",
                )
            )
        w_ms = (grp[-1].end_sec - grp[0].start_sec) * 1000.0
        clip_th = 80.0 if syl_b == 1 else (70.0 * syl_b)
        if w_ms < clip_th:
            flags.append(
                AlignmentFlag(
                    bar=bar,
                    beat=beat,
                    time_sec=round(grp[0].start_sec, 3),
                    word=grp[0].lyric,
                    confidence=round(grp[0].confidence, 3),
                    reason=f"clipped_or_rushed_word ({int(round(w_ms))}ms for ~{syl_b} syl)",
                )
            )

    # v3.8.8: Lyric / backing-ad-lib pileup sanity check — flag clusters of >= 3 tightly packed,
    # low-confidence words (where forced alignment crammed inaudible backing vocals/ad-libs into
    # the start of the next real phrase) without silently deleting user lyrics.
    word_notes = [n for n in cleaned if n.lyric not in ("+", "+~")]
    pileup_clusters = 0
    wi = 0
    while wi + 2 < len(word_notes):
        run = [word_notes[wi]]
        wj = wi + 1
        while wj < len(word_notes):
            gap_ms = (word_notes[wj].start_sec - run[-1].end_sec) * 1000.0
            dur_ms = (word_notes[wj].end_sec - word_notes[wj].start_sec) * 1000.0
            if gap_ms <= 60.0 and dur_ms <= 200.0:
                run.append(word_notes[wj])
                wj += 1
            else:
                break
        if len(run) >= 3:
            durs = [(n.end_sec - n.start_sec) * 1000.0 for n in run]
            confs = [float(n.confidence) for n in run]
            cramped_cnt = sum(1 for d in durs if d <= 115.0)
            avg_dur = sum(durs) / len(durs)
            avg_conf = sum(confs) / len(confs)
            min_conf = min(confs)
            if cramped_cnt >= 2 and avg_dur <= 145.0 and min_conf < 0.12 and avg_conf < 0.25:
                bar, beat = time_axis.tick_to_bar_beat(run[0].position_tick)
                snippet = " ".join(n.lyric for n in run[:6])
                flags.append(
                    AlignmentFlag(
                        bar=bar,
                        beat=beat,
                        time_sec=round(run[0].start_sec, 3),
                        word=snippet,
                        confidence=round(avg_conf, 3),
                        reason="lyric_pileup_possible_backing_adlib (remove inaudible ad-libs from lyrics if rushed)",
                    )
                )
                pileup_clusters += 1
                wi = wj
                continue
        wi += 1
    if pileup_clusters > 0:
        print(f"          [Stage 3B] Flagged {pileup_clusters} possible lyric/ad-lib pileup cluster(s).")

    flags.sort(key=lambda f: f.time_sec)
    # --- Pass 3I: Windowed + FCPE-Guarded Soft Scale-Snapper & Coalescer (v4) ---
    _w_syls = {aw.word.index: max(1, int(getattr(aw.word, "syllables", 1) or 1)) for aw in aligned_words}
    _gi = 0
    while _gi < len(cleaned):
        _wj = getattr(cleaned[_gi], "word_index", -1)
        _gk = _gi + 1
        while _gk < len(cleaned) and _wj >= 0 and getattr(cleaned[_gk], "word_index", -2) == _wj:
            _gk += 1
        _grp = cleaned[_gi:_gk]
        if _wj >= 0 and _w_syls.get(_wj, 1) == 1 and len(_grp) >= 3:
            _tns = [int(n.tone) for n in _grp if getattr(n, "tone", 0) > 0]
            if _tns and (max(_tns) - min(_tns)) >= 7 and _tns[-1] == max(_tns):
                _hi = max(_tns)
                for _gn in _grp:
                    if 0 < int(_gn.tone) <= _hi - 7:
                        _gn.tone = _hi
        _gi = _gk

    _vn = [n for n in cleaned if getattr(n, "tone", 0) > 0]
    if len(_vn) >= 12:
        _NN = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
        _KM = (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88)
        _Km = (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17)
        def _ks(h):
            mh, bs, br, bm = sum(h) / 12.0, -1e9, 0, "major"
            for r in range(12):
                for mn, pr in (("major", _KM), ("minor", _Km)):
                    mp = sum(pr) / 12.0
                    dh = sum((h[k] - mh) ** 2 for k in range(12)) ** 0.5
                    dp = sum((pr[k] - mp) ** 2 for k in range(12)) ** 0.5
                    c = sum((h[(r + k) % 12] - mh) * (pr[k] - mp) for k in range(12)) / (dh * dp) if dh * dp > 0 else 0.0
                    if c > bs:
                        bs, br, bm = c, r, mn
            ivs = (0, 2, 4, 5, 7, 9, 11) if bm == "major" else (0, 2, 3, 5, 7, 8, 10)
            return {(br + iv) % 12 for iv in ivs}, f"{_NN[br]} {bm}", bs

        _ot = [int(n.tone) for n in _vn]
        _du = [max(0.05, float(n.end_sec - n.start_sec)) for n in _vn]
        _md = [0.5 * (float(n.start_sec) + float(n.end_sec)) for n in _vn]
        _on = [str(getattr(n, "lyric", "")) not in ("+", "+~", "-") for n in _vn]

        _hf0 = pitch_track is not None and getattr(pitch_track, "timestamps", None) is not None and pitch_track.timestamps.size > 0
        _cms, _cfs, _sol = [None] * len(_vn), [0.0] * len(_vn), [False] * len(_vn)
        if _hf0:
            _ts = np.asarray(pitch_track.timestamps, dtype=np.float64)
            _hz = np.asarray(pitch_track.pitch_hz, dtype=np.float64)
            _cf = np.asarray(pitch_track.confidence, dtype=np.float64)
            _cff = max(0.25, float(cfg.f0_confidence_threshold) * 0.6)
            for _i, _n in enumerate(_vn):
                _tr = min(0.035, _du[_i] * 0.15)
                _t0, _t1 = (float(_n.start_sec) + _tr, float(_n.end_sec) - _tr) if _du[_i] > 2 * _tr else (float(_n.start_sec), float(_n.end_sec))
                _a, _b = int(np.searchsorted(_ts, _t0, "left")), int(np.searchsorted(_ts, _t1, "right"))
                if _b > _a:
                    _hs, _cs = _hz[_a:_b], _cf[_a:_b]
                    _ok = (_hs >= cfg.fmin_hz) & (_hs <= cfg.fmax_hz) & (_cs >= _cff)
                    if np.any(_ok):
                        _cms[_i] = 69.0 + 12.0 * float(np.log2(max(float(np.median(_hs[_ok])), 1e-3) / 440.0))
                        _cfs[_i] = float(np.median(_cs[_ok]))
                        _sol[_i] = abs(_cms[_i] - float(_ot[_i])) <= 0.35 and _cfs[_i] >= 0.65

        _gh = [0.0] * 12
        for _i, _t in enumerate(_ot):
            _gh[_t % 12] += _du[_i]
        _gpcs, _gkey, _gr = _ks(_gh)
        _fbt = [float(fl.time_sec) for fl in flags if getattr(fl, "reason", "") == "no_pitch_note_detected_fallback_inserted"]
        _w2d = {aw.word.index: aw.word.display for aw in aligned_words}
        _snap, _kept = 0, 0

        for _ix, _n in enumerate(_vn):
            _m, _mt, _ds = _ot[_ix], _md[_ix], max(0.01, float(_n.end_sec - _n.start_sec))
            _lb, _rb = _mt - 14.0, _mt + 14.0
            for _k in range(_ix, 0, -1):
                if float(_vn[_k].start_sec) - float(_vn[_k - 1].end_sec) >= 3.5:
                    _lb = max(_lb, float(_vn[_k].start_sec) - 0.1); break
            for _k in range(_ix, len(_vn) - 1):
                if float(_vn[_k + 1].start_sec) - float(_vn[_k].end_sec) >= 3.5:
                    _rb = min(_rb, float(_vn[_k].end_sec) + 0.1); break

            _lh, _ls, _lso, _ltn = [0.0] * 12, [0] * 12, [0] * 12, 0
            for _j, _mm in enumerate(_md):
                if _lb <= _mm <= _rb:
                    _pc = _ot[_j] % 12
                    _lh[_pc] += _du[_j]; _ltn += 1
                    if _sol[_j]:
                        _ls[_pc] += 1
                        if _on[_j]:
                            _lso[_pc] += 1

            _lpcs, _lkey, _lr = _ks(_lh) if _ltn >= 8 else (_gpcs, _gkey, _gr)
            if _lkey == "A major" and _gh[7] > _gh[8] * 3.0:
                _lpcs, _lkey = {(2 + iv) % 12 for iv in (0, 2, 4, 5, 7, 9, 11)}, "D major"
            if (_m % 12) in _lpcs or (_ls[_m % 12] >= 3 and _lso[_m % 12] >= 2):
                continue

            _cm, _mcf = _cms[_ix], _cfs[_ix]
            _pt = int(_vn[_ix - 1].tone) if _ix > 0 else None
            _nt = _ot[_ix + 1] if _ix + 1 < len(_vn) else None
            _gap_next = (float(_vn[_ix + 1].start_sec) - float(_n.end_sec)) if _ix + 1 < len(_vn) else 2.0
            _wd = _w2d.get(getattr(_n, "word_index", -1), _n.lyric)
            _lbl = _wd if _n.lyric == _wd else f"{_wd} ({_n.lyric})"
            _bar, _beat = time_axis.tick_to_bar_beat(int(getattr(_n, "position_tick", time_axis.sec_to_tick(_n.start_sec))))
            _onm = f"{_NN[_m % 12]}{(_m // 12) - 1}"

            # Eureka A: 3rd-harmonic / octave ghost rescue when FCPE locks dead-center onto an in-scale lower fundamental
            if _cm is not None and _mcf >= 0.70:
                _fm = int(round(_cm))
                if (_fm % 12) in _lpcs and abs(_cm - float(_fm)) <= 0.22 and 5 <= (_m - _fm) <= 13:
                    if _gap_next >= 0.50 or (_pt is not None and abs(_pt - _fm) <= 3) or (_nt is not None and abs(_nt - _fm) <= 3):
                        _n.tone = _fm; _snap += 1
                        _nnm = f"{_NN[_fm % 12]}{(_fm // 12) - 1}"
                        flags.append(AlignmentFlag(bar=_bar, beat=round(float(_beat), 2), time_sec=round(float(_n.start_sec), 3), word=_lbl, confidence=round(float(_lr), 3), reason=f"harmonic_ghost_rescued ({_onm}->{_nnm}, f0={_cm:.2f}, local_key={_lkey})"))
                        continue

            _cands = [d for d in (-1, 1) if ((_m + d) % 12) in _lpcs]
            if not _cands:
                continue
            _same_h = (_cm is not None) and (abs(_cm - float(_m)) <= 1.75)
            _is_fb = any(abs(float(_n.start_sec) - ft) <= 0.08 for ft in _fbt)

            if _same_h and abs(_cm - float(_m)) <= 0.16 and _ds >= 0.34 and _mcf >= 0.78 and _ls[_m % 12] >= 2 and not _is_fb and _on[_ix]:
                _kept += 1
                flags.append(AlignmentFlag(bar=_bar, beat=round(float(_beat), 2), time_sec=round(float(_n.start_sec), 3), word=_lbl, confidence=round(float(_lr), 3), reason=f"out_of_scale_kept_intentional ({_onm}, f0={_cm:.2f}, local_key={_lkey})"))
                continue

            _kr = _NN.index(_lkey.split()[0])
            def _sc(d):
                tm = _m + d
                c = abs(float(tm) - _cm) * 2.2 if _same_h else 0.0
                c += (-0.40 if _pt == tm else (min(abs(tm - _pt), 6) * 0.06 if _pt is not None else 0.0))
                c += (-0.40 if _nt == tm else (min(abs(tm - _nt), 6) * 0.06 if _nt is not None else 0.0))
                rp = (tm - _kr) % 12
                return c - (0.12 if rp in (0, 7) else (0.06 if rp in (3, 4) else 0.0))

            _bd = min(_cands, key=_sc)
            _tm = _m + _bd
            if _same_h and ((_cm - float(_m)) * float(_bd) < -0.25) and not _is_fb and _ds >= 0.28:
                _kept += 1
                flags.append(AlignmentFlag(bar=_bar, beat=round(float(_beat), 2), time_sec=round(float(_n.start_sec), 3), word=_lbl, confidence=round(float(_lr), 3), reason=f"out_of_scale_kept_f0_opposite ({_onm}, f0={_cm:.2f}, local_key={_lkey})"))
                continue

            _n.tone = int(_tm); _snap += 1
            _nnm = f"{_NN[_tm % 12]}{(_tm // 12) - 1}"
            _fs = f", f0={_cm:.2f}" if _cm is not None else ""
            flags.append(AlignmentFlag(bar=_bar, beat=round(float(_beat), 2), time_sec=round(float(_n.start_sec), 3), word=_lbl, confidence=round(float(_lr), 3), reason=f"out_of_scale_snapped ({_onm}->{_nnm}{_fs}, local_key={_lkey})"))

        # Eureka B: Post-snap unison coalescer + micro-syllable breather
        _merged, _coal_cnt = [], 0
        for _cn in cleaned:
            if _merged:
                _pv = _merged[-1]
                _same_w = getattr(_cn, "word_index", -1) >= 0 and getattr(_cn, "word_index", -1) == getattr(_pv, "word_index", -2)
                _contig = int(_cn.position_tick) <= int(_pv.position_tick) + int(_pv.duration_tick) + 24
                if _same_w and _contig and str(getattr(_cn, "lyric", "")) in ("-", "+~"):
                    if int(_cn.tone) == int(_pv.tone):
                        _pv.duration_tick = (int(_cn.position_tick) + int(_cn.duration_tick)) - int(_pv.position_tick)
                        _pv.end_sec = float(_cn.end_sec)
                        _coal_cnt += 1
                        continue
                    # Give <90ms '+' syllables breathing room from a >320ms trailing '-' slur
                    if str(getattr(_pv, "lyric", "")) == "+" and (float(_pv.end_sec) - float(_pv.start_sec)) < 0.090 and (float(_cn.end_sec) - float(_cn.start_sec)) > 0.320:
                        _new_end = min(float(_pv.start_sec) + 0.140, float(_cn.end_sec) - 0.160)
                        _ntk = int(time_axis.sec_to_tick(_new_end))
                        if _ntk > int(_pv.position_tick) + 40 and (int(_cn.position_tick) + int(_cn.duration_tick)) - _ntk >= 60:
                            _old_end_tk = int(_cn.position_tick) + int(_cn.duration_tick)
                            _pv.duration_tick = _ntk - int(_pv.position_tick); _pv.end_sec = _new_end
                            _cn.position_tick = _ntk; _cn.duration_tick = _old_end_tk - _ntk; _cn.start_sec = _new_end
            _merged.append(_cn)
        cleaned[:] = _merged
        print(f"          [Stage 3B] Eureka v4 (global={_gkey}, r={_gr:.2f}): fixed {_snap} pitch(es), coalesced {_coal_cnt} unison split(s), kept {_kept} accidental(s).")
    flags.sort(key=lambda f: f.time_sec)
    return cleaned, flags
