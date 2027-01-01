"""Stage 3 (Opt-In): English 2D Phrase-to-Island Matcher & Emission-Sliced CTC Sandbox.

Strictly gated behind `cfg.phrase_sandbox_align == True` (default False).
Prevents whole-line phrase drift (pickup words bleeding backward across breath gaps,
or held words stretching across unscripted vocalize/bridge sections) by:
  1. Extracting MMS_FA frame-level emissions with dual context: a seamless full-stem
     baseline (or 120s overlapping chunks for tracks > 8 min) for drift-free global
     pacing & belted zero-speech islands, plus 24s overlapping chunks (6s overlap,
     exact 0.02s stride) for sharp speech posteriors — never feeding tiny raw WAV crops.
  2. Slicing the vocal stem into fine breath/speech phrase islands using GAME note
     gaps (>= 0.25s), wordless CTC <blank> breaks (>= 0.85s), and RMS energy valleys,
     while never cutting inside an active pitched note.
  3. Running a unified 2D sequence matcher (L lyric lines x M phrase islands) with
     affine gap skip penalties, many-to-one (legato multi-line islands) and
     one-to-many (mid-line pauses) transitions, calibrated LRC priors (with an
     onset/CTC collapse guard), speech-activity & character-skeleton matching, and
     syllable-density scoring.
  4. Running torchaudio MMS_FA CTC forced alignment strictly inside each matched
     sandbox's RMS-padded emission slice [start - 150ms, end + 150ms], returning
     monotonic AlignedWord timestamps, skipped ad-lib/bridge spans, and per-line
     alignment_report.json diagnostics.
"""
from __future__ import annotations

from dataclasses import dataclass, replace as dc_replace
from pathlib import Path
from statistics import median
import re
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import PipelineConfig
from .lyrics import LyricWord
from .stage2_tempo_pitch import RawNote
from .stage3_align import AlignedWord, _apply_gentle_local_agc, _spans_to_aligned_words


@dataclass
class _PhraseIsland:
    index: int
    start_sec: float
    end_sec: float
    rms_start_sec: float
    rms_end_sec: float
    note_count: int
    speech_frames: int
    speech_ratio: float
    decoded_text: str
    hard_speech_frames: int = 0
    hard_decoded_text: str = ""


@dataclass
class _LyricLine:
    line_index: int
    word_indices: List[int]
    words: List[LyricWord]
    est_syllables: int
    target_chars: str
    target_vowels: str
    lrc_raw_sec: Optional[float]
    lrc_cal_sec: Optional[float]
    rough_start_sec: Optional[float]
    rough_end_sec: Optional[float]
    rough_conf: float
    text_preview: str


def _compute_rms_envelope(
    mono: np.ndarray,
    sr: int,
    frame_sec: float = 0.02,
) -> Tuple[np.ndarray, float, float]:
    """Compute 20 ms vocal RMS envelope and adaptive silence threshold."""
    hop = max(1, int(round(frame_sec * sr)))
    n_frames = max(1, int(mono.size // hop))
    trimmed = mono[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(trimmed.astype(np.float64) ** 2, axis=1) + 1e-12).astype(np.float32)
    peak = float(np.percentile(rms, 98)) if rms.size > 0 else 0.05
    sil_thresh = max(1e-4, min(0.015, peak * 0.06))
    return rms, float(hop) / float(sr), sil_thresh


def _extract_emissions_and_baseline(
    lead_vocal_wav: Path,
    words: List[LyricWord],
    cfg: PipelineConfig,
    raw_notes: Optional[List[RawNote]] = None,
) -> Tuple[np.ndarray, np.ndarray, float, Dict[str, int], List[str], float, np.ndarray, int, List[AlignedWord], object, object]:
    """Extract dual-context MMS_FA log-prob emissions (24s chunked + seamless full-stem baseline).

    Full-stem MMS_FA transformer self-attention collapses to ~96% <blank> on 3-4 min
    stems (e.g. 86 vs 532 active frames on Lissie), whereas 24s overlapping chunks
    restore crisp speech posteriors. Keeping seamless `lp_full` gives drift-free
    global pacing (`rough_words`) and splice-free local Viterbi on belted zero-speech islands.
    """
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
    mono_clean, _agc = _apply_gentle_local_agc(mono, sr)

    waveform = torch.from_numpy(mono_clean).unsqueeze(0)  # [1, T]
    if sr != target_sr:
        waveform = torchaudio.functional.resample(waveform, sr, target_sr)

    audio_dur = float(waveform.shape[1]) / float(target_sr)
    total_samp = int(waveform.shape[1])
    model = bundle.get_model(with_star=False).to(device)
    model.eval()
    tokenizer = bundle.get_tokenizer()
    aligner = bundle.get_aligner()

    with torch.inference_mode():
        # Pass 1: seamless full-stem baseline (chunked at 120s only if > 8 min to avoid OOM)
        if audio_dur <= 480.0:
            em_full, _ = model(waveform.to(device))
            lp_full = torch.log_softmax(em_full[0], dim=-1).cpu()
        else:
            chunk_samp_lg = int(120.0 * target_sr)
            overlap_samp_lg = int(10.0 * target_sr)
            step_samp_lg = chunk_samp_lg - overlap_samp_lg
            parts: List[torch.Tensor] = []
            pos = 0
            while pos < total_samp:
                end = min(total_samp, pos + chunk_samp_lg)
                sub_w = waveform[:, pos:end]
                if sub_w.shape[1] < 400:
                    break
                sub_em, _ = model(sub_w.to(device))
                sub_lp = torch.log_softmax(sub_em[0], dim=-1).cpu()
                sub_frames = int(sub_lp.shape[0])
                spf_est = (sub_w.shape[1] / float(target_sr)) / float(max(1, sub_frames))
                trim_l = int(round((overlap_samp_lg * 0.5 / float(target_sr)) / spf_est)) if pos > 0 else 0
                trim_r = int(round((overlap_samp_lg * 0.5 / float(target_sr)) / spf_est)) if end < total_samp else 0
                f_hi = max(trim_l + 1, sub_frames - trim_r)
                parts.append(sub_lp[trim_l:f_hi])
                if end >= total_samp:
                    break
                pos += step_samp_lg
            lp_full = torch.cat(parts, dim=0)

        num_frames = int(lp_full.shape[0])
        n_vocab = int(lp_full.shape[1])
        sec_per_frame = audio_dur / float(max(1, num_frames))

        # Full-stem baseline rough alignment (used for LRC calibration & plain-text continuity prior)
        tokens = tokenizer([w.align_token for w in words])
        rough_spans = aligner(lp_full, tokens)
        rough_words = _spans_to_aligned_words(words, rough_spans, sec_per_frame)

        # Pass 2: 24s overlapping chunked emissions (6s overlap, exact 320-sample / 0.02s stride)
        lp_chunk = torch.zeros((num_frames, n_vocab), dtype=torch.float32)
        filled = torch.zeros((num_frames,), dtype=torch.bool)
        chunk_samp = int(24.0 * target_sr)
        ov_samp = int(6.0 * target_sr)
        step_samp = chunk_samp - ov_samp
        pos = 0
        while pos < total_samp:
            end = min(total_samp, pos + chunk_samp)
            sub_w = waveform[:, pos:end]
            if sub_w.shape[1] < 400:
                break
            sub_em, _ = model(sub_w.to(device))
            sub_lp = torch.log_softmax(sub_em[0], dim=-1).cpu()
            sf_n = int(sub_lp.shape[0])
            g_start = int(round(pos / 320.0))
            trim_l = int(round((ov_samp * 0.5) / 320.0)) if pos > 0 else 0
            trim_r = int(round((ov_samp * 0.5) / 320.0)) if end < total_samp else 0
            lo = trim_l
            hi = max(lo + 1, sf_n - trim_r)
            dst0 = g_start + lo
            dst1 = min(num_frames, g_start + hi)
            if dst1 > dst0:
                lp_chunk[dst0:dst1] = sub_lp[lo : lo + (dst1 - dst0)]
                filled[dst0:dst1] = True
            if end >= total_samp:
                break
            pos += step_samp
        if not bool(filled.all()):
            lp_chunk[~filled] = lp_full[~filled]

    char_to_id: Dict[str, int] = {}
    labels: List[str] = []
    try:
        labels = [str(lbl).lower() for lbl in bundle.get_labels(star=None)]
        char_to_id = {lbl: i for i, lbl in enumerate(labels)}
    except Exception:
        try:
            d_map = bundle.get_dict(star=None)
            char_to_id = {str(k).lower(): int(v) for k, v in d_map.items()}
            max_i = max(char_to_id.values(), default=0)
            labels = [""] * (max_i + 1)
            for k, v in char_to_id.items():
                labels[v] = k
        except Exception:
            pass

    return (
        lp_chunk.numpy(),
        lp_full.numpy(),
        float(sec_per_frame),
        char_to_id,
        labels,
        audio_dur,
        mono,
        int(sr),
        rough_words,
        tokenizer,
        aligner,
    )


def _greedy_decode_slice(
    argmax_ids: np.ndarray,
    labels: List[str],
    f0: int,
    f1: int,
) -> str:
    """Fast CTC collapse of precomputed argmax IDs on [f0, f1) into lowercase a-z text."""
    out: List[str] = []
    prev = -1
    n_lbl = len(labels)
    for cid in argmax_ids[f0:f1]:
        ic = int(cid)
        if ic != prev and 0 < ic < n_lbl:
            ch = labels[ic]
            if len(ch) == 1 and "a" <= ch <= "z":
                out.append(ch)
        prev = ic
    return "".join(out)


def _build_phrase_islands(
    raw_notes: Optional[List[RawNote]],
    mono: np.ndarray,
    sr: int,
    log_probs: np.ndarray,
    sec_per_frame: float,
    labels: List[str],
    audio_dur: float,
    breath_gap_sec: float = 0.25,
    wordless_ctc_gap_sec: float = 0.85,
    line_anchors: Optional[List[float]] = None,
    anchors_are_lrc: bool = False,
) -> List[_PhraseIsland]:
    """Slice vocal stem into breath/speech phrase islands without splitting inside sustained notes.

    1. Primary breaks: GAME note gaps >= 0.25s (never cuts inside a pitched note).
    2. Wordless CTC break splits: if a continuous note run contains a >=0.85s CTC <blank>
       valley (e.g. belted held vowel tail or wordless bridge vocalize) adjacent to active
       speech, splits strictly at the nearest note-to-note boundary where speech pauses/resumes.
    3. Long legato sub-splits (>12s or >30 notes): splits strictly at the note-to-note
       boundary with the quietest 20 ms vocal RMS valley.
    4. Adds whispered/unvoiced RMS islands (> -48 dBFS, >= 1.5s) missed by GAME.
    5. Expands outer bounds using vocal RMS energy so leading unvoiced consonants are kept.
    """
    rms_env, rms_hop_sec, sil_thresh = _compute_rms_envelope(mono, sr, frame_sec=0.02)
    n_frames = int(log_probs.shape[0])
    # Blank token is index 0 in torchaudio MMS_FA
    non_blank = np.clip(1.0 - np.exp(log_probs[:, 0].astype(np.float64)), 0.0, 1.0)
    # 5-frame (~100 ms) smoothed speech activity
    k_sm = np.ones(5, dtype=np.float64) / 5.0
    speech_smooth = np.convolve(non_blank, k_sm, mode="same") if n_frames >= 5 else non_blank
    argmax_ids = np.argmax(log_probs, axis=-1)

    sorted_notes = sorted(raw_notes or [], key=lambda n: float(n.start_sec))
    raw_segments: List[List[RawNote]] = []

    if sorted_notes:
        cur_seg: List[RawNote] = [sorted_notes[0]]
        for rn in sorted_notes[1:]:
            prev = cur_seg[-1]
            gap = float(rn.start_sec) - float(prev.end_sec)
            should_split = gap >= breath_gap_sec
            # Secondary phrase-end split on 0.12s-0.24s micro-gaps after sustained phrase-ending notes
            # or register jumps (e.g. Lissie L13 held MIDI 54 -> L14 +10st jump to MIDI 64 "and all")
            # without chopping fast legato melismas (prev_dur < 0.80s or gap < 0.12s).
            if (not should_split) and (0.12 <= gap < breath_gap_sec):
                prev_dur = float(prev.end_sec) - float(prev.start_sec)
                if prev_dur >= 1.50:
                    should_split = True
                elif prev_dur >= 0.80:
                    pitch_jump = abs(int(rn.midi_note) - int(prev.midi_note))
                    gi0 = max(0, min(len(rms_env) - 1, int(round(float(prev.end_sec) / rms_hop_sec))))
                    gi1 = max(gi0 + 1, min(len(rms_env), int(round(float(rn.start_sec) / rms_hop_sec)) + 1))
                    gap_min_rms = float(np.min(rms_env[gi0:gi1]))
                    if pitch_jump >= 7 or gap_min_rms <= sil_thresh * 2.5:
                        should_split = True
            if should_split:
                raw_segments.append(cur_seg)
                cur_seg = [rn]
            else:
                cur_seg.append(rn)
        raw_segments.append(cur_seg)

    def _note_speech_active(rn: RawNote) -> bool:
        f0 = max(0, min(n_frames - 1, int(float(rn.start_sec) / sec_per_frame)))
        f1 = max(f0 + 1, min(n_frames, int(float(rn.end_sec) / sec_per_frame) + 1))
        return bool(np.any(non_blank[f0:f1] >= 0.25))

    def _split_at_wordless_ctc_transitions(seg: List[RawNote]) -> List[List[RawNote]]:
        """Split a continuous note run at note boundaries bordering >=0.85s wordless CTC spans."""
        if len(seg) < 4:
            return [seg]
        # Classify each note as speech-active or wordless-CTC
        active_flags = [_note_speech_active(rn) for rn in seg]
        if all(active_flags) or (not any(active_flags)):
            return [seg]

        anchors_all = [float(a) for a in (line_anchors or [])]
        n_seg = len(seg)

        def _snap_cut_to_anchor(c_idx: int, max_dist: float) -> int:
            """Snap a wordless-CTC sub-split to the nearby lyric line attack when one exists.

            Prevents blind zero-gap cuts from severing a sustained word tail or cutting mid-line
            inside continuous belted singing, while leaving distant multi-second bridges untouched.
            """
            if not anchors_all:
                return c_idx
            t_c = float(seg[c_idx].start_sec)
            best_a = min(anchors_all, key=lambda a: abs(t_c - a))
            d_c = abs(t_c - best_a)
            if not (0.20 < d_c <= max_dist):
                return c_idx
            best_k = c_idx
            best_score = float("inf")
            for k in range(1, n_seg):
                tb = float(seg[k].start_sec)
                if not ((best_a - 0.55) <= tb <= (best_a + 0.35)):
                    continue
                p_jump = abs(int(seg[k].midi_note) - int(seg[k - 1].midi_note))
                score = abs(tb - best_a) - (0.20 if p_jump >= 4 else 0.0)
                if score < best_score:
                    best_score = score
                    best_k = k
            return best_k

        # Find contiguous runs of False (wordless) lasting >= wordless_ctc_gap_sec
        cut_indices: set[int] = set()
        i = 0
        while i < n_seg:
            if active_flags[i]:
                i += 1
                continue
            j = i
            while j < n_seg and not active_flags[j]:
                j += 1
            run_dur = float(seg[j - 1].end_sec) - float(seg[i].start_sec)
            run_notes = j - i
            if run_dur >= wordless_ctc_gap_sec:
                # A short 1-3 note (<3.2s) wordless CTC decay immediately following active speech
                # (with no lyric line anchor starting at seg[i]) is the preceding phrase's held
                # vowel tail (e.g. 'home', 'sound', recovered 'shoulders'), NOT a skippable bridge.
                # Keep it attached to the left phrase: cut only at j if speech resumes afterward,
                # and emit no cut at all if j == n_seg (followed by a real breath rest).
                near_anchor_at_i = bool(anchors_all) and (
                    min(abs(float(seg[i].start_sec) - a) for a in anchors_all) <= 0.80
                )
                is_phrase_final_decay = (
                    i > 0
                    and run_notes <= 3
                    and run_dur < 3.2
                    and not near_anchor_at_i
                )
                if is_phrase_final_decay:
                    if j < n_seg:
                        cut_indices.add(_snap_cut_to_anchor(j, max_dist=1.00) if anchors_are_lrc else j)
                else:
                    if i > 0:
                        cut_indices.add(_snap_cut_to_anchor(i, max_dist=1.40))
                    if j < n_seg:
                        cut_indices.add(_snap_cut_to_anchor(j, max_dist=1.00) if anchors_are_lrc else j)
            i = j

        if not cut_indices:
            return [seg]
        cuts = sorted(cut_indices)
        pieces: List[List[RawNote]] = []
        prev = 0
        for c in cuts:
            if c > prev:
                pieces.append(seg[prev:c])
                prev = c
        if prev < n_seg:
            pieces.append(seg[prev:])
        return pieces

    def _split_long_legato_at_rms_valley(seg: List[RawNote]) -> List[List[RawNote]]:
        """Sub-split overly long continuous note runs (>12s or >30 notes) at quietest note boundary."""
        out: List[List[RawNote]] = []
        queue = [seg]
        while queue:
            cur = queue.pop(0)
            dur = float(cur[-1].end_sec) - float(cur[0].start_sec)
            if (dur <= 12.0 and len(cur) <= 30) or len(cur) < 6:
                out.append(cur)
                continue
            t0 = float(cur[0].start_sec)
            t1 = float(cur[-1].end_sec)
            # Align zero-gap legato sub-splits to lyric line anchors (LRC or rough_words) when available
            # so continuous chorus runs don't cut mid-line at random consonant RMS dips.
            anchors = [float(a) for a in (line_anchors or []) if (t0 + 1.6) <= float(a) <= (t1 - 1.6)]
            has_anchored_cut = False
            if anchors:
                for k_chk in range(2, len(cur) - 2):
                    tb_chk = float(cur[k_chk].start_sec)
                    if (tb_chk - t0) < 2.2 or (t1 - tb_chk) < 2.2:
                        continue
                    if min(abs(tb_chk - a) for a in anchors) <= 0.60:
                        has_anchored_cut = True
                        break
            best_k = -1
            best_score = 1e18
            for k in range(2, len(cur) - 2):
                tb = float(cur[k].start_sec)
                if (tb - t0) < 2.2 or (t1 - tb) < 2.2:
                    continue
                gap_k = max(0.0, tb - float(cur[k - 1].end_sec))
                r_idx = max(0, min(len(rms_env) - 1, int(round(tb / rms_hop_sec))))
                r_lo = max(0, r_idx - 2)
                r_hi = min(len(rms_env), r_idx + 3)
                local_rms = float(np.min(rms_env[r_lo:r_hi]))
                # Prefer note boundaries with real micro-gap + low RMS + balanced position
                center_bias = abs((tb - t0) / max(0.1, dur) - 0.5) * 0.08
                sc = local_rms - gap_k * 0.15 + center_bias
                if has_anchored_cut:
                    best_a = min(anchors, key=lambda a: abs(tb - a))
                    raw_d = tb - best_a
                    dist_anc = abs(raw_d)
                    if dist_anc <= 0.60:
                        # Prefer cutting at/just before an LRC/rough line anchor rather than after it
                        # so short leading pickup notes aren't severed into the preceding island.
                        eff_d = (raw_d * 2.2) if raw_d > 0.0 else (-raw_d)
                        sc += eff_d * 0.45
                    else:
                        sc += 0.80
                if sc < best_score:
                    best_score = sc
                    best_k = k
            if best_k <= 0:
                out.append(cur)
            else:
                queue.insert(0, cur[best_k:])
                queue.insert(0, cur[:best_k])
        return out

    refined_spans: List[Tuple[float, float, int]] = []
    for seg in raw_segments:
        for piece in _split_at_wordless_ctc_transitions(seg):
            for sub in _split_long_legato_at_rms_valley(piece):
                if not sub:
                    continue
                st = float(sub[0].start_sec)
                en = float(max(n.end_sec for n in sub))
                if en - st >= 0.06:
                    refined_spans.append((st, en, len(sub)))

    # Supplement with whispered/unvoiced RMS islands (>= 1.5s above -48 dBFS) not covered by GAME
    rms_db = 20.0 * np.log10(rms_env.astype(np.float64) + 1e-12)
    active_rms = rms_db > -48.0
    max_bridge_f = max(1, int(round(0.35 / rms_hop_sec)))
    r_segs: List[Tuple[int, int]] = []
    ri = 0
    while ri < len(active_rms):
        if not active_rms[ri]:
            ri += 1
            continue
        rj = ri
        while rj < len(active_rms) and active_rms[rj]:
            rj += 1
        if r_segs and (ri - r_segs[-1][1]) <= max_bridge_f:
            r_segs[-1] = (r_segs[-1][0], rj)
        else:
            r_segs.append((ri, rj))
        ri = rj

    for rf0, rf1 in r_segs:
        s0 = rf0 * rms_hop_sec
        s1 = rf1 * rms_hop_sec
        if (s1 - s0) < 1.5:
            continue
        overlaps = any(min(s1, e + 0.25) - max(s0, s - 0.25) > 0.0 for s, e, _c in refined_spans)
        if not overlaps:
            refined_spans.append((s0, s1, 0))

    refined_spans.sort(key=lambda x: x[0])

    # Build _PhraseIsland objects with RMS-aware consonant-safe bounds and CTC speech stats
    islands: List[_PhraseIsland] = []
    for idx, (st, en, n_cnt) in enumerate(refined_spans):
        prev_end = refined_spans[idx - 1][1] if idx > 0 else 0.0
        next_start = refined_spans[idx + 1][0] if (idx + 1) < len(refined_spans) else audio_dur
        mid_left = 0.5 * (prev_end + st) if idx > 0 else 0.0
        mid_right = 0.5 * (en + next_start) if (idx + 1) < len(refined_spans) else audio_dur

        # Expand up to 250ms into contiguous above-floor vocal energy (captures unvoiced consonants)
        rms_st = st
        i_start = max(0, min(len(rms_env) - 1, int(round(st / rms_hop_sec))))
        min_i = max(0, int(round(max(mid_left, st - 0.25) / rms_hop_sec)))
        k_i = i_start - 1
        while k_i >= min_i and rms_env[k_i] > sil_thresh:
            rms_st = k_i * rms_hop_sec
            k_i -= 1

        rms_en = en
        i_end = max(0, min(len(rms_env) - 1, int(round(en / rms_hop_sec))))
        max_i = min(len(rms_env) - 1, int(round(min(mid_right, en + 0.25) / rms_hop_sec)))
        k_i = i_end + 1
        while k_i <= max_i and rms_env[k_i] > sil_thresh:
            rms_en = (k_i + 1) * rms_hop_sec
            k_i += 1

        f0 = max(0, min(n_frames - 1, int(rms_st / sec_per_frame)))
        f1 = max(f0 + 1, min(n_frames, int(rms_en / sec_per_frame) + 1))
        sp_frames = int(np.sum(non_blank[f0:f1] >= 0.25))
        hard_sp_frames = int(np.sum(argmax_ids[f0:f1] > 0))
        sp_ratio = float(sp_frames) / float(max(1, f1 - f0))
        hard_txt = _greedy_decode_slice(argmax_ids, labels, f0, f1)
        dec_txt = hard_txt
        if sp_frames >= 4 and len(dec_txt) < 2 and log_probs.shape[1] > 1:
            # Soft singing/vibrato fallback: assists lexical matching only (never inflates skip_cost).
            # Collapse consecutive identical top non-blank token IDs via standard CTC deduplication
            # so speech islands match while single-vowel vocalizes stay <2 chars or register cleanly
            # under _is_monovocalic_vocalize.
            sub_nb = non_blank[f0:f1]
            sub_top = np.argmax(log_probs[f0:f1, 1:], axis=-1) + 1
            soft_ids = np.where(sub_nb >= 0.25, sub_top, 0)
            dec_txt = _greedy_decode_slice(soft_ids, labels, 0, len(soft_ids))

        islands.append(
            _PhraseIsland(
                index=idx,
                start_sec=st,
                end_sec=en,
                rms_start_sec=max(mid_left, rms_st),
                rms_end_sec=min(mid_right, rms_en),
                note_count=n_cnt,
                speech_frames=sp_frames,
                speech_ratio=sp_ratio,
                decoded_text=dec_txt,
                hard_speech_frames=hard_sp_frames,
                hard_decoded_text=hard_txt,
            )
        )
    return islands


def _char_skeleton_similarity(target_chars: str, decoded_text: str) -> float:
    """Fast character-level similarity in [0, 1] combining ordered subsequence & bigram overlap."""
    if not target_chars or not decoded_text:
        return 0.0
    # 1. Greedy ordered character match (handles dropped consonants / noisy vowel spellings)
    ti = 0
    matched = 0
    n_t = len(target_chars)
    for ch in decoded_text:
        # Look ahead up to 4 chars in target_chars to tolerate skipped letters
        found = target_chars.find(ch, ti, min(n_t, ti + 5))
        if found >= 0:
            matched += 1
            ti = found + 1
            if ti >= n_t:
                break
    subseq_recall = float(matched) / float(max(1, n_t))
    subseq_prec = float(matched) / float(max(1, len(decoded_text)))
    subseq_f1 = (2.0 * subseq_recall * subseq_prec / (subseq_recall + subseq_prec)) if (subseq_recall + subseq_prec) > 0 else 0.0

    # 2. Broad vowel-class skeleton overlap (robust to accent/singing consonant softening)
    v_t = "".join(c for c in target_chars if c in "aeiouy")
    v_d = "".join(c for c in decoded_text if c in "aeiouy")
    v_score = 0.0
    if v_t and v_d:
        vi = 0
        vm = 0
        for ch in v_d:
            f = v_t.find(ch, vi, min(len(v_t), vi + 4))
            if f >= 0:
                vm += 1
                vi = f + 1
                if vi >= len(v_t):
                    break
        v_score = float(vm) / float(max(1, max(len(v_t), len(v_d))))

    # 3. Character bigram Dice overlap (strong discriminator for repeated-chorus alignment)
    bg_t = {target_chars[i : i + 2] for i in range(len(target_chars) - 1)}
    bg_d = {decoded_text[i : i + 2] for i in range(len(decoded_text) - 1)}
    bg_dice = (2.0 * len(bg_t & bg_d) / float(len(bg_t) + len(bg_d))) if (bg_t and bg_d) else 0.0

    return float(0.45 * subseq_f1 + 0.30 * bg_dice + 0.25 * v_score)


def _is_monovocalic_vocalize(isl: _PhraseIsland) -> bool:
    """Detect sustained wordless vowel/humming vocalize islands (e.g. 'aaaaaat', 'taooaaaa', 'hmmm')."""
    dur = max(0.0, float(isl.end_sec) - float(isl.start_sec))
    dec = isl.decoded_text
    if dur < 1.5 or len(dec) < 2:
        return False
    # Exclude 'y' as a pure vowel so short English lyric islands like "ayo"/"yay" aren't skipped.
    vowels = [c for c in dec if c in "aeiou"]
    consonants = [c for c in dec if c not in "aeiou"]
    distinct_c = set(consonants)
    distinct_v = set(vowels)
    vowel_ratio = float(len(vowels)) / float(len(dec))
    # Pure zero-consonant vowel wail/bleed ("ao", "aa", "ooo") over >=1.5s is always vocalize;
    # for consonant-bearing text require >=4 chars when dur < 2.2s to protect short lyric islands.
    if len(distinct_c) == 0 and vowel_ratio >= 0.99:
        return True
    if dur < 2.2 and len(dec) < 4:
        return False
    # 1. Pure/near-pure single-consonant vowel hold ("aaaa", "aaaaaat", "oooo")
    if len(distinct_c) <= 1 and vowel_ratio >= 0.70:
        return True
    # 2. Long vowel-dominated drift with very few distinct consonants ("taooaaaa" over 11.77s)
    if dur >= 2.5 and (float(len(distinct_c)) / dur) < 0.35 and vowel_ratio >= 0.75:
        return True
    # 3. Sustained nasal/humming vocalize ("mmmm", "hmmm", "mhmm", "nnnaaa")
    if len(distinct_v) <= 1 and bool(distinct_c) and distinct_c.issubset({"m", "n", "h"}):
        return True
    return False


def _is_vocalize_lyric(target_chars: str) -> bool:
    """Return True when a lyric line itself is pure vocalize/hum/scat (e.g. 'oh', 'mmm', 'na na')."""
    if not target_chars:
        return True
    distinct_c = {c for c in target_chars if c not in "aeiouy"}
    return len(distinct_c) <= 1 or distinct_c.issubset({"h", "w", "y", "l", "m", "n"})


def _calibrate_lrc_lines(
    lyric_lines: List[_LyricLine],
    islands: List[_PhraseIsland],
) -> Tuple[str, Optional[float], Optional[float]]:
    """Calibrate global LRC offset with tiered consensus + phonetic-gated onset fallback.

    Returns (lrc_mode, offset_sec, mad_sec) where lrc_mode is one of:
      - "plain": <60% of lines have LRC tags
      - "calibrated": median offset from high-conf rough_words (Tier 1) or tight-MAD
        non-stretched rough_words (Tier 2, handles rock/belted stems where wav2vec2 conf < 0.35)
      - "calibrated_onset_fallback": collapse guard fallback using phonetically matched speech islands
      - "soft_fallback_plain": LRC inconsistent with audio (non-uniform cut / wrong version)
    """
    timed = [ln for ln in lyric_lines if ln.lrc_raw_sec is not None]
    if len(lyric_lines) < 2 or (len(timed) / float(len(lyric_lines))) < 0.60:
        return "plain", None, None

    # Tier 1: Primary calibration from high-confidence baseline rough_words (conf >= 0.35)
    deltas: List[float] = []
    for ln in timed:
        if ln.rough_start_sec is not None and ln.rough_conf >= 0.35:
            d = float(ln.rough_start_sec) - float(ln.lrc_raw_sec)
            if abs(d) <= 15.0:
                deltas.append(d)

    if len(deltas) >= 4:
        med = float(median(deltas))
        abs_devs = [abs(d - med) for d in deltas]
        mad = float(median(abs_devs))
        inliers = sum(1 for dv in abs_devs if dv <= 2.5) / float(len(deltas))
        if mad <= 2.0 and inliers >= 0.60:
            for ln in lyric_lines:
                if ln.lrc_raw_sec is not None:
                    ln.lrc_cal_sec = max(0.0, float(ln.lrc_raw_sec) + med)
            return "calibrated", round(med, 3), round(mad, 3)

    # Tier 2: Tight-MAD consensus on non-stretched rough_words (avoids discarding accurate
    # alignments like Citizen MAD=0.065s / Story MAD=0.120s just because full-stem conf < 0.35)
    deltas_t2: List[float] = []
    for ln in timed:
        if (
            ln.rough_start_sec is not None
            and ln.rough_end_sec is not None
            and (float(ln.rough_end_sec) - float(ln.rough_start_sec)) <= 10.0
        ):
            d = float(ln.rough_start_sec) - float(ln.lrc_raw_sec)
            if abs(d) <= 15.0:
                deltas_t2.append(d)

    if len(deltas_t2) >= max(4, int(0.50 * len(timed))):
        med = float(median(deltas_t2))
        abs_devs = [abs(d - med) for d in deltas_t2]
        mad = float(median(abs_devs))
        inliers = sum(1 for dv in abs_devs if dv <= 1.5) / float(len(deltas_t2))
        if mad <= 0.60 and inliers >= 0.70:
            for ln in lyric_lines:
                if ln.lrc_raw_sec is not None:
                    ln.lrc_cal_sec = max(0.0, float(ln.lrc_raw_sec) + med)
            return "calibrated", round(med, 3), round(mad, 3)

    # Tier 3: Collapse Guard Fallback — phonetic-gated scan over real non-vocalize speech islands
    # Zero credit when char similarity < 0.15 + gentle small-offset prior prevents 1-bar (+5s) shifts.
    speech_isls = [isl for isl in islands if isl.speech_frames >= 3 and not _is_monovocalic_vocalize(isl)]
    if speech_isls:
        best_delta = 0.0
        best_score = -1e18
        best_hits = 0.0
        for step in range(-48, 49):
            cand_d = step * 0.25
            hits = 0.0
            for ln in timed:
                t_pred = float(ln.lrc_raw_sec) + cand_d
                best_isl = min(speech_isls, key=lambda isl: abs(isl.start_sec - t_pred))
                if abs(best_isl.start_sec - t_pred) <= 1.25:
                    sim = _char_skeleton_similarity(ln.target_chars, best_isl.decoded_text)
                    if sim >= 0.15:
                        hits += sim
            if hits > 0.0:
                score = hits - 0.04 * abs(cand_d)
                if score > best_score:
                    best_score = score
                    best_hits = hits
                    best_delta = cand_d

        if best_hits > 0.0:
            refined_ds: List[float] = []
            for ln in timed:
                t_pred = float(ln.lrc_raw_sec) + best_delta
                best_isl = min(speech_isls, key=lambda isl: abs(isl.start_sec - t_pred))
                if abs(best_isl.start_sec - t_pred) <= 1.75:
                    sim = _char_skeleton_similarity(ln.target_chars, best_isl.decoded_text)
                    if sim >= 0.15:
                        refined_ds.append(best_isl.start_sec - float(ln.lrc_raw_sec))

            if len(refined_ds) >= max(3, int(0.45 * len(timed))):
                med = float(median(refined_ds))
                mad = float(median([abs(d - med) for d in refined_ds]))
                if mad <= 1.5:
                    for ln in lyric_lines:
                        if ln.lrc_raw_sec is not None:
                            ln.lrc_cal_sec = max(0.0, float(ln.lrc_raw_sec) + med)
                    return "calibrated_onset_fallback", round(med, 3), round(mad, 3)

    return "soft_fallback_plain", None, None


def _reflow_plain_lyric_lines(
    lyric_lines: List[_LyricLine],
    islands: List[_PhraseIsland],
    rough_by_idx: Dict[int, AlignedWord],
    words: List[LyricWord],
) -> Tuple[List[_LyricLine], Dict[int, int]]:
    """Reflow enjambed / hard-wrapped plain-text line breaks onto real acoustic breath islands.

    Runs ONLY when lrc_mode is "plain" or "soft_fallback_plain" (never touches calibrated LRC).
    Returns (reflowed_lines, reflowed_line_index_by_word_pos) so Stage 3B guards see the
    harmonized acoustic line boundaries and never yank reflowed boundary words back across a rest.
    """
    if len(lyric_lines) < 2 or len(islands) < 2:
        return lyric_lines, {}

    M = len(islands)
    isl_voc = [_is_monovocalic_vocalize(isl) for isl in islands]

    word_isl: Dict[int, int] = {}
    for k_w, w in enumerate(words):
        rw = rough_by_idx.get(w.index)
        if rw is None or (rw.end_sec - rw.start_sec) > 5.0:
            word_isl[k_w] = -1
            continue
        t_mid = 0.5 * (rw.start_sec + rw.end_sec)
        best_m = -1
        best_ov = 0.0
        for isl in islands:
            ov = min(rw.end_sec + 0.08, isl.end_sec + 0.08) - max(rw.start_sec - 0.08, isl.start_sec - 0.08)
            if ov > best_ov:
                best_ov = ov
                best_m = isl.index
        if best_m < 0:
            for isl in islands:
                if isl.start_sec - 0.12 <= t_mid <= isl.end_sec + 0.12:
                    best_m = isl.index
                    break
        if best_m >= 0:
            isl_b = islands[best_m]
            # Reject long words (>3.0s) that spill far outside this island (bridge stretch),
            # while permitting genuine sustained words (e.g. 3.5s "deep") inside one island.
            spills_out = (rw.end_sec - rw.start_sec) > 3.0 and (
                rw.start_sec < isl_b.start_sec - 0.30 or rw.end_sec > isl_b.end_sec + 0.30
            )
            if (not spills_out) and isl_b.speech_frames >= 3 and not isl_voc[best_m]:
                word_isl[k_w] = best_m
            else:
                word_isl[k_w] = -1
        else:
            word_isl[k_w] = -1

    def _chars_of(w_idxs: List[int]) -> str:
        return "".join(re.sub(r"[^a-z]", "", words[k].align_token.lower()) for k in w_idxs)

    def _build_line(new_li: int, w_idxs: List[int]) -> _LyricLine:
        l_words = [words[k] for k in w_idxs]
        l_rough = [rough_by_idx[words[k].index] for k in w_idxs if words[k].index in rough_by_idx]
        r_start = l_rough[0].start_sec if l_rough else None
        r_end = l_rough[-1].end_sec if l_rough else None
        r_conf = (sum(a.confidence for a in l_rough) / float(len(l_rough))) if l_rough else 0.0
        tc = _chars_of(w_idxs)
        tv = "".join(c for c in tc if c in "aeiouy")
        return _LyricLine(
            line_index=new_li,
            word_indices=list(w_idxs),
            words=l_words,
            est_syllables=sum(max(1, w.syllables) for w in l_words),
            target_chars=tc,
            target_vowels=tv,
            lrc_raw_sec=l_words[0].line_start_sec,
            lrc_cal_sec=None,
            rough_start_sec=r_start,
            rough_end_sec=r_end,
            rough_conf=r_conf,
            text_preview=" ".join(w.display for w in l_words[:6]),
        )

    def _breath_left(m: int) -> float:
        return 99.0 if m <= 0 else max(0.0, islands[m].start_sec - islands[m - 1].end_sec)

    def _breath_right(m: int) -> float:
        return 99.0 if (m + 1) >= M else max(0.0, islands[m + 1].start_sec - islands[m].end_sec)

    stanza_groups: List[List[_LyricLine]] = []
    for ln in lyric_lines:
        st_id = getattr(ln.words[0], "stanza_index", 0)
        if stanza_groups and getattr(stanza_groups[-1][-1].words[0], "stanza_index", 0) == st_id:
            stanza_groups[-1].append(ln)
        else:
            stanza_groups.append([ln])

    reflowed: List[_LyricLine] = []
    moved_any = False
    for s_lines in stanza_groups:
        if len(s_lines) < 2:
            if s_lines[0].word_indices:
                reflowed.append(_build_line(len(reflowed), s_lines[0].word_indices))
            continue

        stanza_w: List[int] = []
        orig_breaks: List[int] = [0]
        for ln in s_lines:
            stanza_w.extend(ln.word_indices)
            orig_breaks.append(len(stanza_w))
        K = len(stanza_w)
        w_isls = [word_isl[k] for k in stanza_w]

        new_breaks = list(orig_breaks)
        n_segs = len(orig_breaks) - 1

        for p in range(1, n_segs):
            b = new_breaks[p]
            prev_b = new_breaks[p - 1]
            next_b = new_breaks[p + 1]
            if b <= prev_b or b >= next_b:
                continue
            m_l = w_isls[b - 1]
            m_r = w_isls[b]
            if m_l < 0 or m_l != m_r:
                continue
            m = m_l
            rw_l = rough_by_idx.get(words[stanza_w[b - 1]].index)
            rw_r = rough_by_idx.get(words[stanza_w[b]].index)
            if rw_l is None or rw_r is None or (rw_r.start_sec - rw_l.end_sec) >= 0.25:
                continue

            u = b
            while u > prev_b and w_isls[u - 1] == m:
                u -= 1
            v = b
            while v < next_b and w_isls[v] == m:
                v += 1

            # Resolve nearest real neighbor islands across any leading/trailing unvoiced consonant (-1)
            left_isl = -1
            for kl in range(u - 1, prev_b - 1, -1):
                if w_isls[kl] >= 0:
                    left_isl = w_isls[kl]
                    break
            right_isl = -1
            for kr in range(v, next_b):
                if w_isls[kr] >= 0:
                    right_isl = w_isls[kr]
                    break

            cands: List[Tuple[int, int, int, int, float]] = []
            bl = _breath_left(m)
            br = _breath_right(m)
            # Only allow collapsing a break (u == prev_b or v == next_b) when ALL words in
            # [prev_b:next_b] lie on the same island m (u == prev_b and v == next_b); never
            # collapse across two distinct breath islands when an internal breath cut exists.
            same_single_island = (u == prev_b and v == next_b)
            if u < b and (b - u) <= 6 and bl >= 0.25:
                if (u > prev_b and left_isl >= 0 and left_isl < m) or same_single_island:
                    cands.append((u, left_isl, m, b - u, bl))
            if v > b and (v - b) <= 6 and br >= 0.25:
                if (v < next_b and right_isl >= 0 and right_isl > m) or same_single_island:
                    cands.append((v, m, right_isl, v - b, br))

            if not cands:
                continue

            best_target = None
            best_gain = -1e9
            for cand_b, ia, ib, dist, b_gap in cands:
                moved = stanza_w[min(b, cand_b) : max(b, cand_b)]
                if any(
                    (rough_by_idx[words[kw].index].end_sec - rough_by_idx[words[kw].index].start_sec) > 4.5
                    for kw in moved
                    if words[kw].index in rough_by_idx
                ):
                    continue
                moved_confs = [
                    rough_by_idx[words[kw].index].confidence
                    for kw in moved
                    if words[kw].index in rough_by_idx
                ]
                mean_mc = sum(moved_confs) / max(1, len(moved_confs))
                max_mc = max(moved_confs) if moved_confs else 0.0

                old_left_c = _chars_of(stanza_w[prev_b:b])
                old_right_c = _chars_of(stanza_w[b:next_b])
                new_left_c = _chars_of(stanza_w[prev_b:cand_b])
                new_right_c = _chars_of(stanza_w[cand_b:next_b])

                donor_gain = 0.0
                if cand_b < b:
                    dec_m = islands[m].decoded_text
                    sim_old = _char_skeleton_similarity(old_right_c, dec_m)
                    sim_new = _char_skeleton_similarity(new_right_c, dec_m)
                    if ia >= 0 and islands[ia].decoded_text:
                        d_old = _char_skeleton_similarity(old_left_c, islands[ia].decoded_text)
                        d_new = _char_skeleton_similarity(new_left_c, islands[ia].decoded_text)
                        donor_gain = d_new - d_old
                        sim_old = 0.5 * (sim_old + d_old)
                        sim_new = 0.5 * (sim_new + d_new)
                else:
                    dec_m = islands[m].decoded_text
                    sim_old = _char_skeleton_similarity(old_left_c, dec_m)
                    sim_new = _char_skeleton_similarity(new_left_c, dec_m)
                    if ib >= 0 and islands[ib].decoded_text:
                        d_old = _char_skeleton_similarity(old_right_c, islands[ib].decoded_text)
                        d_new = _char_skeleton_similarity(new_right_c, islands[ib].decoded_text)
                        donor_gain = d_new - d_old
                        sim_old = 0.5 * (sim_old + d_old)
                        sim_new = 0.5 * (sim_new + d_new)

                gain = sim_new - sim_old
                rough_gap_cand = 0.0
                if 0 < cand_b < K:
                    rc_l = rough_by_idx.get(words[stanza_w[cand_b - 1]].index)
                    rc_r = rough_by_idx.get(words[stanza_w[cand_b]].index)
                    if rc_l is not None and rc_r is not None:
                        rough_gap_cand = rc_r.start_sec - rc_l.end_sec

                confirmed = (
                    (gain >= 0.02 and sim_new >= 0.20)
                    or (max_mc >= 0.30 and mean_mc >= 0.18 and gain >= -0.02 and sim_new >= 0.25)
                    or (b_gap >= 0.65 and rough_gap_cand >= 0.55 and donor_gain >= 0.05 and sim_new >= 0.25)
                )
                if confirmed:
                    score = max(gain, donor_gain * 0.5) - 0.005 * dist
                    if score > best_gain:
                        best_gain = score
                        best_target = cand_b

            if best_target is not None:
                new_breaks[p] = best_target
                moved_any = True

        clean_breaks: List[int] = [0]
        for br in new_breaks[1:]:
            if br > clean_breaks[-1] and br <= K:
                clean_breaks.append(br)
        if clean_breaks[-1] != K:
            clean_breaks.append(K)

        for idx_s in range(len(clean_breaks) - 1):
            sub_w = stanza_w[clean_breaks[idx_s] : clean_breaks[idx_s + 1]]
            if sub_w:
                reflowed.append(_build_line(len(reflowed), sub_w))

    if not moved_any:
        return lyric_lines, {}
    # Defensive filter: never pass a 0-word _LyricLine into _match_lines_to_islands_2d
    non_empty = [ln for ln in reflowed if ln.word_indices]
    final_lines = [dc_replace(ln, line_index=i_new) for i_new, ln in enumerate(non_empty)]
    w_to_li: Dict[int, int] = {}
    for ln_r in final_lines:
        for k_w in ln_r.word_indices:
            w_to_li[k_w] = ln_r.line_index
    return final_lines, w_to_li


def _match_lines_to_islands_2d(
    lyric_lines: List[_LyricLine],
    islands: List[_PhraseIsland],
    log_probs: np.ndarray,
    sec_per_frame: float,
    char_to_id: Dict[str, int],
    lrc_mode: str,
    lrc_mad: Optional[float] = None,
) -> Tuple[List[Tuple[List[int], List[int]]], List[int]]:
    """Unified 2D monotonic sequence DP matching lyric lines to phrase islands.

    Supports:
      - Skipping unscripted ad-lib/bridge islands with affine gap penalties
        (cheap to skip wordless vocalize/bleed islands, pricier to skip speech islands).
      - Many-to-one: 2..6 consecutive lyric lines sharing one legato island.
      - One-to-many: 1 lyric line spanning 1..3 consecutive islands across <=2.2s pauses.

    Returns (assignments, skipped_island_indices) where each assignment is
    (line_indices_list, island_indices_list).
    """
    L = len(lyric_lines)
    M = len(islands)
    if L == 0 or M == 0:
        return [], list(range(M))

    use_lrc = lrc_mode in ("calibrated", "calibrated_onset_fallback")
    total_syls = max(1, sum(ln.est_syllables for ln in lyric_lines))
    speech_dur = sum(max(0.25, isl.end_sec - isl.start_sec) for isl in islands if isl.speech_frames >= 2)
    if speech_dur < 1.0:
        speech_dur = sum(max(0.25, isl.end_sec - isl.start_sec) for isl in islands)
    target_rate = max(1.4, min(5.5, float(total_syls) / max(1.0, speech_dur)))

    # Precompute vowel column indices, per-island max non-blank confidence, and vocalize flags
    n_frames, n_vocab = log_probs.shape
    v_cols = [char_to_id[c] for c in "aeiou" if c in char_to_id and 0 <= char_to_id[c] < n_vocab]
    non_blank = np.clip(1.0 - np.exp(log_probs[:, 0].astype(np.float64)), 0.0, 1.0)
    isl_max_nb = [
        float(
            non_blank[
                max(0, min(n_frames - 1, int(isl.rms_start_sec / sec_per_frame))) : max(
                    1, min(n_frames, int(isl.rms_end_sec / sec_per_frame) + 1)
                )
            ].max()
        )
        for isl in islands
    ]
    isl_is_vocalize = [_is_monovocalic_vocalize(isl) for isl in islands]

    def _island_span_cost(l_start: int, l_end: int, j_start: int, j_end: int) -> float:
        grp = lyric_lines[l_start:l_end]
        isls = islands[j_start:j_end]
        n_grp = len(grp)
        span_start = isls[0].start_sec
        span_end = isls[-1].end_sec
        span_dur = max(0.20, span_end - span_start)
        grp_syls = max(1, sum(ln.est_syllables for ln in grp))
        grp_chars = "".join(ln.target_chars for ln in grp)
        isl_decoded = "".join(isl.decoded_text for isl in isls)
        isl_speech_frames = sum(isl.speech_frames for isl in isls)
        isl_notes = sum(isl.note_count for isl in isls)
        max_nb = max(isl_max_nb[k] for k in range(j_start, j_end))

        # 1. Syllable-rate & stretch/cram cost (brisk 0.125s/syl = 8 syl/s tolerated for pop-punk)
        rate = float(grp_syls) / span_dur
        ratio = max(rate, 0.05) / target_rate
        dur_per_syl = span_dur / float(grp_syls)
        rate_cost = abs(float(np.log(ratio))) * (2.2 + 0.10 * min(12.0, span_dur))
        if dur_per_syl > 1.45:
            rate_cost += (dur_per_syl - 1.45) * 9.0
        if dur_per_syl < 0.125:
            rate_cost += (0.125 - dur_per_syl) * 80.0
        max_rate = max(5.2, target_rate * 2.1)
        if rate > max_rate:
            rate_cost += (rate - max_rate) * 2.5

        # Mild note-onset density fit when GAME notes are present
        note_cost = 0.0
        if isl_notes > 0:
            n_ratio = max(0.15, float(isl_notes) / float(grp_syls))
            if n_ratio > 2.4:
                note_cost = (n_ratio - 2.4) * 1.6
            elif n_ratio < 0.30:
                note_cost = (0.30 - n_ratio) * 2.5

        # 2. Speech presence + monovocalic/nasal vocalize guard + char-skeleton match
        is_voc_lyric = _is_vocalize_lyric(grp_chars)
        all_voc_or_quiet = all(isl_is_vocalize[k] or islands[k].speech_frames < 2 for k in range(j_start, j_end))
        has_real_speech = (isl_speech_frames >= 2 and len(isl_decoded) >= 2) and (is_voc_lyric or not all_voc_or_quiet)
        ac_cost = 0.0
        sim = 0.0
        if not has_real_speech:
            # Gentle on belted high singing (max_nb >= 0.06), stronger on dead/vocalize bleed
            any_voc = any(isl_is_vocalize[k] for k in range(j_start, j_end))
            ac_cost += 5.0 if (max_nb < 0.06 or (any_voc and not is_voc_lyric)) else 2.2
        else:
            sim = _char_skeleton_similarity(grp_chars, isl_decoded)
            ac_cost -= 9.5 * sim
            # Symmetric speech-absence accounting: merging a >=2.0s zero-text belted/wordless
            # island onto a speech island must not waive its acoustic-absence cost for free,
            # otherwise the DP tears down clean wordless-CTC sandbox walls and lets CTC pull
            # opening words backward into the preceding held tail.
            if len(isls) > 1:
                for k in range(j_start, j_end):
                    k_dur = max(0.0, islands[k].end_sec - islands[k].start_sec)
                    # Exempt active 1-2 note sustained final words (e.g. held "drown" with sp>=3, 1 decoded char)
                    is_held_word = (
                        islands[k].note_count <= 2
                        and islands[k].speech_frames >= 3
                        and len(islands[k].decoded_text) >= 1
                        and not isl_is_vocalize[k]
                    )
                    if (not is_held_word) and k_dur >= 2.0 and (len(islands[k].decoded_text) < 2 or islands[k].speech_frames < 2):
                        ac_cost += 5.0 if (isl_max_nb[k] < 0.06 or (isl_is_vocalize[k] and not is_voc_lyric)) else 2.2

        # Check active CTC vowel energy floor (peak frame >= -6.5)
        if v_cols:
            f0 = max(0, min(n_frames - 1, int(isls[0].rms_start_sec / sec_per_frame)))
            f1 = max(f0 + 1, min(n_frames, int(isls[-1].rms_end_sec / sec_per_frame) + 1))
            if float(log_probs[f0:f1, v_cols].max()) < -6.5:
                ac_cost += 5.0

        # 3. Soft Huber-capped timing prior (LRC when calibrated; rough_full pacing when plain)
        time_cost = 0.0
        next_gap = (islands[j_end].start_sec - span_end) if j_end < M else 99.0
        lrc_confirms_bundle = False
        if use_lrc and grp[0].lrc_cal_sec is not None:
            diff = abs(span_start - float(grp[0].lrc_cal_sec))
            huber = diff if diff <= 2.0 else (2.0 + (diff - 2.0) * 0.20)
            time_cost = min(3.2, huber) * 1.25
            # Unverified extreme calibrated-LRC outlier guard: do not cap huge LRC violations
            # (>> max(5s, 8*MAD)) at 4.0 when lexical similarity fails to confirm them (blocks solo jumps
            # like -33.5s at sim=0.04 while preserving verified LRC quirks like Lissie L29 sim>=0.45).
            outlier_thresh = max(5.0, 8.0 * float(lrc_mad if lrc_mad is not None else 0.5))
            if diff > outlier_thresh and ((not has_real_speech) or sim < 0.25):
                time_cost += min(12.0, (diff - outlier_thresh) * 0.45)
            # Guard multi-line bundle end against last line expected end (prevents over-stuffing)
            if n_grp > 1 and grp[-1].lrc_cal_sec is not None:
                est_last_end = float(grp[-1].lrc_cal_sec) + max(0.8, grp[-1].est_syllables / target_rate)
                if (
                    l_end < L
                    and lyric_lines[l_end].lrc_cal_sec is not None
                    and float(lyric_lines[l_end].lrc_cal_sec) > float(grp[-1].lrc_cal_sec)
                ):
                    est_last_end = min(est_last_end, float(lyric_lines[l_end].lrc_cal_sec))
                if est_last_end > span_end + 0.6:
                    time_cost += min(5.0, est_last_end - (span_end + 0.6)) * 1.5
                elif float(grp[-1].lrc_cal_sec) > span_end - 0.3:
                    time_cost += min(5.0, float(grp[-1].lrc_cal_sec) - (span_end - 0.3)) * 2.0
                if all(
                    ln_c.lrc_cal_sec is not None
                    and (span_start - 1.5) <= float(ln_c.lrc_cal_sec) <= (span_end - 0.3)
                    for ln_c in grp
                ):
                    lrc_confirms_bundle = True
            # Symmetric next-line LRC overrun guard: only trigger on contiguous/tight splits
            # (e.g. Story L04/L17 0.00s split), never across a genuine breath rest (Lissie L43->L44).
            if l_end < L and lyric_lines[l_end].lrc_cal_sec is not None:
                nxt_lrc = float(lyric_lines[l_end].lrc_cal_sec)
                if next_gap < 0.45 and span_end > nxt_lrc + 0.60:
                    time_cost += min(3.5, span_end - (nxt_lrc + 0.60)) * 1.4
        elif (not use_lrc) and grp[0].rough_start_sec is not None and grp[0].rough_end_sec is not None:
            # Soft global continuity tie-breaker toward non-stretched full-stem rough_words
            r_dur = float(grp[0].rough_end_sec) - float(grp[0].rough_start_sec)
            if r_dur <= 9.0:
                diff = abs(span_start - float(grp[0].rough_start_sec))
                huber = diff if diff <= 2.0 else (2.0 + (diff - 2.0) * 0.15)
                time_cost += min(3.0, huber) * 1.15
            if grp[-1].rough_start_sec is not None and grp[-1].rough_end_sec is not None:
                r_last_dur = float(grp[-1].rough_end_sec) - float(grp[-1].rough_start_sec)
                if r_last_dur <= 9.0:
                    diff_e = span_end - float(grp[-1].rough_end_sec)
                    if diff_e < 0.0:
                        d_end = -diff_e
                        huber_e = d_end if d_end <= 2.0 else (2.0 + (d_end - 2.0) * 0.15)
                        time_cost += min(3.0, huber_e) * 0.85
                    else:
                        # Sustained phrase-ending vowel tails past rough_end before a breath gap are normal.
                        d_end = max(0.0, diff_e - 1.0)
                        huber_e = d_end if d_end <= 2.0 else (2.0 + (d_end - 2.0) * 0.15)
                        time_cost += min(1.5, huber_e) * 0.35

        # Per-line bundle anchor check (blocks cramming multiple lines into one earlier island)
        if n_grp > 1:
            for ln_m in grp[1:]:
                if use_lrc:
                    anc = ln_m.lrc_cal_sec
                elif (
                    ln_m.rough_start_sec is not None
                    and ln_m.rough_end_sec is not None
                    and (float(ln_m.rough_end_sec) - float(ln_m.rough_start_sec)) <= 9.0
                ):
                    anc = ln_m.rough_start_sec
                else:
                    anc = None
                if anc is not None:
                    f_anc = float(anc)
                    if f_anc > span_end + 0.50:
                        time_cost += min(3.5, f_anc - (span_end + 0.50)) * 1.4
                    elif f_anc < span_start - 0.80:
                        time_cost += min(3.5, (span_start - 0.80) - f_anc) * 1.4

        # 4. Internal gap penalty when merging multiple islands
        bridge_pen = 0.0
        if len(isls) > 1:
            for k in range(len(isls) - 1):
                g_sec = max(0.0, isls[k + 1].start_sec - isls[k].end_sec)
                if g_sec > 0.45:
                    bridge_pen += (g_sec - 0.45) * 2.2

        # Mild preference for clean 1-to-1 splits unless calibrated LRC confirms lines share this island
        bundle_pen = (0.0 if lrc_confirms_bundle else 0.35 * max(0, n_grp - 1)) + 0.15 * max(0, len(isls) - 1)
        return rate_cost + note_cost + ac_cost + time_cost + bridge_pen + bundle_pen

    INF = 1e18
    # dp[i][j][s] where s=0 (ended on matched island), s=1 (ended on skipped island)
    dp = [[[INF, INF] for _ in range(M + 1)] for _ in range(L + 1)]
    parent: Dict[Tuple[int, int, int], Tuple[int, int, int]] = {}
    dp[0][0][0] = 0.0

    for j in range(1, M + 1):
        isl = islands[j - 1]
        isl_dur = max(0.20, isl.end_sec - isl.start_sec)
        max_nb = isl_max_nb[j - 1]
        # Affine skip penalties: evaluate strictly on hard argmax speech (P>=0.50) so soft
        # fallback text (0.25<=P<0.50) on solo/reverb bleed never inflates skip_cost.
        is_voc = isl_is_vocalize[j - 1]
        hard_sp = isl.hard_speech_frames
        hard_len = len(isl.hard_decoded_text)
        is_dead = (isl.speech_frames == 0 and max_nb < 0.06)
        is_weak = (hard_sp <= 1 or hard_len <= 1)
        is_strong_speech = (hard_sp >= 6 and hard_len >= 4)
        if is_voc or is_dead:
            skip_open, skip_ext = 0.25, 0.08 * isl_dur
        elif is_weak:
            skip_open, skip_ext = 0.75, 0.22 * isl_dur
        elif is_strong_speech:
            skip_open, skip_ext = 5.50, 1.10 * isl_dur
        else:
            skip_open, skip_ext = 3.50, 0.90 * isl_dur

        for i in range(0, L + 1):
            # Transition 1: Skip island j-1 (affine gap)
            c_open = dp[i][j - 1][0] + skip_open + skip_ext
            c_ext = dp[i][j - 1][1] + skip_ext
            if c_open <= c_ext and c_open < dp[i][j][1]:
                dp[i][j][1] = c_open
                parent[(i, j, 1)] = (i, j - 1, 0)
            elif c_ext < dp[i][j][1]:
                dp[i][j][1] = c_ext
                parent[(i, j, 1)] = (i, j - 1, 1)

            if i == 0:
                continue

            # Transition 2: Unified block match (1..6 lines -> 1..4 consecutive islands)
            for q in range(max(0, j - 4), j):
                sub_isls = islands[q:j]
                span_dur = sub_isls[-1].end_sec - sub_isls[0].start_sec
                if len(sub_isls) > 1:
                    max_int_gap = max(
                        max(0.0, islands[k + 1].start_sec - islands[k].end_sec)
                        for k in range(q, j - 1)
                    )
                    max_span_dur = 18.5 if max_int_gap < 0.12 else 16.0
                    if span_dur > max_span_dur:
                        continue
                    # Speech-wall guard: never prepend/append a dead or monovocalic island onto a speech block
                    any_sp = any(
                        islands[k].speech_frames >= 2 and not isl_is_vocalize[k]
                        for k in range(q, j)
                    )
                    if any_sp:
                        if (sub_isls[0].speech_frames == 0 and isl_max_nb[q] < 0.15) or isl_is_vocalize[q]:
                            continue
                        if (sub_isls[-1].speech_frames == 0 and isl_max_nb[j - 1] < 0.10) or isl_is_vocalize[j - 1]:
                            continue
                    # Allow up to 2.8s mid-phrase pause for a single line (e.g. Citizen L00 2.41s pause)
                    if max_int_gap > 2.8:
                        continue
                else:
                    max_int_gap = 0.0

                max_lines = 6 if span_dur >= 2.0 else 1
                if len(sub_isls) > 1 and max_int_gap > 0.65:
                    # Multi-line legato blocks only bridge tight breath/wordless splits (<= 0.65s)
                    max_lines = 1

                for p in range(max(0, i - max_lines), i):
                    n_grp = i - p
                    grp_syls = max(1, sum(ln.est_syllables for ln in lyric_lines[p:i]))
                    dur_per_syl = max(0.20, span_dur) / float(grp_syls)
                    # Hard physical anti-cram floor (0.55s/line allows punchy pop-punk callouts)
                    if (grp_syls >= 6 and dur_per_syl < 0.09) or (n_grp >= 3 and (span_dur / float(n_grp)) < 0.55):
                        continue
                    span_cost = _island_span_cost(p, i, q, j)
                    # Two-sided contiguous boundary mid-line wall guard (prev_s == 0 only, i.e.
                    # zero skipped islands between islands[q-1] and islands[q]):
                    # - Never interferes when islands[q-1] was skipped as a bridge/outro (prev_s == 1).
                    # - Wall too LATE (gap < 0.12 zero-gap cut): line p already began >250ms inside isl q-1.
                    # - Wall too EARLY (gap < 0.35 zero-gap or tight mid-line breath): line p doesn't begin
                    #   until >900ms inside isl q, meaning isl q's head is still line p-1's tail.
                    wall_pen = 0.0
                    if p > 0 and q > 0 and not isl_is_vocalize[q] and not isl_is_vocalize[q - 1]:
                        b_gap = max(0.0, islands[q].start_sec - islands[q - 1].end_sec)
                        if b_gap < 0.35:
                            cur_ln = lyric_lines[p]
                            if use_lrc:
                                cur_anc = cur_ln.lrc_cal_sec
                            elif (
                                cur_ln.rough_start_sec is not None
                                and cur_ln.rough_end_sec is not None
                                and (float(cur_ln.rough_end_sec) - float(cur_ln.rough_start_sec)) <= 9.0
                            ):
                                cur_anc = cur_ln.rough_start_sec
                            else:
                                cur_anc = None
                            if cur_anc is not None:
                                fa = float(cur_anc)
                                prev_s_t = islands[q - 1].start_sec
                                prev_e_t = islands[q - 1].end_sec
                                cur_s_t = islands[q].start_sec
                                cur_e_t = islands[q].end_sec
                                if b_gap < 0.12 and (prev_s_t + 0.50) < fa < (prev_e_t - 0.25):
                                    wall_pen = 14.0
                                elif cur_s_t < (fa - 0.90) and fa < (cur_e_t - 0.30):
                                    wall_pen = 14.0

                    for prev_s in (0, 1):
                        prev_c = dp[p][q][prev_s]
                        if prev_c >= INF * 0.5:
                            continue
                        cand = prev_c + span_cost + (wall_pen if prev_s == 0 else 0.0)
                        if cand < dp[i][j][0]:
                            dp[i][j][0] = cand
                            parent[(i, j, 0)] = (p, q, prev_s)

    end_s = 0 if dp[L][M][0] <= dp[L][M][1] else 1
    if dp[L][M][end_s] >= INF * 0.5:
        return [], list(range(M))

    assignments: List[Tuple[List[int], List[int]]] = []
    skipped: List[int] = []
    ci, cj, cs = L, M, end_s
    while cj > 0 or ci > 0:
        pi, pj, ps = parent[(ci, cj, cs)]
        if pi == ci and pj == cj - 1:
            skipped.append(cj - 1)
        elif pi < ci and pj < cj:
            assignments.append((list(range(pi, ci)), list(range(pj, cj))))
        ci, cj, cs = pi, pj, ps

    assignments.reverse()
    skipped.reverse()
    return assignments, skipped


def _clamp_monotonic_words(
    aligned: List[AlignedWord],
    min_dur: float = 0.04,
) -> List[AlignedWord]:
    """Ensure strictly monotonic non-overlapping word bounds across sandbox boundaries."""
    if len(aligned) < 2:
        return aligned
    out = list(aligned)
    for i in range(len(out) - 1):
        cur = out[i]
        nxt = out[i + 1]
        if cur.end_sec > nxt.start_sec + 1e-4:
            new_cur_end = max(cur.start_sec + min_dur, nxt.start_sec)
            out[i] = AlignedWord(
                word=cur.word,
                start_sec=cur.start_sec,
                end_sec=new_cur_end,
                confidence=cur.confidence,
                syllable_spans=cur.syllable_spans,
            )
            if nxt.start_sec < new_cur_end:
                out[i + 1] = AlignedWord(
                    word=nxt.word,
                    start_sec=new_cur_end,
                    end_sec=max(nxt.end_sec, new_cur_end + min_dur),
                    confidence=nxt.confidence,
                    syllable_spans=nxt.syllable_spans,
                )
    return out


def run_english_phrase_sandbox_alignment(
    lead_vocal_wav: Path,
    words: List[LyricWord],
    cfg: PipelineConfig,
    raw_notes: Optional[List[RawNote]] = None,
    pitch_track=None,
) -> Tuple[List[AlignedWord], List[Tuple[float, float]], dict]:
    """Opt-in English alignment: 2D line-to-island matching + emission-sliced CTC sandboxes.

    Returns (aligned_words, skipped_spans, sandbox_diagnostics).
    """
    if not words:
        return [], [], {"enabled": True, "lrc_mode": "plain", "total_islands": 0, "skipped_islands": [], "lines": []}

    import torch

    print(f"[Stage 3A - Sandbox] Running dual-context MMS_FA emissions + 2D phrase-sandbox alignment on {len(words)} words...")
    (
        log_probs,
        full_log_probs,
        sec_per_frame,
        char_to_id,
        labels,
        audio_dur,
        mono,
        sr,
        rough_words,
        tokenizer,
        aligner,
    ) = _extract_emissions_and_baseline(lead_vocal_wav, words, cfg, raw_notes=raw_notes)

    # Group words into ordered lyric lines before slicing so legato sub-splits align to line starts
    rough_by_idx = {aw.word.index: aw for aw in rough_words}
    grouped_w: Dict[int, List[int]] = {}
    for idx_w, w in enumerate(words):
        grouped_w.setdefault(w.line_index, []).append(idx_w)

    lyric_lines: List[_LyricLine] = []
    for li in sorted(grouped_w.keys()):
        w_idxs = grouped_w[li]
        l_words = [words[k] for k in w_idxs]
        l_rough = [rough_by_idx[words[k].index] for k in w_idxs if words[k].index in rough_by_idx]
        r_start = l_rough[0].start_sec if l_rough else None
        r_end = l_rough[-1].end_sec if l_rough else None
        r_conf = (sum(a.confidence for a in l_rough) / float(len(l_rough))) if l_rough else 0.0
        target_chars = "".join(re.sub(r"[^a-z]", "", w.align_token.lower()) for w in l_words)
        target_vowels = "".join(c for c in target_chars if c in "aeiouy")
        lyric_lines.append(
            _LyricLine(
                line_index=li,
                word_indices=w_idxs,
                words=l_words,
                est_syllables=sum(max(1, w.syllables) for w in l_words),
                target_chars=target_chars,
                target_vowels=target_vowels,
                lrc_raw_sec=l_words[0].line_start_sec,
                lrc_cal_sec=None,
                rough_start_sec=r_start,
                rough_end_sec=r_end,
                rough_conf=r_conf,
                text_preview=" ".join(w.display for w in l_words[:6]),
            )
        )

    rough_anchors = [
        float(ln.rough_start_sec)
        for ln in lyric_lines
        if (
            ln.rough_start_sec is not None
            and ln.rough_end_sec is not None
            and (float(ln.rough_end_sec) - float(ln.rough_start_sec)) <= 9.0
        )
    ]
    islands = _build_phrase_islands(
        raw_notes=raw_notes,
        mono=mono,
        sr=sr,
        log_probs=log_probs,
        sec_per_frame=sec_per_frame,
        labels=labels,
        audio_dur=audio_dur,
        line_anchors=rough_anchors,
        anchors_are_lrc=False,
    )

    lrc_mode, lrc_offset, lrc_mad = _calibrate_lrc_lines(lyric_lines, islands)
    if lrc_mode in ("calibrated", "calibrated_onset_fallback"):
        lrc_anchors = [float(ln.lrc_cal_sec) for ln in lyric_lines if ln.lrc_cal_sec is not None]
        if lrc_anchors:
            # Re-slice on CPU (<5 ms, zero GPU work) so legato cuts align to calibrated LRC boundaries
            islands = _build_phrase_islands(
                raw_notes=raw_notes,
                mono=mono,
                sr=sr,
                log_probs=log_probs,
                sec_per_frame=sec_per_frame,
                labels=labels,
                audio_dur=audio_dur,
                line_anchors=lrc_anchors,
                anchors_are_lrc=True,
            )
    match_lines = lyric_lines
    reflow_word_line: Dict[int, int] = {}
    if lrc_mode in ("plain", "soft_fallback_plain"):
        match_lines, reflow_word_line = _reflow_plain_lyric_lines(lyric_lines, islands, rough_by_idx, words)

    assignments, skipped_idxs = _match_lines_to_islands_2d(
        lyric_lines=match_lines,
        islands=islands,
        log_probs=log_probs,
        sec_per_frame=sec_per_frame,
        char_to_id=char_to_id,
        lrc_mode=lrc_mode,
        lrc_mad=lrc_mad,
    )

    if not assignments:
        print("[Stage 3A - Sandbox] 2D matcher returned no assignments; falling back to full-stem MMS_FA.")
        return rough_words, [], {
            "enabled": True,
            "fallback": "full_stem_mms_fa",
            "lrc_mode": lrc_mode,
            "lrc_calibration_offset_sec": lrc_offset,
            "lrc_calibration_mad_sec": lrc_mad,
            "total_islands": len(islands),
            "skipped_islands": [],
            "lines": [],
        }

    # Step 4: Walled-garden local CTC Viterbi alignment strictly inside each sandbox's emission slice
    em_chunk_t = torch.from_numpy(log_probs)
    em_full_t = torch.from_numpy(full_log_probs)
    n_frames = int(em_chunk_t.shape[0])
    sandbox_words: List[AlignedWord] = list(rough_words)
    line_diags: List[dict] = []
    word_box_meta: Dict[int, Tuple[List[int], Tuple[float, float]]] = {}
    n_ok_boxes = 0

    for a_idx, (l_idxs, isl_idxs) in enumerate(assignments):
        first_isl = islands[isl_idxs[0]]
        last_isl = islands[isl_idxs[-1]]

        # Compute non-overlapping ±150ms RMS-padded sandbox bounds clamped at neighbor breath midpoints
        prev_bound = 0.0
        if a_idx > 0:
            prev_last_isl = islands[assignments[a_idx - 1][1][-1]]
            prev_bound = 0.5 * (prev_last_isl.end_sec + first_isl.start_sec)
        next_bound = audio_dur
        if (a_idx + 1) < len(assignments):
            next_first_isl = islands[assignments[a_idx + 1][1][0]]
            next_bound = 0.5 * (last_isl.end_sec + next_first_isl.start_sec)

        win_start = max(0.0, prev_bound, first_isl.rms_start_sec - 0.15)
        win_end = min(audio_dur, next_bound, last_isl.rms_end_sec + 0.15)
        if win_end <= win_start + 0.08:
            win_start = max(0.0, first_isl.start_sec - 0.10)
            win_end = min(audio_dur, last_isl.end_sec + 0.10)

        grp_w_indices: List[int] = []
        for li in l_idxs:
            grp_w_indices.extend(match_lines[li].word_indices)
        grp_words = [words[k] for k in grp_w_indices]
        sub_tokens = tokenizer([w.align_token for w in grp_words])
        min_needed = sum(len(t) for t in sub_tokens) + len(sub_tokens) + 2

        f0 = max(0, min(n_frames - 1, int(np.floor(win_start / sec_per_frame))))
        f1 = max(f0 + 1, min(n_frames, int(np.ceil(win_end / sec_per_frame))))
        if (f1 - f0) <= min_needed:
            pad_f = int(np.ceil(0.50 / sec_per_frame))
            f0 = max(0, int(np.floor(prev_bound / sec_per_frame)), f0 - pad_f)
            f1 = min(n_frames, int(np.ceil(next_bound / sec_per_frame)), f1 + pad_f)

        # Use 24s-chunked emissions for speech-active sandboxes, seamless full-stem for belted zero-speech
        # sandboxes so chunk-splice seams never distort sustained high chorus notes.
        box_speech = sum(islands[ii].speech_frames for ii in isl_idxs)
        src_em = em_chunk_t if box_speech >= 2 else em_full_t

        box_aligned: Optional[List[AlignedWord]] = None
        if (f1 - f0) > min_needed:
            try:
                sub_spans = aligner(src_em[f0:f1], sub_tokens)
                local_aligned: List[AlignedWord] = []
                for w_obj, spans in zip(grp_words, sub_spans):
                    if not spans:
                        continue
                    s_sec = (spans[0].start + f0) * sec_per_frame
                    e_sec = (spans[-1].end + f0) * sec_per_frame
                    tot_f = sum(max(1, sp.end - sp.start) for sp in spans)
                    avg_sc = sum(sp.score * max(1, sp.end - sp.start) for sp in spans) / float(tot_f)
                    local_aligned.append(
                        AlignedWord(
                            word=w_obj,
                            start_sec=float(s_sec),
                            end_sec=float(e_sec),
                            confidence=float(avg_sc),
                        )
                    )
                if len(local_aligned) == len(grp_words):
                    box_aligned = local_aligned
                    n_ok_boxes += 1
            except Exception as exc:
                print(f"          [Sandbox] Box {a_idx + 1} local Viterbi fallback ({exc})")

        if box_aligned is not None:
            for k_idx, aw_new in zip(grp_w_indices, box_aligned):
                if k_idx in reflow_word_line and aw_new.word.line_index != reflow_word_line[k_idx]:
                    aw_new = AlignedWord(
                        word=dc_replace(aw_new.word, line_index=reflow_word_line[k_idx]),
                        start_sec=aw_new.start_sec,
                        end_sec=aw_new.end_sec,
                        confidence=aw_new.confidence,
                        syllable_spans=aw_new.syllable_spans,
                    )
                sandbox_words[k_idx] = aw_new

        for k_idx in grp_w_indices:
            word_box_meta[k_idx] = (list(isl_idxs), (round(win_start, 3), round(win_end, 3)))

    sandbox_words = _clamp_monotonic_words(sandbox_words)
    for ln in lyric_lines:
        ln_aws = [sandbox_words[k] for k in ln.word_indices]
        ln_isls: List[int] = []
        w_starts: List[float] = []
        w_ends: List[float] = []
        for k in ln.word_indices:
            if k in word_box_meta:
                for ii in word_box_meta[k][0]:
                    if ii not in ln_isls:
                        ln_isls.append(ii)
                w_starts.append(word_box_meta[k][1][0])
                w_ends.append(word_box_meta[k][1][1])
        al_st = ln_aws[0].start_sec if ln_aws else (min(w_starts) if w_starts else 0.0)
        al_en = ln_aws[-1].end_sec if ln_aws else (max(w_ends) if w_ends else 0.0)
        avg_c = (sum(a.confidence for a in ln_aws) / float(len(ln_aws))) if ln_aws else 0.0
        drift = round(al_st - ln.lrc_cal_sec, 3) if ln.lrc_cal_sec is not None else None
        line_diags.append(
            {
                "line_index": ln.line_index,
                "text_preview": ln.text_preview,
                "word_count": len(ln.words),
                "est_syllables": ln.est_syllables,
                "lrc_raw_sec": round(ln.lrc_raw_sec, 3) if ln.lrc_raw_sec is not None else None,
                "lrc_calibrated_sec": round(ln.lrc_cal_sec, 3) if ln.lrc_cal_sec is not None else None,
                "matched_island_indices": ln_isls,
                "sandbox_window_sec": [
                    min(w_starts) if w_starts else round(al_st, 3),
                    max(w_ends) if w_ends else round(al_en, 3),
                ],
                "aligned_start_sec": round(al_st, 3),
                "aligned_end_sec": round(al_en, 3),
                "phrase_drift_delta_sec": drift,
                "avg_word_confidence": round(avg_c, 3),
            }
        )

    skipped_spans: List[Tuple[float, float]] = []
    skipped_diags: List[dict] = []
    for si in skipped_idxs:
        isl = islands[si]
        skipped_spans.append((isl.start_sec, isl.end_sec))
        skipped_diags.append(
            {
                "island_index": isl.index,
                "start_sec": round(isl.start_sec, 3),
                "end_sec": round(isl.end_sec, 3),
                "duration_sec": round(isl.end_sec - isl.start_sec, 3),
                "note_count": isl.note_count,
                "speech_frames": isl.speech_frames,
            }
        )

    print(
        f"          [Stage 3A - Sandbox] Aligned {n_ok_boxes}/{len(assignments)} sandbox(es) across "
        f"{len(islands)} island(s) ({len(skipped_idxs)} skipped, lrc_mode={lrc_mode}, "
        f"offset={lrc_offset if lrc_offset is not None else 'n/a'})."
    )

    diagnostics = {
        "enabled": True,
        "lrc_mode": lrc_mode,
        "lrc_calibration_offset_sec": lrc_offset,
        "lrc_calibration_mad_sec": lrc_mad,
        "total_islands": len(islands),
        "skipped_islands": skipped_diags,
        "lines": line_diags,
    }
    return sandbox_words, skipped_spans, diagnostics
