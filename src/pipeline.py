"""CLI entrypoint for UTAScribe v3.0 (Local GPU Acoustic & Hybrid Expression Engine)."""
from __future__ import annotations

import argparse
from dataclasses import asdict, is_dataclass
import json
from pathlib import Path
import time

from .config import UTASCRIBE_VERSION, PipelineConfig
from .lyrics import parse_english_lyrics
from .stage1_separate import measure_integrated_lufs, separate_and_clean_vocals
from .stage2_expression import (
    build_svp_expression_points,
    build_ustx_expression_curves,
    extract_expression_track,
)
from .stage2_tempo_pitch import extract_pitch_and_notes, extract_tempo_map
from .stage3_align import (
    cross_reference_lyrics_and_notes,
    lock_fcpe_voicing_onsets,
    refine_pcenter_word_onsets,
    run_mms_forced_alignment,
)
from .stage4_svp import ticks_to_blicks, write_svp
from .stage4_ustx import build_dyn_curve, build_pitd_curve, write_legacy_ust, write_ustx


def _wav_duration_ms(wav_path: Path) -> float:
    if not wav_path.exists():
        return 0.0
    import soundfile as sf

    info = sf.info(str(wav_path))
    return (info.frames / float(info.samplerate)) * 1000.0


def run_pipeline(song_path: Path, lyrics_path: Path, cfg: PipelineConfig) -> Path:

    # v4.0.0-alpha39: Auto-switch to Japanese mode if lyrics contain Kana/Kanji while 'en' is selected
    if getattr(cfg, "vocal_language", "en") == "en" and lyrics_path and Path(lyrics_path).exists():
        try:
            import re as _re_ja
            _sample_lrc = Path(lyrics_path).read_text(encoding="utf-8", errors="ignore")
            if len(_re_ja.findall(r"[\u3040-\u30ff\u4e00-\u9fff]", _sample_lrc)) >= 3:
                cfg.vocal_language = "ja"
                print("          [Lyrics] Auto-detected Japanese Kana/Kanji script -> switching vocal_language to 'ja'.")
        except Exception:
            pass
    # v4.0.0: Isolated Japanese mode check (no-op for English)
    if getattr(cfg, "vocal_language", "en") == "ja":
        try:
            from .stage3_japanese import detect_japanese_checkpoint_status
            _jp_ok, _jp_status = detect_japanese_checkpoint_status()
            print(f"          [Stage 3-JA] Isolated Japanese mode active ({_jp_status}).")
        except Exception:
            pass
    t0 = time.perf_counter()
    from .config import safe_project_slug
    base_project_name = safe_project_slug(song_path.stem)
    use_hubertfa = getattr(cfg, "lyric_aligner", "mms_fa") == "hubertfa"
    project_name = f"{base_project_name}_HubertFA" if use_hubertfa else base_project_name
    work_dir = cfg.output_dir / project_name
    work_dir.mkdir(parents=True, exist_ok=True)

    # When running experimental HubertFA in its own folder, reuse cached Stage 1 stems from the base MMS_FA folder if present
    if use_hubertfa:
        base_dir = cfg.output_dir / base_project_name
        if base_dir.exists():
            import shutil
            for fname in ("lead_dry.wav", "lead_align.wav", "off_vocal.wav", "off_vocal_pure.wav"):
                src_f = base_dir / fname
                dst_f = work_dir / fname
                if src_f.exists() and not dst_f.exists():
                    try:
                        shutil.copy2(src_f, dst_f)
                    except Exception:
                        pass
            base_stems = base_dir / "stems"
            if base_stems.exists():
                dst_stems = work_dir / "stems"
                dst_stems.mkdir(parents=True, exist_ok=True)
                for pattern in ("stage1_*.stamp", "raw_vocals.wav", "*game*.json"):
                    for sf_path in base_stems.glob(pattern):
                        dst_sf = dst_stems / sf_path.name
                        if sf_path.is_file() and not dst_sf.exists():
                            try:
                                shutil.copy2(sf_path, dst_sf)
                            except Exception:
                                pass

    print(f"=== UTAScribe v{UTASCRIBE_VERSION}: {project_name} ===")
    raw_lyrics = lyrics_path.read_text(encoding="utf-8")
    is_japanese = getattr(cfg, "vocal_language", "en") == "ja"
    jp_moras = []
    if is_japanese:
        from .stage3_japanese import tokenize_japanese_moras
        jp_moras = tokenize_japanese_moras(raw_lyrics)
        if not jp_moras:
            raise ValueError(f"No valid Japanese lyrics/moras found in {lyrics_path}")
        print(f"[Lyrics-JA] Parsed {len(jp_moras)} moras from {lyrics_path.name}.")
        words = []
    else:
        words = parse_english_lyrics(raw_lyrics)
        if not words:
            raise ValueError(f"No valid English words found in {lyrics_path}")
        print(f"[Lyrics] Parsed {len(words)} words ({sum(w.syllables for w in words)} est. syllables).")

    # Stage 1: Separation & De-Echo / De-Reverb (+ consonant-preserved alignment stem)
    stems = separate_and_clean_vocals(song_path, work_dir, cfg)

    # Stage 2A/2B: Tempo map + Neural F0 (FCPE CUDA -> SwiftF0 fallback) + 180 ms vibrato segmentation
    time_axis = extract_tempo_map(song_path, cfg, fallback_wav=stems.off_vocal_wav)
    pitch_track, raw_notes = extract_pitch_and_notes(stems.lead_dry_wav, cfg)
    note_extractor_used = "heuristic"
    if getattr(cfg, "note_extractor", "heuristic") in ("game_large", "game_small"):
        try:
            from .stage2_game import extract_notes_with_game, recover_game_phrase_end_holds

            print(f"[Stage 2B] Extracting singing MIDI notes with OpenVPI {cfg.note_extractor} (ONNX)...")
            game_notes = extract_notes_with_game(
                stems.lead_dry_wav,
                cfg,
                variant=cfg.note_extractor,
                language=getattr(cfg, "game_language", "en"),
                cache_dir=work_dir / "stems",
            )
            if game_notes:
                raw_notes = game_notes
                note_extractor_used = cfg.note_extractor
                print(f"[Stage 2B] OpenVPI {cfg.note_extractor} extracted {len(raw_notes)} singing notes.")
                if not is_japanese:
                    # Recover loud continuously voiced FCPE holds dropped early by GAME before >=1.5s rests.
                    # Scoped strictly to English so Japanese onset-first mora-to-note DP remains 100% isolated.
                    raw_notes, _rec_tails = recover_game_phrase_end_holds(raw_notes, pitch_track, cfg)
                    if _rec_tails > 0:
                        print(f"[Stage 2B] Recovered {_rec_tails} sustained phrase-end vocal hold(s) via FCPE.")
            else:
                print("[Stage 2B] OpenVPI GAME returned 0 notes; falling back to classic F0 heuristic slicer.")
        except Exception as exc:
            print(f"[Stage 2B] OpenVPI GAME fallback ({exc}); using classic F0 heuristic slicer.")

    # Stage 2C (CPU WORLD D4C) + Stage 3 (GPU Forced Alignment) run concurrently
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=1) as _expr_pool:
        _expr_future = _expr_pool.submit(extract_expression_track, stems.lead_dry_wav, pitch_track, cfg)

        # Stage 3: GPU Forced Alignment (EN) or Isolated Mora Mapping (JA)
        align_wav = stems.lead_dry_wav
        pcenter_shifted = 0
        fcpe_onsets_locked = 0
        lyric_aligner_fallback_reason = None
        phrase_sandbox_diag = None

        if is_japanese:
            from .stage3_align import AlignedNote
            from .stage3_japanese import (
                build_japanese_aligned_notes,
                build_japanese_notes_onset_first,
                cap_japanese_note_holds,
                sanitize_japanese_notes,
                tokenize_japanese_words_and_moras,
            )

            aligned_words = []
            flags = []
            jp_words, jp_word_mora_groups = tokenize_japanese_words_and_moras(raw_lyrics)
            jp_ctc_emissions = None
            try:
                try:
                    rough_jp, jp_ctc_emissions = run_mms_forced_alignment(
                        align_wav,
                        jp_words,
                        cfg,
                        raw_notes=raw_notes,
                        pitch_track=pitch_track,
                        return_emissions=True,
                    )
                    if rough_jp:
                        aligned_words = rough_jp
                except Exception as mms_exc:
                    lyric_aligner_fallback_reason = f"mms_anchor_skipped: {mms_exc}"
                    print(f"[Stage 3-JA] MMS_FA CTC emissions unavailable ({mms_exc}); running pure onset-first DP.")

                lyric_aligner_used = "japanese_onset_ctc_dp" if jp_ctc_emissions is not None else "japanese_onset_first_dp"
                aligned_notes, flags = build_japanese_notes_onset_first(
                    jp_word_mora_groups,
                    aligned_words,
                    raw_notes,
                    time_axis,
                    AlignedNote,
                    ctc_emissions=jp_ctc_emissions,
                )
                if not aligned_notes:
                    raise RuntimeError("Onset-first DP returned 0 aligned Japanese notes")
            except Exception as exc:
                lyric_aligner_fallback_reason = str(exc)
                lyric_aligner_used = "japanese_mora_alpha"
                print(f"[Stage 3-JA] Onset-first DP fallback to LRC note-mapper ({exc})")
                aligned_notes = build_japanese_aligned_notes(jp_moras, raw_notes, time_axis, AlignedNote)

            aligned_notes = cap_japanese_note_holds(aligned_notes, time_axis)
            _stem_dur_sec = (_wav_duration_ms(stems.off_vocal_wav) / 1000.0) if stems.off_vocal_wav.exists() else None
            aligned_notes = sanitize_japanese_notes(aligned_notes, time_axis, audio_duration_sec=_stem_dur_sec)
            print(f"[Stage 3-JA] ({lyric_aligner_used}) Mapped {len(jp_moras)} moras ({len(jp_words)} words) -> {len(aligned_notes)} SynthV romaji notes.")
        else:
            lyric_aligner_used = "mms_wav2vec2"
            skipped_spans = None
            if getattr(cfg, "phrase_sandbox_align", True):
                from .stage3_sandbox import run_english_phrase_sandbox_alignment

                aligned_words, skipped_spans, phrase_sandbox_diag = run_english_phrase_sandbox_alignment(
                    align_wav,
                    words,
                    cfg,
                    raw_notes=raw_notes,
                    pitch_track=pitch_track,
                )
                rough_words = aligned_words
                lyric_aligner_used = "mms_phrase_sandbox"
            else:
                rough_words = run_mms_forced_alignment(align_wav, words, cfg, raw_notes=raw_notes, pitch_track=pitch_track)
                aligned_words = rough_words
                if getattr(cfg, "lyric_aligner", "hubertfa") == "hubertfa" and rough_words:
                    try:
                        from .stage3_hubertfa import run_hubertfa_lyric_alignment

                        # v3.8.1: Feed clean dry vocal (lead_dry.wav) to HubertFA rather than the 18%-reverb
                        # lead_align.wav stem so its power-curve edge detector gets crisp vowel/consonant edges.
                        aligned_words = run_hubertfa_lyric_alignment(stems.lead_dry_wav, words, rough_words, cfg)
                        lyric_aligner_used = "hubertfa_en_v2"
                    except Exception as exc:
                        lyric_aligner_fallback_reason = str(exc)
                        print(f"[Stage 3 - HubertFA] Fallback to MMS_FA ({exc})")
                        aligned_words = rough_words
            # v3.8.1: Skip MMS_FA's P-center onset shift when HubertFA already aligned exact phonemes
            if cfg.enable_pcenter_snap and aligned_words and lyric_aligner_used != "hubertfa_en_v2":
                aligned_words, pcenter_shifted = refine_pcenter_word_onsets(
                    aligned_words, stems.lead_dry_wav, pitch_track, cfg
                )
            if getattr(cfg, "enable_fcpe_onset_lock", True) and aligned_words:
                aligned_words, fcpe_onsets_locked = lock_fcpe_voicing_onsets(
                    aligned_words, pitch_track, cfg
                )
            aligned_notes, flags = cross_reference_lyrics_and_notes(
                raw_notes,
                aligned_words,
                time_axis,
                cfg,
                pitch_track=pitch_track,
                skipped_spans=skipped_spans,
            )
        expr_track = _expr_future.result()

    # Stage 4: Smooth Pitch + 4-Lane Human Expression Envelopes + .ustx / .svp Export
    print("[Stage 4] Building pitd + 4-lane human expression curves and writing project file(s)...")
    pitd_xs, pitd_ys = build_pitd_curve(pitch_track, aligned_notes, time_axis, cfg)
    dyn_xs, dyn_ys = build_dyn_curve(pitch_track, aligned_notes, time_axis, cfg)
    ustx_extra_curves = build_ustx_expression_curves(expr_track, aligned_notes, time_axis, cfg)

    off_vocal_ms = _wav_duration_ms(stems.off_vocal_wav)
    off_vocal_arg = stems.off_vocal_wav if stems.off_vocal_wav.exists() else None
    off_vocal_lufs = measure_integrated_lufs(stems.off_vocal_wav) if off_vocal_arg else None
    backing_arg = stems.backing_vocals_wav if (stems.backing_vocals_wav and stems.backing_vocals_wav.exists()) else None
    backing_ms = _wav_duration_ms(backing_arg) if backing_arg else 0.0

    ustx_path = work_dir / f"{project_name}.ustx"
    write_ustx(
        output_ustx=ustx_path,
        project_name=project_name,
        notes=aligned_notes,
        pitd_xs=pitd_xs,
        pitd_ys=pitd_ys,
        time_axis=time_axis,
        cfg=cfg,
        off_vocal_wav=off_vocal_arg,
        off_vocal_duration_ms=off_vocal_ms,
        dyn_xs=dyn_xs,
        dyn_ys=dyn_ys,
        extra_curves=ustx_extra_curves,
    )

    svp_path = None
    svp_expr_counts = {}
    if cfg.export_svp:
        svp_expr_pts = build_svp_expression_points(
            expr_track, aligned_notes, time_axis, cfg, ticks_to_blicks
        )
        svp_expr_counts = {k: len(v) // 2 for k, v in svp_expr_pts.items() if v}
        svp_path = work_dir / f"{project_name}.svp"
        write_svp(
            output_svp=svp_path,
            project_name=project_name,
            notes=aligned_notes,
            pitd_xs=pitd_xs,
            pitd_ys=pitd_ys,
            time_axis=time_axis,
            cfg=cfg,
            off_vocal_wav=off_vocal_arg,
            off_vocal_duration_ms=off_vocal_ms,
            expression_points=svp_expr_pts,
            off_vocal_lufs=off_vocal_lufs,
            backing_vocals_wav=backing_arg,
            backing_vocals_duration_ms=backing_ms,
        )
        print(f"          Also exported Synthesizer V Studio 2 Hybrid project: {svp_path}")

    if cfg.export_legacy_ust:
        ust_path = work_dir / f"{project_name}.ust"
        write_legacy_ust(ust_path, project_name, aligned_notes, time_axis)
        print(f"          Also exported legacy UST: {ust_path}")

    adlibs_retained = sum(1 for n in aligned_notes if n.word_index < 0)
    report_path = work_dir / "alignment_report.json"
    report = {
        "utascribe_version": UTASCRIBE_VERSION,
        "project": project_name,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "primary_bpm": round(float(getattr(time_axis, "primary_bpm", time_axis.tempos[0].bpm)), 2),
        "beat_backend": getattr(time_axis, "backend", "beat_this"),
        "tempo_regime": getattr(time_axis, "regime", "constant"),
        "tempo_coherence": getattr(time_axis, "coherence", None),
        "dominant_meter": getattr(time_axis, "dominant_meter", "4/4"),
        "tempo_points": len(time_axis.tempos),
        "f0_backend": pitch_track.backend,
        "note_extractor": note_extractor_used,
        "lyric_aligner": lyric_aligner_used,
        "lyric_aligner_fallback_reason": lyric_aligner_fallback_reason,
        "expression_backend": expr_track.backend if expr_track else "disabled",
        "expression_strength": cfg.expression_strength if cfg.enable_human_expression else 0.0,
        "deecho_enabled": cfg.use_deecho_model and (not cfg.skip_dereverb),
        "pcenter_words_snapped": pcenter_shifted,
        "fcpe_onsets_locked": fcpe_onsets_locked,
        "off_vocal_lufs": round(off_vocal_lufs, 2) if off_vocal_lufs is not None else None,
        "backing_track_exported": bool(backing_arg and getattr(cfg, "export_backing_track", True)),
        "consonant_align_stem": align_wav.name,
        "exported_svp": str(svp_path.name) if svp_path else None,
        "svp_expression_points": svp_expr_counts,
        "ustx_extra_curves": {k: len(v[0]) for k, v in ustx_extra_curves.items()},
        "total_words": len(jp_moras) if is_japanese else len(words),
        "aligned_words": min(len(jp_moras), sum(1 for n in aligned_notes if (n.lyric or "").strip() not in ("+", ""))) if is_japanese else len(aligned_words),
        "total_notes": len(aligned_notes),
        "adlibs_retained": adlibs_retained,
        "pitd_points": len(pitd_xs),
        "dyn_points": len(dyn_xs),
        "flagged_count": len(flags),
        "flags": [asdict(f) if is_dataclass(f) else f for f in flags],
    }
    if phrase_sandbox_diag is not None:
        report["phrase_sandbox"] = phrase_sandbox_diag
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n[DONE] Created OpenUTAU project: {ustx_path}")
    if svp_path:
        print(f"       Created SynthV project:   {svp_path} (Hybrid AI Base + Human Envelope)")
    print(
        f"       Alignment audit report:   {report_path} "
        f"({len(flags)} flagged, {pcenter_shifted} P-center snapped, f0={pitch_track.backend})"
    )
    print(f"       Total runtime:            {report['elapsed_sec']}s")
    return ustx_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=f"UTAScribe v{UTASCRIBE_VERSION}: Local GPU Song + Lyrics -> OpenUTAU (.ustx) & SynthV Studio 2 (.svp)"
    )
    parser.add_argument("song", type=Path, help="Input song (.mp3, .wav, .flac, .m4a)")
    parser.add_argument("lyrics", type=Path, help="Plain English lyrics (.txt)")
    parser.add_argument("--out", type=Path, default=Path("output"), help="Output directory")
    parser.add_argument("--f0-backend", choices=["auto", "fcpe", "swiftf0"], default="auto", help="F0 backend (default: auto -> FCPE CUDA then SwiftF0)")
    parser.add_argument("--lyric-aligner", choices=["mms_fa", "hubertfa"], default="mms_fa", help="Stage 3 lyric aligner (default: mms_fa stable)")
    parser.add_argument(
        "--phrase-sandbox",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="English 2D island-to-line matcher + emission-sliced CTC sandbox (default: on; pass --no-phrase-sandbox to disable)",
    )
    parser.add_argument("--no-deecho", action="store_true", help="Use classic dereverb instead of v3.0 Dereverb-Echo Mel-Band RoFormer")
    parser.add_argument("--no-pcenter", action="store_true", help="Disable acoustic P-center vowel-onset snap")
    parser.add_argument("--expr-strength", type=float, default=0.75, help="Human expression envelope strength 0.0-1.0 (default: 0.75)")
    parser.add_argument(
        "--beat-backend",
        choices=["beat_this", "phaseit", "auto"],
        default="auto",
        help="Stage 2A beat/tempo tracker (default: auto -> PhaseIt w/ beat_this fallback)",
    )
    parser.add_argument("--constant-bpm", action="store_true", help="Use single median BPM")
    parser.add_argument("--bpm-multiplier", type=float, default=1.0, choices=[0.5, 1.0, 2.0], help="Half/double-time BPM override")
    parser.add_argument("--no-auto-bpm", action="store_true", help="Disable automatic 85-170 BPM half/double-time normalization")
    parser.add_argument("--vocal-only", action="store_true", help="Skip vocal separation (input is already dry vocal)")
    parser.add_argument("--karaoke", action="store_true", help="Enable backing-vocal removal (off by default)")
    parser.add_argument("--voice-range", choices=["low", "standard", "high"], default=None, help="Quick vocal range preset")
    parser.add_argument("--fmin", type=float, default=65.0, help="Min vocal pitch in Hz (default: 65 Hz / C2)")
    parser.add_argument("--fmax", type=float, default=1400.0, help="Max vocal pitch in Hz (default: 1400 Hz / F6)")
    parser.add_argument("--consonant-mix", type=float, default=0.18, help="High-freq pre-dereverb blend for alignment (default: 0.18)")
    parser.add_argument("--keep-adlibs", action="store_true", help="Keep isolated unlisted vocal ad-libs labeled 'a'")
    parser.add_argument("--skip-dereverb", action="store_true", help="Skip Stage 1C de-echo / de-reverb step")
    parser.add_argument("--no-svp", action="store_true", help="Disable native Synthesizer V (.svp) export")
    parser.add_argument("--export-ust", action="store_true", help="Also export legacy .ust v1.20")
    parser.add_argument(
        "--phonemizer",
        default="OpenUtau.Plugin.Builtin.ENtoJAPhonemizer",
        help="OpenUTAU phonemizer class name",
    )
    args = parser.parse_args()

    fmin_hz, fmax_hz = args.fmin, args.fmax
    if args.voice_range == "low":
        fmin_hz, fmax_hz = 60.0, 850.0
    elif args.voice_range == "standard":
        fmin_hz, fmax_hz = 65.0, 1400.0
    elif args.voice_range == "high":
        fmin_hz, fmax_hz = 120.0, 1600.0

    cfg = PipelineConfig(
        output_dir=args.out,
        f0_backend=args.f0_backend,
        lyric_aligner=args.lyric_aligner,
        phrase_sandbox_align=args.phrase_sandbox,
        use_deecho_model=not args.no_deecho,
        enable_pcenter_snap=not args.no_pcenter,
        enable_human_expression=args.expr_strength > 0.0,
        expression_strength=float(max(0.0, min(1.0, args.expr_strength))),
        beat_backend=args.beat_backend,
        constant_bpm=args.constant_bpm,
        bpm_multiplier=args.bpm_multiplier,
        auto_normalize_bpm=not args.no_auto_bpm,
        vocal_only=args.vocal_only,
        skip_karaoke=not args.karaoke,
        fmin_hz=fmin_hz,
        fmax_hz=fmax_hz,
        consonant_restore_mix=args.consonant_mix,
        keep_adlibs=args.keep_adlibs,
        skip_dereverb=args.skip_dereverb,
        export_svp=not args.no_svp,
        export_legacy_ust=args.export_ust,
        phonemizer=args.phonemizer,
    )
    run_pipeline(args.song, args.lyrics, cfg)


if __name__ == "__main__":
    main()
