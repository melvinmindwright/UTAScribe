"""Universal Non-UST Gestalt Dataset Ingestor (.svp, Audio + MusicXML, Audio + MIDI, .ust/.ustx).

Allows training the Gestalt Pitch CVAE on legally cleared open singing datasets
(GTSinger MusicXML+WAV, VocalSet/ACE-KiSing MIDI+WAV), Synthesizer V .svp files,
or existing UTAScribe .ust/.ustx folders—with zero extra pip dependencies.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import struct
from typing import Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET

import numpy as np

from .config import PipelineConfig
from .stage2_tempo_pitch import extract_pitch_and_notes
from .ust_parser import (
    FRAMES_PER_NOTE,
    MAX_CENT_DEV,
    ParsedNote,
    TrainingPhrase,
    build_phrase_context,
    ingest_ust_folder,
    split_into_phrases,
)


@dataclass
class TimedNote:
    start_sec: float
    end_sec: float
    midi_note: int
    lyric: str = "a"


# ---------------------------------------------------------------------------
# 1. Pure-Python Standard MIDI (.mid/.midi) Parser
# ---------------------------------------------------------------------------

def _read_vlq(data: bytes, pos: int) -> Tuple[int, int]:
    val = 0
    while pos < len(data):
        b = data[pos]
        pos += 1
        val = (val << 7) | (b & 0x7F)
        if not (b & 0x80):
            break
    return val, pos


def parse_midi_notes(midi_path: Path) -> List[TimedNote]:
    """Parse note-on/off events and tempo map from a Standard MIDI File into TimedNotes."""
    raw = midi_path.read_bytes()
    if len(raw) < 14 or raw[:4] != b"MThd":
        return []
    _, _fmt, n_tracks, division = struct.unpack(">IHHH", raw[4:14])
    if division & 0x8000:
        return []  # SMPTE timecode not used in singing datasets
    ppq = max(1, division)

    tempo_events: List[Tuple[int, int]] = [(0, 500000)]  # (tick, us_per_quarter)
    note_events: List[Tuple[int, int, int]] = []  # (start_tick, end_tick, pitch)

    pos = 14
    for _ in range(n_tracks):
        if pos + 8 > len(raw) or raw[pos : pos + 4] != b"MTrk":
            break
        trk_len = struct.unpack(">I", raw[pos + 4 : pos + 8])[0]
        pos += 8
        trk_end = min(len(raw), pos + trk_len)

        tick = 0
        running_status = 0
        active: Dict[Tuple[int, int], int] = {}

        while pos < trk_end:
            delta, pos = _read_vlq(raw, pos)
            tick += delta
            if pos >= trk_end:
                break
            status = raw[pos]
            if status < 0x80:
                status = running_status
            else:
                pos += 1
                if status < 0xF0:
                    running_status = status

            if status == 0xFF:
                if pos >= trk_end:
                    break
                meta_type = raw[pos]
                pos += 1
                mlen, pos = _read_vlq(raw, pos)
                mdata = raw[pos : pos + mlen]
                pos += mlen
                if meta_type == 0x51 and len(mdata) == 3:
                    us_per_q = (mdata[0] << 16) | (mdata[1] << 8) | mdata[2]
                    tempo_events.append((tick, max(100000, us_per_q)))
            elif status in (0xF0, 0xF7):
                slen, pos = _read_vlq(raw, pos)
                pos += slen
            else:
                ev_type = status & 0xF0
                ch = status & 0x0F
                if ev_type in (0xC0, 0xD0):
                    pos += 1
                else:
                    if pos + 2 > trk_end:
                        break
                    d1, d2 = raw[pos], raw[pos + 1]
                    pos += 2
                    if ev_type == 0x90 and d2 > 0:
                        active[(ch, d1)] = tick
                    elif ev_type == 0x80 or (ev_type == 0x90 and d2 == 0):
                        st = active.pop((ch, d1), None)
                        if st is not None and tick > st:
                            note_events.append((st, tick, d1))
        pos = trk_end

    if not note_events:
        return []

    tempo_events.sort(key=lambda x: x[0])

    def tick_to_sec(target_tick: int) -> float:
        sec = 0.0
        prev_t = 0
        prev_us = tempo_events[0][1]
        for t_ev, us in tempo_events:
            if t_ev >= target_tick:
                break
            if t_ev > prev_t:
                sec += (t_ev - prev_t) * (prev_us / 1_000_000.0) / float(ppq)
                prev_t = t_ev
            prev_us = us
        sec += max(0, target_tick - prev_t) * (prev_us / 1_000_000.0) / float(ppq)
        return sec

    out: List[TimedNote] = []
    for st, en, pitch in sorted(note_events, key=lambda x: (x[0], x[2])):
        s_sec = tick_to_sec(st)
        e_sec = tick_to_sec(en)
        if e_sec - s_sec >= 0.04 and 30 <= pitch <= 96:
            out.append(TimedNote(s_sec, e_sec, int(pitch), "a"))
    return out


# ---------------------------------------------------------------------------
# 2. Pure-Python MusicXML (.musicxml / .xml) Parser (GTSinger format)
# ---------------------------------------------------------------------------

_STEP_TO_SEMI = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def parse_musicxml_notes(xml_path: Path) -> List[TimedNote]:
    """Parse vocal notes with timing from a MusicXML file (e.g. GTSinger)."""
    try:
        tree = ET.parse(str(xml_path))
        root = tree.getroot()
    except Exception:
        return []

    # Strip namespace if present
    def tag_name(elem) -> str:
        return elem.tag.split("}")[-1] if "}" in elem.tag else elem.tag

    divisions = 1
    bpm = 120.0
    cur_sec = 0.0
    notes: List[TimedNote] = []

    for part in root.iter():
        if tag_name(part) != "part":
            continue
        for measure in part:
            if tag_name(measure) != "measure":
                continue
            for item in measure:
                t = tag_name(item)
                if t == "attributes":
                    for sub in item:
                        if tag_name(sub) == "divisions" and sub.text:
                            divisions = max(1, int(float(sub.text)))
                elif t == "direction":
                    for sound in item.iter():
                        if tag_name(sound) == "sound" and sound.attrib.get("tempo"):
                            try:
                                bpm = max(30.0, min(260.0, float(sound.attrib["tempo"])))
                            except ValueError:
                                pass
                elif t == "sound" and item.attrib.get("tempo"):
                    try:
                        bpm = max(30.0, min(260.0, float(item.attrib["tempo"])))
                    except ValueError:
                        pass
                elif t == "note":
                    is_rest = False
                    is_chord = False
                    is_tie_stop = False
                    dur_div = 0
                    step = None
                    alter = 0
                    octave = 4
                    lyric = "a"

                    for sub in item:
                        st = tag_name(sub)
                        if st == "rest":
                            is_rest = True
                        elif st == "chord":
                            is_chord = True
                        elif st == "duration" and sub.text:
                            dur_div = int(float(sub.text))
                        elif st == "tie" and sub.attrib.get("type") == "stop":
                            is_tie_stop = True
                        elif st == "pitch":
                            for ps in sub:
                                pst = tag_name(ps)
                                if pst == "step" and ps.text:
                                    step = ps.text.strip().upper()
                                elif pst == "alter" and ps.text:
                                    alter = int(round(float(ps.text)))
                                elif pst == "octave" and ps.text:
                                    octave = int(float(ps.text))
                        elif st == "lyric":
                            for ls in sub:
                                if tag_name(ls) == "text" and ls.text:
                                    lyric = ls.text.strip() or "a"

                    dur_sec = (dur_div / float(divisions)) * (60.0 / bpm)
                    if not is_rest and step in _STEP_TO_SEMI and dur_sec > 0.0:
                        midi = (octave + 1) * 12 + _STEP_TO_SEMI[step] + alter
                        if is_tie_stop and notes and notes[-1].midi_note == midi and abs(notes[-1].end_sec - cur_sec) < 0.05:
                            notes[-1].end_sec += dur_sec
                        elif 30 <= midi <= 96:
                            notes.append(TimedNote(cur_sec, cur_sec + dur_sec, int(midi), lyric))
                    if not is_chord:
                        cur_sec += dur_sec
        break  # First vocal part only
    return notes


# ---------------------------------------------------------------------------
# 3. Synthesizer V (.svp) Direct Parser
# ---------------------------------------------------------------------------

def parse_svp_file(svp_path: Path) -> List[ParsedNote]:
    """Extract notes + pitchDelta curves from a Synthesizer V Studio (.svp) project."""
    try:
        data = json.loads(svp_path.read_text(encoding="utf-8"))
    except Exception:
        return []

    tracks = data.get("tracks") or []
    if not tracks:
        return []

    # Find first singing track with notes
    mg = None
    for tr in tracks:
        cand = tr.get("mainGroup") or {}
        if cand.get("notes"):
            mg = cand
            break
    if mg is None:
        return []

    raw_notes = mg.get("notes") or []
    pd_pts = ((mg.get("parameters") or {}).get("pitchDelta") or {}).get("points") or []
    px = np.array(pd_pts[0::2], dtype=np.float64) if len(pd_pts) >= 2 else np.array([], dtype=np.float64)
    py = np.array(pd_pts[1::2], dtype=np.float64) if len(pd_pts) >= 2 else np.array([], dtype=np.float64)

    BLICKS_PER_TICK = 1_470_000.0
    parsed: List[ParsedNote] = []
    for n in raw_notes:
        onset_b = float(n.get("onset", 0))
        dur_b = float(n.get("duration", 0))
        pitch = int(n.get("pitch", 60))
        lyric = str(n.get("lyrics", "a")).strip() or "a"
        if dur_b <= 0:
            continue
        pos_tick = int(round(onset_b / BLICKS_PER_TICK))
        dur_tick = max(15, int(round(dur_b / BLICKS_PER_TICK)))

        if px.size >= 2:
            grid = np.linspace(onset_b, onset_b + dur_b, FRAMES_PER_NOTE, endpoint=False)
            pitd = np.interp(grid, px, py, left=0.0, right=0.0)
            pitd = np.clip(pitd, -MAX_CENT_DEV, MAX_CENT_DEV).astype(np.float32)
        else:
            pitd = np.zeros(FRAMES_PER_NOTE, dtype=np.float32)

        parsed.append(ParsedNote(pos_tick, dur_tick, pitch, lyric, pitd))
    return parsed


# ---------------------------------------------------------------------------
# 4. Audio (WAV/FLAC) + TimedNotes -> ParsedNotes via FCPE / SwiftF0
# ---------------------------------------------------------------------------

def _despike_and_center_note_curve(
    pitd: np.ndarray,
    max_dev_cents: float = 120.0,
    center_tol_cents: float = 12.0,
) -> np.ndarray:
    """Remove single-frame F0 cracks and center the sustained core around 0 cents."""
    arr = np.asarray(pitd, dtype=np.float32).copy()
    if arr.size >= 3:
        padded = np.pad(arr, (1, 1), mode="edge")
        med3 = np.median(np.stack([padded[:-2], padded[1:-1], padded[2:]], axis=0), axis=0)
        spike_mask = np.abs(arr - med3) > 35.0
        arr[spike_mask] = med3[spike_mask]
    # Center the sustained middle 50% of the note so score/audio drift never bakes off-key offsets
    q1 = max(0, arr.size // 4)
    q3 = min(arr.size, max(q1 + 1, (3 * arr.size) // 4))
    core_med = float(np.median(arr[q1:q3]))
    if abs(core_med) > center_tol_cents:
        shift = core_med - np.sign(core_med) * center_tol_cents
        arr = arr - float(shift)
    return np.clip(arr, -max_dev_cents, max_dev_cents).astype(np.float32)


def extract_parsed_notes_from_audio_and_score(
    audio_path: Path,
    timed_notes: List[TimedNote],
    cfg: Optional[PipelineConfig] = None,
) -> List[ParsedNote]:
    """Track human F0 on audio_path and build intonation-locked Gestalt pitch contours.

    Automatically detects when a MusicXML/MIDI score's tempo drifts from the sung WAV
    (common in GTSinger clips) and falls back to FCPE's audio-aligned notes so the CVAE
    learns pure human expression (scoops, vibrato, phrasing) rather than off-key offsets.
    """
    if not audio_path.exists():
        return []
    use_cfg = cfg or PipelineConfig(f0_backend="auto")
    pitch_track, raw_notes = extract_pitch_and_notes(audio_path, use_cfg)
    ts = np.asarray(pitch_track.timestamps, dtype=np.float64)
    hz = np.asarray(pitch_track.pitch_hz, dtype=np.float64)
    cf = np.asarray(pitch_track.confidence, dtype=np.float64)
    if ts.size < 4:
        return []

    audio_dur = float(ts[-1])
    use_notes: List[TimedNote] = list(timed_notes) if timed_notes else []

    # Check if score timing is significantly misaligned with the actual audio duration or pitch
    score_misaligned = not use_notes
    if use_notes and audio_dur > 0.2:
        score_dur = max(tn.end_sec for tn in use_notes)
        if abs(score_dur - audio_dur) > max(0.6, 0.30 * audio_dur):
            score_misaligned = True
        else:
            errs = []
            for tn in use_notes[:16]:
                m = (ts >= tn.start_sec) & (ts <= tn.end_sec) & (hz > 0.0) & (cf >= 0.40)
                if np.sum(m) >= 3:
                    med_m = float(np.median(69.0 + 12.0 * np.log2(hz[m] / 440.0)))
                    err_c = abs((med_m - float(tn.midi_note)) * 100.0)
                    err_c = min(err_c, abs(err_c - 1200.0))
                    errs.append(err_c)
            if errs and float(np.median(errs)) > 85.0:
                score_misaligned = True

    if score_misaligned and raw_notes:
        use_notes = [
            TimedNote(rn.start_sec, rn.end_sec, int(rn.midi_note), "a")
            for rn in raw_notes
            if (rn.end_sec - rn.start_sec) >= 0.05
        ]

    if not use_notes:
        return []

    # 120 BPM normalized tick grid (960 ticks/sec) for consistent CVAE duration features
    TICKS_PER_SEC = 960.0
    parsed: List[ParsedNote] = []
    for tn in use_notes:
        if tn.end_sec - tn.start_sec < 0.045:
            continue
        grid = np.linspace(tn.start_sec, tn.end_sec, FRAMES_PER_NOTE, endpoint=False)
        mask = (ts >= tn.start_sec - 0.025) & (ts <= tn.end_sec + 0.025) & (hz > 0.0) & (cf >= 0.40)
        if np.sum(mask) >= 3:
            t_v = ts[mask]
            midi_v = 69.0 + 12.0 * np.log2(hz[mask] / 440.0)
            # Anchor to the nearest sung semitone if score note drifted slightly
            med_midi = float(np.median(midi_v))
            ref_midi = int(round(med_midi)) if abs(med_midi - float(tn.midi_note)) > 0.65 else int(tn.midi_note)
            cents_v = (midi_v - float(ref_midi)) * 100.0
            pitd = np.interp(grid, t_v, cents_v)
            pitd = _despike_and_center_note_curve(pitd, max_dev_cents=120.0, center_tol_cents=12.0)
            note_tone = ref_midi
        else:
            pitd = np.zeros(FRAMES_PER_NOTE, dtype=np.float32)
            note_tone = int(tn.midi_note)

        parsed.append(
            ParsedNote(
                position_tick=int(round(tn.start_sec * TICKS_PER_SEC)),
                duration_tick=max(20, int(round((tn.end_sec - tn.start_sec) * TICKS_PER_SEC))),
                tone=note_tone,
                lyric=tn.lyric,
                pitd_rel=pitd,
            )
        )
    return parsed


def _find_paired_audio(score_path: Path) -> Optional[Path]:
    for ext in (".wav", ".flac", ".mp3"):
        cand = score_path.with_suffix(ext)
        if cand.exists():
            return cand
    return None


def _append_phrases_from_notes(
    pnotes: List[ParsedNote],
    source_name: str,
    min_expressiveness_rms: float,
    phrases_out: List[TrainingPhrase],
    stats: dict,
    min_notes_per_phrase: int = 2,
) -> None:
    """Convert ParsedNote sequence into filtered TrainingPhrase objects."""
    for ph in split_into_phrases(pnotes):
        if len(ph) < min_notes_per_phrase:
            continue
        curve = np.concatenate([n.pitd_rel for n in ph], axis=0)
        rms = float(np.sqrt(np.mean(curve ** 2)))
        if rms < min_expressiveness_rms or rms > 85.0:
            stats["skipped_flat_phrases"] = stats.get("skipped_flat_phrases", 0) + 1
            continue
        ctx = build_phrase_context(ph)
        target = (curve / MAX_CENT_DEV)[None, :].astype(np.float32)
        phrases_out.append(
            TrainingPhrase(
                source_file=source_name,
                context=ctx,
                target=target,
                num_notes=len(ph),
                expressiveness_rms=rms,
            )
        )
        stats["tuned_phrases"] = stats.get("tuned_phrases", 0) + 1
        stats["total_tuned_notes"] = stats.get("total_tuned_notes", 0) + len(ph)


def ingest_any_gestalt_folder(
    folder: Path,
    min_expressiveness_rms: float = 8.0,
    cfg: Optional[PipelineConfig] = None,
) -> Tuple[List[TrainingPhrase], dict]:
    """Universal Gestalt ingestor: scans .ust, .ustx, .svp, and paired Audio + MIDI/MusicXML."""
    phrases, stats = ingest_ust_folder(folder, min_expressiveness_rms=min_expressiveness_rms)
    stats = dict(stats)
    stats.setdefault("svp_files", 0)
    stats.setdefault("audio_midi_pairs", 0)
    stats.setdefault("audio_musicxml_pairs", 0)

    # 1. Ingest .svp files
    for svp_file in sorted(folder.rglob("*.svp")):
        stats["svp_files"] += 1
        pnotes = parse_svp_file(svp_file)
        if not pnotes:
            continue
        _append_phrases_from_notes(pnotes, svp_file.name, min_expressiveness_rms, phrases, stats)

    # 2. Ingest paired Audio + MusicXML (GTSinger)
    xml_files = sorted(list(folder.rglob("*.musicxml")) + list(folder.rglob("*.xml")))
    paired_xml = [(xf, _find_paired_audio(xf)) for xf in xml_files]
    paired_xml = [(xf, ap) for xf, ap in paired_xml if ap is not None]
    for idx, (xml_file, audio_p) in enumerate(paired_xml, start=1):
        tnotes = parse_musicxml_notes(xml_file)
        if not tnotes:
            continue
        stats["audio_musicxml_pairs"] += 1
        try:
            pnotes = extract_parsed_notes_from_audio_and_score(audio_p, tnotes, cfg=cfg)
        except Exception as exc:
            print(f"[Gestalt Ingest] Skipping {audio_p.name}: {exc}")
            continue
        _append_phrases_from_notes(pnotes, xml_file.name, min_expressiveness_rms, phrases, stats)
        if idx % 25 == 0 or idx == len(paired_xml):
            print(f"[Gestalt Ingest] MusicXML+WAV: {idx}/{len(paired_xml)} clips -> {len(phrases)} expressive phrases kept")

    # 3. Ingest paired Audio + MIDI (VocalSet / ACE-KiSing / custom stems)
    mid_files = sorted(list(folder.rglob("*.mid")) + list(folder.rglob("*.midi")))
    paired_mid = [(mf, _find_paired_audio(mf)) for mf in mid_files]
    paired_mid = [(mf, ap) for mf, ap in paired_mid if ap is not None]
    for idx, (mid_file, audio_p) in enumerate(paired_mid, start=1):
        tnotes = parse_midi_notes(mid_file)
        if not tnotes:
            continue
        stats["audio_midi_pairs"] += 1
        try:
            pnotes = extract_parsed_notes_from_audio_and_score(audio_p, tnotes, cfg=cfg)
        except Exception as exc:
            print(f"[Gestalt Ingest] Skipping {audio_p.name}: {exc}")
            continue
        _append_phrases_from_notes(pnotes, mid_file.name, min_expressiveness_rms, phrases, stats)
        if idx % 25 == 0 or idx == len(paired_mid):
            print(f"[Gestalt Ingest] MIDI+WAV: {idx}/{len(paired_mid)} clips -> {len(phrases)} expressive phrases kept")

    stats["total_phrases_ready"] = len(phrases)
    if phrases:
        stats["avg_expressiveness_cents_rms"] = round(
            float(np.mean([p.expressiveness_rms for p in phrases])), 2
        )
    return phrases, stats
