"""Unified .ust (Mode1/Mode2) and .ustx parser for Gestalt Pitch CVAE training."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


FRAMES_PER_NOTE = 32  # Fixed normalized frames per note for CVAE context/curve alignment
MAX_CENT_DEV = 300.0  # Clamp relative pitch deviations to +/- 300 cents for stable training


@dataclass
class ParsedNote:
    position_tick: int
    duration_tick: int
    tone: int
    lyric: str
    pitd_rel: np.ndarray  # Shape [FRAMES_PER_NOTE], cents relative to note tone


@dataclass
class TrainingPhrase:
    source_file: str
    context: np.ndarray  # Shape [6, T]
    target: np.ndarray   # Shape [1, T] (normalized -1..1 where 1.0 == MAX_CENT_DEV cents)
    num_notes: int
    expressiveness_rms: float


def _read_text_auto(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "cp932", "shift_jis", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="ignore")


def _sample_mode2_curve(
    dur_ms: float,
    pbs_str: str,
    pbw_str: str,
    pby_str: str,
    pbm_str: str,
    vbr_str: str,
) -> np.ndarray:
    """Evaluate UTAU Mode2 portamento + vibrato into FRAMES_PER_NOTE cent offsets."""
    t_ms = np.linspace(0.0, max(1.0, dur_ms), FRAMES_PER_NOTE, dtype=np.float32)
    curve = np.zeros(FRAMES_PER_NOTE, dtype=np.float32)

    if pbs_str and pbw_str:
        try:
            pbs_parts = pbs_str.replace(",", ";").split(";")
            x0 = float(pbs_parts[0])
            y0 = float(pbs_parts[1]) * 10.0 if len(pbs_parts) > 1 and pbs_parts[1] else 0.0
            widths = [float(w) if w else 0.0 for w in pbw_str.split(",")]
            ys = [float(y) * 10.0 if y else 0.0 for y in pby_str.split(",")] if pby_str else []
            shapes = pbm_str.split(",") if pbm_str else []

            xs_pts = [x0]
            ys_pts = [y0]
            cx = x0
            for idx, w in enumerate(widths):
                cx += w
                xs_pts.append(cx)
                ys_pts.append(ys[idx] if idx < len(ys) else 0.0)

            for seg in range(len(xs_pts) - 1):
                xa, xb = xs_pts[seg], xs_pts[seg + 1]
                ya, yb = ys_pts[seg], ys_pts[seg + 1]
                if xb <= xa:
                    continue
                mask = (t_ms >= xa) & (t_ms <= xb)
                if not np.any(mask):
                    continue
                u = (t_ms[mask] - xa) / (xb - xa)
                sh = shapes[seg].strip().lower() if seg < len(shapes) else ""
                if sh == "s":
                    w_interp = u
                elif sh == "r":
                    w_interp = np.sin(u * (np.pi / 2.0))
                elif sh == "j":
                    w_interp = 1.0 - np.cos(u * (np.pi / 2.0))
                else:
                    # Default S-curve (cosine ease in/out)
                    w_interp = 0.5 * (1.0 - np.cos(u * np.pi))
                curve[mask] = ya + (yb - ya) * w_interp
        except Exception:
            pass

    # Add optional Mode2 VBR (length%, period_ms, depth_cents, in%, out%, phase%, shift%)
    if vbr_str:
        try:
            parts = [float(x) if x else 0.0 for x in vbr_str.split(",")]
            if len(parts) >= 3 and parts[0] > 0 and parts[1] > 10 and parts[2] > 0:
                v_len_ms = dur_ms * (parts[0] / 100.0)
                v_start = dur_ms - v_len_ms
                period = parts[1]
                depth = parts[2]
                fade_in = v_len_ms * (parts[3] / 100.0) if len(parts) > 3 else 0.0
                fade_out = v_len_ms * (parts[4] / 100.0) if len(parts) > 4 else 0.0
                phase = (parts[5] / 100.0) * 2.0 * np.pi if len(parts) > 5 else 0.0

                mask = t_ms >= v_start
                if np.any(mask):
                    rel = t_ms[mask] - v_start
                    env = np.ones_like(rel)
                    if fade_in > 0:
                        env = np.minimum(env, rel / fade_in)
                    if fade_out > 0:
                        env = np.minimum(env, (v_len_ms - rel) / fade_out)
                    env = np.clip(env, 0.0, 1.0)
                    curve[mask] += env * depth * np.sin((2.0 * np.pi * rel / period) + phase)
        except Exception:
            pass

    return np.clip(curve, -MAX_CENT_DEV, MAX_CENT_DEV)


def parse_ust_file(path: Path) -> List[ParsedNote]:
    """Parse a legacy UTAU .ust file into ParsedNotes with relative cent curves."""
    text = _read_text_auto(path)
    bpm = 120.0
    cursor_tick = 0
    notes: List[ParsedNote] = []

    current_section: Optional[str] = None
    fields: Dict[str, str] = {}

    def _flush() -> None:
        nonlocal bpm, cursor_tick
        if current_section == "#SETTING":
            if "Tempo" in fields:
                try:
                    bpm = float(fields["Tempo"])
                except ValueError:
                    pass
            return
        if current_section and current_section.startswith("#") and current_section[1:].isdigit():
            if "Tempo" in fields:
                try:
                    bpm = float(fields["Tempo"])
                except ValueError:
                    pass
            length = int(float(fields.get("Length", "0") or 0))
            lyric = fields.get("Lyric", "").strip()
            tone = int(float(fields.get("NoteNum", "60") or 60))
            if length > 0 and lyric and lyric.upper() != "R":
                dur_ms = (length / 480.0) * (60000.0 / max(20.0, bpm))
                # Prefer Mode1 PitchBend if present and non-trivial, else Mode2
                pb_raw = fields.get("PitchBend") or fields.get("Pitches") or fields.get("Piches") or ""
                if pb_raw and any(x.strip() not in ("", "0") for x in pb_raw.split(",")):
                    vals = [float(x) if x.strip() else 0.0 for x in pb_raw.split(",")]
                    arr = np.asarray(vals, dtype=np.float32)
                    curve = np.interp(
                        np.linspace(0, len(arr) - 1, FRAMES_PER_NOTE),
                        np.arange(len(arr)),
                        arr,
                    )
                    curve = np.clip(curve, -MAX_CENT_DEV, MAX_CENT_DEV)
                else:
                    curve = _sample_mode2_curve(
                        dur_ms=dur_ms,
                        pbs_str=fields.get("PBS", ""),
                        pbw_str=fields.get("PBW", ""),
                        pby_str=fields.get("PBY", ""),
                        pbm_str=fields.get("PBM", ""),
                        vbr_str=fields.get("VBR", ""),
                    )
                notes.append(
                    ParsedNote(
                        position_tick=cursor_tick,
                        duration_tick=length,
                        tone=tone,
                        lyric=lyric,
                        pitd_rel=curve,
                    )
                )
            cursor_tick += max(0, length)

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            _flush()
            current_section = line[1:-1]
            fields = {}
        elif "=" in line:
            k, v = line.split("=", 1)
            fields[k.strip()] = v.strip()
    _flush()
    return notes


def parse_ustx_file(path: Path) -> List[ParsedNote]:
    """Parse an OpenUTAU .ustx file into ParsedNotes with relative cent curves."""
    from ruamel.yaml import YAML

    yaml = YAML(typ="safe")
    text = path.read_text(encoding="utf-8")
    lines = [ln for ln in text.splitlines() if not ln.startswith("%YAML")]
    data = yaml.load("\n".join(lines))
    if not isinstance(data, dict):
        return []

    voice_parts = data.get("voice_parts") or []
    if not voice_parts:
        return []

    bpm = float(data.get("bpm") or 120.0)
    tempos = data.get("tempos") or []
    if tempos and isinstance(tempos[0], dict) and tempos[0].get("bpm"):
        bpm = float(tempos[0]["bpm"])

    parsed: List[ParsedNote] = []
    for part in voice_parts:
        part_pos = int(part.get("position", 0))
        notes = part.get("notes") or []
        curves = part.get("curves") or []
        pitd_xs = np.array([], dtype=np.float32)
        pitd_ys = np.array([], dtype=np.float32)
        for c in curves:
            if c.get("abbr") == "pitd" and c.get("xs") and c.get("ys"):
                pitd_xs = np.asarray(c["xs"], dtype=np.float32)
                pitd_ys = np.asarray(c["ys"], dtype=np.float32)
                break

        for n in notes:
            pos = part_pos + int(n.get("position", 0))
            dur = int(n.get("duration", 0))
            tone = int(n.get("tone", 60))
            lyric = str(n.get("lyric", "")).strip()
            if dur <= 0 or not lyric or lyric.upper() == "R":
                continue

            dur_ms = (dur / 480.0) * (60000.0 / max(20.0, bpm))
            t_ticks = np.linspace(pos, pos + dur, FRAMES_PER_NOTE, dtype=np.float32)
            curve = np.zeros(FRAMES_PER_NOTE, dtype=np.float32)

            # 1. Sample dense pitd curve if present
            if pitd_xs.size >= 2:
                in_range = (t_ticks >= pitd_xs[0]) & (t_ticks <= pitd_xs[-1])
                if np.any(in_range):
                    curve[in_range] += np.interp(t_ticks[in_range], pitd_xs, pitd_ys)

            # 2. Add anchor pitch.data portamento if present
            pitch_obj = n.get("pitch") or {}
            pts = pitch_obj.get("data") or []
            if len(pts) >= 2:
                px = np.asarray([float(pt.get("x", 0.0)) for pt in pts], dtype=np.float32)
                py = np.asarray([float(pt.get("y", 0.0)) * 10.0 for pt in pts], dtype=np.float32)
                if np.any(np.abs(py) > 1.0):
                    t_ms = np.linspace(0.0, max(1.0, dur_ms), FRAMES_PER_NOTE, dtype=np.float32)
                    order = np.argsort(px)
                    curve += np.interp(t_ms, px[order], py[order], left=0.0, right=0.0)

            # 3. Add vibrato if depth > 0 and length > 0
            vib = n.get("vibrato") or {}
            v_len = float(vib.get("length", 0.0) or 0.0)
            v_per = float(vib.get("period", 175.0) or 175.0)
            v_dep = float(vib.get("depth", 0.0) or 0.0)
            if v_len > 0.0 and v_dep > 0.0 and v_per > 10.0:
                vbr_str = f"{v_len},{v_per},{v_dep},{vib.get('in', 10.0)},{vib.get('out', 10.0)},{vib.get('shift', 0.0)}"
                curve += _sample_mode2_curve(dur_ms, "", "", "", "", vbr_str)

            parsed.append(
                ParsedNote(
                    position_tick=pos,
                    duration_tick=dur,
                    tone=tone,
                    lyric=lyric,
                    pitd_rel=np.clip(curve, -MAX_CENT_DEV, MAX_CENT_DEV),
                )
            )
    return parsed


def build_phrase_context(notes: List[ParsedNote]) -> np.ndarray:
    """Build [6, N * FRAMES_PER_NOTE] musical context tensor for a phrase of notes."""
    n_notes = len(notes)
    total_t = n_notes * FRAMES_PER_NOTE
    ctx = np.zeros((6, total_t), dtype=np.float32)
    pos_ramp = np.linspace(0.0, 1.0, FRAMES_PER_NOTE, dtype=np.float32)

    for i, note in enumerate(notes):
        s = i * FRAMES_PER_NOTE
        e = s + FRAMES_PER_NOTE
        prev_interval = (note.tone - notes[i - 1].tone) if i > 0 else 0.0
        next_interval = (notes[i + 1].tone - note.tone) if i + 1 < n_notes else 0.0

        ctx[0, s:e] = pos_ramp
        ctx[1, s:e] = float(np.clip(np.log1p(note.duration_tick / 120.0) / 3.0, 0.0, 1.5))
        ctx[2, s:e] = float(np.clip(prev_interval / 12.0, -1.0, 1.0))
        ctx[3, s:e] = float(np.clip(next_interval / 12.0, -1.0, 1.0))
        ctx[4, s:e] = 1.0 if i == 0 else 0.0
        ctx[5, s:e] = 1.0 if i == n_notes - 1 else 0.0

    return ctx


def split_into_phrases(notes: List[ParsedNote], rest_gap_ticks: int = 120, max_notes_per_phrase: int = 16) -> List[List[ParsedNote]]:
    """Split note sequence into musical phrases at rests or max phrase length."""
    if not notes:
        return []
    phrases: List[List[ParsedNote]] = []
    cur: List[ParsedNote] = [notes[0]]
    for prev, nxt in zip(notes[:-1], notes[1:]):
        gap = nxt.position_tick - (prev.position_tick + prev.duration_tick)
        if gap > rest_gap_ticks or len(cur) >= max_notes_per_phrase:
            phrases.append(cur)
            cur = [nxt]
        else:
            cur.append(nxt)
    if cur:
        phrases.append(cur)
    return phrases


def ingest_ust_folder(
    folder: Path,
    min_expressiveness_rms: float = 8.0,
    min_notes_per_phrase: int = 2,
) -> Tuple[List[TrainingPhrase], dict]:
    """Recursively ingest .ust and .ustx files, filtering out flat/untuned phrases."""
    files = sorted(
        [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in (".ust", ".ustx")]
    )
    phrases_out: List[TrainingPhrase] = []
    skipped_flat = 0
    parsed_files = 0
    total_notes_kept = 0

    for f in files:
        try:
            notes = parse_ust_file(f) if f.suffix.lower() == ".ust" else parse_ustx_file(f)
        except Exception:
            continue
        if not notes:
            continue
        parsed_files += 1
        for ph in split_into_phrases(notes):
            if len(ph) < min_notes_per_phrase:
                continue
            curve = np.concatenate([n.pitd_rel for n in ph], axis=0)
            rms = float(np.sqrt(np.mean(curve ** 2)))
            if rms < min_expressiveness_rms:
                skipped_flat += 1
                continue
            ctx = build_phrase_context(ph)
            target = (curve / MAX_CENT_DEV)[None, :].astype(np.float32)
            phrases_out.append(
                TrainingPhrase(
                    source_file=f.name,
                    context=ctx,
                    target=target,
                    num_notes=len(ph),
                    expressiveness_rms=rms,
                )
            )
            total_notes_kept += len(ph)

    stats = {
        "files_found": len(files),
        "files_parsed": parsed_files,
        "tuned_phrases": len(phrases_out),
        "skipped_flat_phrases": skipped_flat,
        "total_tuned_notes": total_notes_kept,
        "avg_expressiveness_cents_rms": round(
            float(np.mean([p.expressiveness_rms for p in phrases_out])) if phrases_out else 0.0,
            2,
        ),
    }
    return phrases_out, stats
