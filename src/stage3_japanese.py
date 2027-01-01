"""Stage 3-JA: Isolated Japanese Mora Parser, Aligner & Romaji Export (UTAScribe v4.0.0).

Strictly isolated behind `cfg.vocal_language == "ja"`. Never executes for English.
Converts Kanji/Kana/Romaji lyrics into mora-level tokens (via pykakasi when installed,
with a clean kana/romaji fallback), strips LRC/subtitle timestamps while preserving
line-level anchor timestamps, splits long notes when moras > detected notes so zero
syllables are dropped, and exposes Synthesizer V `japanese` / `romaji` metadata helpers.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

_KAKASI = None
_KAKASI_TRIED = False

_LRC_TIME_RE = re.compile(r"\[(\d{1,3}):(\d{2}(?:\.\d{1,3})?)\]")
_LRC_OFFSET_RE = re.compile(r"^\s*\[offset:\s*([+-]?\d+(?:\.\d+)?)\s*\]\s*$", re.IGNORECASE)
_LRC_META_LINE_RE = re.compile(r"^\s*\[(?:ti|ar|al|by|offset|re|ve|length):[^\]]*\]\s*$", re.IGNORECASE)
_SECTION_TAG_RE = re.compile(r"\[[^\]]*\]|\([^)]*\)")
_TIMESTAMP_OR_PUNCT_RE = re.compile(r"^[0-9:：.．\-—–/]+$")

# Common topic-marker 'は' patterns in Japanese lyrics before pykakasi conversion
_WA_PARTICLE_RE = re.compile(
    r"(あなた|わたし|私|ぼく|僕|きみ|君|それ|これ|あれ|だれ|誰|いま|今|ここ|そこ|もう|まだ|でも|に|で|と|の|く|もの|物|こと|事|ひと|人|こころ|心|せかい|世界|みらい|未来|ゆめ|夢|あい|愛|きおく|記憶|すべて|全て|なに|何|かたち|形|ばしょ|場所|やがて|しこう|思考|じかん|時間|あいつ|かぜ|風)は(?=[\s、。！？]|$|[一-龥ぁ-んァ-ン])"
)

_KANA_TO_ROMAJI = {
    "あ": "a", "い": "i", "う": "u", "え": "e", "お": "o",
    "か": "ka", "き": "ki", "く": "ku", "け": "ke", "こ": "ko",
    "さ": "sa", "し": "shi", "す": "su", "せ": "se", "そ": "so",
    "た": "ta", "ち": "chi", "つ": "tsu", "て": "te", "と": "to",
    "な": "na", "に": "ni", "ぬ": "nu", "ね": "ne", "の": "no",
    "は": "ha", "ひ": "hi", "ふ": "fu", "へ": "he", "ほ": "ho",
    "ま": "ma", "み": "mi", "む": "mu", "め": "me", "も": "mo",
    "や": "ya", "ゆ": "yu", "よ": "yo",
    "ら": "ra", "り": "ri", "る": "ru", "れ": "re", "ろ": "ro",
    "わ": "wa", "ゐ": "wi", "ゑ": "we", "を": "o", "ん": "n",
    "が": "ga", "ぎ": "gi", "ぐ": "gu", "げ": "ge", "ご": "go",
    "ざ": "za", "じ": "ji", "ず": "zu", "ぜ": "ze", "ぞ": "zo",
    "だ": "da", "ぢ": "ji", "づ": "zu", "で": "de", "ど": "do",
    "ば": "ba", "び": "bi", "ぶ": "bu", "べ": "be", "ぼ": "bo",
    "ぱ": "pa", "ぴ": "pi", "ぷ": "pu", "ぺ": "pe", "ぽ": "po",
    "きゃ": "kya", "きゅ": "kyu", "きょ": "kyo",
    "しゃ": "sha", "しゅ": "shu", "しょ": "sho",
    "ちゃ": "cha", "ちゅ": "chu", "ちょ": "cho",
    "にゃ": "nya", "にゅ": "nyu", "にょ": "nyo",
    "ひゃ": "hya", "ひゅ": "hyu", "ひょ": "hyo",
    "みゃ": "mya", "みゅ": "myu", "みょ": "myo",
    "りゃ": "rya", "りゅ": "ryu", "りょ": "ryo",
    "ぎゃ": "gya", "ぎゅ": "gyu", "ぎょ": "gyo",
    "じゃ": "ja", "じゅ": "ju", "じょ": "jo",
    "びゃ": "bya", "びゅ": "byu", "びょ": "byo",
    "ぴゃ": "pya", "ぴゅ": "pyu", "ぴょ": "pyo",
    "っ": "cl", "ー": "-",
}

_JP_PARTICLE_MAP = {
    "は": "wa",
    "へ": "e",
    "を": "o",
}

_JP_SMALL_KANA_TO_ROMAJI = {
    "ぁ": "a", "ぃ": "i", "ぅ": "u", "ぇ": "e", "ぉ": "o",
    "ゃ": "ya", "ゅ": "yu", "ょ": "yo", "ゎ": "wa",
    "ァ": "a", "ィ": "i", "ゥ": "u", "ェ": "e", "ォ": "o",
    "ャ": "ya", "ュ": "yu", "ョ": "yo", "ヮ": "wa",
}

_HIRAGANA_OFFSET = ord("ぁ") - ord("ァ")


@dataclass(frozen=True)
class JapaneseMora:
    index: int
    display: str
    romaji: str
    line_index: int
    is_elongation: bool = False
    is_sokuon: bool = False
    line_start_sec: Optional[float] = None
    followed_by_sokuon: bool = False


def _kata_to_hira(text: str) -> str:
    out: List[str] = []
    for ch in text:
        code = ord(ch)
        if 0x30A1 <= code <= 0x30F6:
            out.append(chr(code + _HIRAGANA_OFFSET))
        else:
            out.append(ch)
    return "".join(out)


def _get_kakasi():
    global _KAKASI, _KAKASI_TRIED
    if not _KAKASI_TRIED:
        _KAKASI_TRIED = True
        try:
            import pykakasi  # type: ignore

            _KAKASI = pykakasi.kakasi()
        except Exception:
            _KAKASI = None
    return _KAKASI


def text_to_hiragana(text: str) -> str:
    """Convert Japanese Kanji/Kana text to Hiragana using pykakasi when available."""
    # Expand Kanji iteration mark '々' (e.g., 雫々 -> 雫雫, 人々 -> 人人) and strip any stray '々'
    expanded = re.sub(r"([一-龥ぁ-んァ-ン])々", r"\1\1", text).replace("々", "")
    # Common song kanji reading: 君 -> きみ (pykakasi defaults to くん)
    expanded = expanded.replace("君", "きみ")
    # Directional particle へ -> え (e.g., 東へ -> 東え)
    expanded = re.sub(r"([一-龥ァ-ン])へ(?=と|[\s、。！？]|$)", r"\1え", expanded)
    # Normalize obvious topic-marker 'は' to 'わ' before conversion so it sings as 'wa'
    prepped = _WA_PARTICLE_RE.sub(r"\1わ", expanded)
    prepped = re.sub(r"(?<=[\s\u3000])は(?=[\s\u3000]|$)", "わ", prepped)
    kakasi = _get_kakasi()
    if kakasi is not None:
        try:
            items = kakasi.convert(prepped)
            return "".join(item.get("hira", item.get("orig", "")) for item in items)
        except Exception:
            pass
    return _kata_to_hira(prepped)


def _extract_lrc_offset_sec(lyrics_text: str) -> float:
    """Parse optional LRC [offset:±ms] header (positive shifts timestamps earlier per LRC spec)."""
    for raw_line in (lyrics_text or "").splitlines():
        m = _LRC_OFFSET_RE.match(raw_line)
        if m:
            try:
                return float(m.group(1)) / 1000.0
            except Exception:
                return 0.0
    return 0.0


def _extract_lrc_timestamp_and_clean_line(
    raw_line: str,
    offset_sec: float = 0.0,
) -> Tuple[Optional[float], str]:
    """Extract optional LRC [mm:ss.xx] timestamp (seconds) and strip tags/timestamps/metadata lines."""
    from .lyrics import is_non_sung_metadata_line

    if _LRC_META_LINE_RE.match(raw_line):
        return None, ""
    line_start_sec: Optional[float] = None
    m = _LRC_TIME_RE.search(raw_line)
    if m:
        try:
            mins = int(m.group(1))
            secs = float(m.group(2))
            line_start_sec = max(0.0, (mins * 60.0 + secs) - float(offset_sec))
        except Exception:
            line_start_sec = None
    if is_non_sung_metadata_line(raw_line, line_ts=line_start_sec):
        return None, ""
    cleaned = _LRC_TIME_RE.sub("", raw_line)
    cleaned = _SECTION_TAG_RE.sub("", cleaned).strip()
    return line_start_sec, cleaned


def tokenize_japanese_moras(lyrics_text: str) -> List[JapaneseMora]:
    """Tokenize multi-line Japanese lyrics (Kanji, Kana, or Romaji) into sung mora units.

    - Strips LRC timestamps ([mm:ss.xx]), metadata tags, and punctuation before tokenization,
      while preserving `line_start_sec` on each mora.
    - Converts topic-marker 'は' to 'wa'.
    - Marks sokuon ('っ') on the preceding mora (`followed_by_sokuon=True`) instead of emitting
      a standalone slur '-' note that steals a pitch note.
    """
    moras: List[JapaneseMora] = []
    idx = 0
    sung_line_idx = 0
    lrc_offset_sec = _extract_lrc_offset_sec(lyrics_text)
    for raw_line in (lyrics_text or "").splitlines():
        line_start_sec, line = _extract_lrc_timestamp_and_clean_line(raw_line, offset_sec=lrc_offset_sec)
        if not line:
            continue

        added_in_line = 0
        if re.fullmatch(r"[A-Za-z0-9\s\-'ー,\.!\?]+", line):
            parts = [p for p in re.split(r"[\s\-,\.!\?]+", line) if p]
            for p in parts:
                low = p.lower().strip("'")
                if not low or (low not in ("ー", "-") and _TIMESTAMP_OR_PUNCT_RE.match(low)):
                    continue
                moras.append(
                    JapaneseMora(
                        index=idx,
                        display=p,
                        romaji="-" if low in ("ー", "-") else low,
                        line_index=sung_line_idx,
                        is_elongation=(low in ("ー", "-")),
                        line_start_sec=line_start_sec,
                    )
                )
                idx += 1
                added_in_line += 1
            if added_in_line > 0:
                sung_line_idx += 1
            continue

        hira = text_to_hiragana(line)
        i = 0
        while i < len(hira):
            ch = hira[i]
            if (
                ch.isspace()
                or ch in "、。！？「」『』・…,.!?()[]【】〈〉《》:：;；~〜\"'`♪♫★☆"
                or ch.isdigit()
            ):
                i += 1
                continue
            # Sokuon 'っ': mark preceding mora for a short stop gap instead of emitting a slur note
            if ch in ("っ", "ッ"):
                if moras and moras[-1].line_index == sung_line_idx:
                    prev = moras[-1]
                    moras[-1] = JapaneseMora(
                        index=prev.index,
                        display=prev.display,
                        romaji=prev.romaji,
                        line_index=prev.line_index,
                        is_elongation=prev.is_elongation,
                        is_sokuon=prev.is_sokuon,
                        line_start_sec=prev.line_start_sec,
                        followed_by_sokuon=True,
                    )
                i += 1
                continue
            pair = hira[i : i + 2]
            if pair in _KANA_TO_ROMAJI:
                moras.append(
                    JapaneseMora(
                        index=idx,
                        display=pair,
                        romaji=_KANA_TO_ROMAJI[pair],
                        line_index=sung_line_idx,
                        line_start_sec=line_start_sec,
                    )
                )
                idx += 1
                added_in_line += 1
                i += 2
                continue
            if ch in _KANA_TO_ROMAJI:
                rom = _KANA_TO_ROMAJI[ch]
                moras.append(
                    JapaneseMora(
                        index=idx,
                        display=ch,
                        romaji=rom,
                        line_index=sung_line_idx,
                        is_elongation=(ch == "ー"),
                        line_start_sec=line_start_sec,
                    )
                )
                idx += 1
                added_in_line += 1
                i += 1
                continue
            if ch in _JP_SMALL_KANA_TO_ROMAJI:
                moras.append(
                    JapaneseMora(
                        index=idx,
                        display=ch,
                        romaji=_JP_SMALL_KANA_TO_ROMAJI[ch],
                        line_index=sung_line_idx,
                        line_start_sec=line_start_sec,
                    )
                )
                idx += 1
                added_in_line += 1
                i += 1
                continue
            if ch in "々ゝゞヽヾ":
                i += 1
                continue
            if ch.isascii() and ch.isalpha():
                # Keep embedded English words intact (e.g., 'deny') instead of letter-splitting
                j = i + 1
                while j < len(hira) and ((hira[j].isascii() and hira[j].isalpha()) or hira[j] == "'"):
                    j += 1
                eng_word = hira[i:j].strip("'")
                if eng_word:
                    low_w = eng_word.lower()
                    # Estimate English syllable count so SynthV can span multi-syllable words via '+'
                    v_groups = re.findall(r"[aeiouy]+", low_w)
                    n_syl = len(v_groups)
                    if low_w.endswith("e") and not low_w.endswith(("le", "ye")) and n_syl > 1:
                        n_syl -= 1
                    n_syl = max(1, n_syl)
                    moras.append(
                        JapaneseMora(
                            index=idx,
                            display=eng_word,
                            romaji=low_w,
                            line_index=sung_line_idx,
                            line_start_sec=line_start_sec,
                        )
                    )
                    idx += 1
                    added_in_line += 1
                    for _ in range(n_syl - 1):
                        moras.append(
                            JapaneseMora(
                                index=idx,
                                display="+",
                                romaji="+",
                                line_index=sung_line_idx,
                                is_elongation=True,
                                line_start_sec=line_start_sec,
                            )
                        )
                        idx += 1
                        added_in_line += 1
                i = j
                continue
            if ch.isalpha():
                moras.append(
                    JapaneseMora(
                        index=idx,
                        display=ch,
                        romaji=ch.lower(),
                        line_index=sung_line_idx,
                        line_start_sec=line_start_sec,
                    )
                )
                idx += 1
                added_in_line += 1
            i += 1

        if added_in_line > 0:
            sung_line_idx += 1
    return moras


def build_svp_japanese_database_meta(database_name: str) -> dict:
    """SynthV track database metadata for isolated Japanese romaji export."""
    return {
        "name": database_name,
        "language": "japanese",
        "phoneset": "romaji",
        "languageOverride": "japanese",
        "phonesetOverride": "romaji",
    }


def detect_japanese_checkpoint_status() -> Tuple[bool, str]:
    """Check whether optional Japanese G2P/alignment packages are installed."""
    has_kakasi = _get_kakasi() is not None
    if has_kakasi:
        return True, "pykakasi_ready (mora_lrc_split_aligner)"
    return False, "kana_fallback_only (install pykakasi for Kanji->Hiragana)"


def cap_japanese_note_holds(
    notes: list,
    time_axis,
    max_hold_sec: float = 2.2,
    max_regular_note_sec: float = 2.8,
) -> list:
    """Cap runaway '+' tails (>2.2s) and reverb-bloated regular mora notes (>2.8s)."""
    if not notes:
        return notes
    max_plus_ticks = max(120, int(round(time_axis.sec_to_tick(max_hold_sec) - time_axis.sec_to_tick(0.0))))
    max_reg_ticks = max(180, int(round(time_axis.sec_to_tick(max_regular_note_sec) - time_axis.sec_to_tick(0.0))))
    out = []
    for n in notes:
        if (
            out
            and n.lyric == "n"
            and out[-1].lyric == "n"
            and abs(int(n.tone) - int(out[-1].tone)) <= 2
            and (n.start_sec - out[-1].end_sec) <= 0.35
        ):
            prev = out[-1]
            new_end_tick = n.position_tick + n.duration_tick
            prev.duration_tick = max(prev.duration_tick, new_end_tick - prev.position_tick)
            prev.end_sec = time_axis.tick_to_sec(prev.position_tick + prev.duration_tick)
            continue
        if n.lyric == "+" and n.duration_tick > max_plus_ticks:
            n.duration_tick = max_plus_ticks
            n.end_sec = time_axis.tick_to_sec(n.position_tick + n.duration_tick)
        elif n.duration_tick > max_reg_ticks:
            n.duration_tick = max_reg_ticks
            n.end_sec = time_axis.tick_to_sec(n.position_tick + n.duration_tick)
        out.append(n)
    return out


def _expand_note_slots_for_moras(
    note_slots: List[Tuple[float, float, int]],
    target_count: int,
    min_split_dur_sec: float = 0.08,
) -> List[Tuple[float, float, int]]:
    """Split the longest note slot(s) until len(note_slots) >= target_count so zero moras are skipped."""
    slots = list(note_slots)
    while len(slots) < target_count and slots:
        best_i = max(range(len(slots)), key=lambda i: slots[i][1] - slots[i][0])
        s, e, midi = slots[best_i]
        dur = e - s
        if dur < min_split_dur_sec:
            break
        mid = s + dur * 0.5
        slots[best_i : best_i + 1] = [(s, mid, midi), (mid, e, midi)]
    return slots


def _map_moras_to_slots(
    moras: List[JapaneseMora],
    note_slots: List[Tuple[float, float, int]],
) -> List[Tuple[float, float, int, str, bool]]:
    """Map moras 1:1 (expanding long notes if needed) or with '+' holds if notes > moras."""
    if not moras or not note_slots:
        return []
    slots = _expand_note_slots_for_moras(note_slots, len(moras))
    n_slots = len(slots)
    n_moras = len(moras)
    out: List[Tuple[float, float, int, str, bool]] = []

    if n_slots == n_moras:
        for (s, e, midi), m in zip(slots, moras):
            out.append((s, e, midi, m.romaji, m.followed_by_sokuon))
        return out

    # More notes than moras: assign every mora in order, extra notes become '+'
    m_idx = 0
    for k, (s, e, midi) in enumerate(slots):
        target_m = min(n_moras - 1, int((k / max(1, n_slots - 1)) * n_moras))
        if target_m > m_idx:
            m_idx = target_m
        m = moras[m_idx]
        if k == 0 or target_m != int(((k - 1) / max(1, n_slots - 1)) * n_moras):
            out.append((s, e, midi, m.romaji, m.followed_by_sokuon))
        else:
            lyric = "-" if m.is_elongation else "+"
            out.append((s, e, midi, lyric, False))
    return out


def build_japanese_aligned_notes(
    moras: List[JapaneseMora],
    raw_notes: list,
    time_axis,
    aligned_note_cls,
) -> list:
    """Build AlignedNote list for Japanese lyrics using LRC windows + automatic note splitting."""
    if not moras or not raw_notes:
        return []

    lines_map: Dict[int, List[JapaneseMora]] = {}
    for m in moras:
        lines_map.setdefault(m.line_index, []).append(m)
    ordered_lines = [lines_map[k] for k in sorted(lines_map.keys())]

    timed_lines = [ln for ln in ordered_lines if ln and ln[0].line_start_sec is not None]
    mapped_slots: List[Tuple[float, float, int, str, bool]] = []

    if len(timed_lines) >= 2:
        first_lrc_sec = min(float(ln[0].line_start_sec) for ln in timed_lines if ln[0].line_start_sec is not None)
        valid_notes = [
            rn for rn in raw_notes
            if float(getattr(rn, "start_sec", 0.0)) >= max(0.0, first_lrc_sec - 0.65)
        ]
        if not valid_notes:
            valid_notes = list(raw_notes)

        used_ids: set[int] = set()
        for li, line_moras in enumerate(ordered_lines):
            t_start = line_moras[0].line_start_sec
            if t_start is None:
                continue
            t_end: Optional[float] = None
            for nxt in ordered_lines[li + 1 :]:
                if nxt and nxt[0].line_start_sec is not None:
                    t_end = float(nxt[0].line_start_sec)
                    break
            win_start = max(0.0, float(t_start) - 0.35)
            max_line_span = max(8.0, min(16.0, len(line_moras) * 0.85))
            raw_end = (t_end - 0.05) if t_end is not None else (float(t_start) + max_line_span)
            win_end = min(raw_end, float(t_start) + max_line_span)

            line_slots: List[Tuple[float, float, int]] = []
            for idx_n, rn in enumerate(valid_notes):
                if idx_n in used_ids:
                    continue
                st = float(getattr(rn, "start_sec", 0.0))
                en = float(getattr(rn, "end_sec", st + 0.1))
                if win_start <= st < win_end:
                    # Stop before instrumental bridge bleed if there's a >3.5s silence gap mid-line
                    if line_slots and (st - line_slots[-1][1]) > 3.5:
                        break
                    # Cap runaway reverb tails BEFORE note-splitting
                    if (en - st) > 2.8:
                        en = st + 2.8
                    used_ids.add(idx_n)
                    line_slots.append((st, en, int(getattr(rn, "midi_note", 60))))
            if not line_slots:
                continue
            mapped_slots.extend(_map_moras_to_slots(line_moras, line_slots))
    else:
        all_slots = [
            (float(rn.start_sec), float(rn.end_sec), int(rn.midi_note))
            for rn in raw_notes
        ]
        mapped_slots = _map_moras_to_slots(moras, all_slots)

    mapped_slots.sort(key=lambda x: x[0])
    aligned_notes = []
    for idx_out, (st, en, midi, lyric_tok, has_sokuon) in enumerate(mapped_slots):
        # Subtle 45ms geminate stop gap when followed by sokuon 'っ'
        adj_en = max(st + 0.06, en - 0.045) if (has_sokuon and (en - st) > 0.12) else en
        pos_tick = time_axis.sec_to_tick(st)
        end_tick = time_axis.sec_to_tick(adj_en)
        dur_tick = max(30, end_tick - pos_tick)
        aligned_notes.append(
            aligned_note_cls(
                position_tick=pos_tick,
                duration_tick=dur_tick,
                tone=int(midi),
                lyric=lyric_tok,
                start_sec=st,
                end_sec=adj_en,
                word_index=idx_out,
                confidence=1.0,
            )
        )
    return aligned_notes


def align_japanese_moras_to_notes(
    moras: List[JapaneseMora],
    raw_notes: list,
    min_note_sec: float = 0.06,
) -> List[Tuple[int, str, str, int]]:
    """Legacy index-based mapper kept for backwards compatibility."""
    if not raw_notes or not moras:
        return []
    n_notes = len(raw_notes)
    n_moras = len(moras)
    mappings: List[Tuple[int, str, str, int]] = []
    m_idx = 0
    for note_i in range(n_notes):
        target_m = min(n_moras - 1, int((note_i / max(1, n_notes - 1)) * n_moras))
        if target_m > m_idx:
            m_idx = target_m
        m = moras[m_idx]
        if note_i == 0 or target_m != int(((note_i - 1) / max(1, n_notes - 1)) * n_moras):
            mappings.append((note_i, m.romaji, m.romaji, m.line_index))
        else:
            mappings.append((note_i, "-" if m.is_elongation else "+", m.romaji, m.line_index))
    return mappings


def detect_lyrics_language(lyrics_text: str) -> str:
    """Heuristic auto-detect between 'ja' and 'en' based on kana/kanji presence."""
    if not lyrics_text:
        return "en"
    jp_chars = sum(
        1 for ch in lyrics_text
        if ("぀" <= ch <= "ゟ")
        or ("゠" <= ch <= "ヿ")
        or ("一" <= ch <= "鿿")
    )
    return "ja" if jp_chars >= 3 else "en"


def normalize_japanese_particles_and_qa(notes: list, expected_moras: int = 0) -> dict:
    """Normalize grammatical particles on JP notes and return a QA summary dict."""
    particles_fixed = 0
    for n in notes:
        tok = (n.lyric or "").strip()
        if tok in _JP_PARTICLE_MAP:
            n.lyric = _JP_PARTICLE_MAP[tok]
            particles_fixed += 1

    note_count = len(notes)
    drift = (note_count - expected_moras) if expected_moras > 0 else 0
    return {
        "particles_fixed": particles_fixed,
        "expected_moras": expected_moras,
        "aligned_notes": note_count,
        "mora_drift": drift,
        "mora_flag": (expected_moras > 0 and abs(drift) > max(12, int(expected_moras * 0.08))),
    }


def strip_timestamp_and_noise_notes(notes: list) -> list:
    """Drop stray timestamp/digit/colon notes that leaked from LRC/subtitle lyrics."""
    if not notes:
        return notes
    cleaned = []
    for n in notes:
        lyric = (n.lyric or "").strip()
        if lyric not in ("+", "-") and _TIMESTAMP_OR_PUNCT_RE.match(lyric):
            continue
        cleaned.append(n)
    return cleaned


def prune_leading_stub_notes(notes: list, max_lead_gap_sec: float = 0.25) -> list:
    """Remove stray leading continuation/stub pairs before the first real mora."""
    if len(notes) < 2:
        return notes
    out = list(notes)
    tok0 = (out[0].lyric or "").strip()
    tok1 = (out[1].lyric or "").strip()
    dur0 = max(0.0, float(out[0].end_sec) - float(out[0].start_sec))
    gap01 = max(0.0, float(out[1].start_sec) - float(out[0].end_sec))
    if tok0 in ("a", "aa", "") and tok1 == "+" and dur0 <= 0.35 and gap01 <= max_lead_gap_sec:
        out = out[2:]
    return out


def trim_japanese_tail_to_audio(notes: list, audio_duration_sec: float | None, time_axis) -> list:
    """Clamp or drop trailing Japanese notes that overrun the vocal/off-vocal stem."""
    if not notes or not audio_duration_sec or audio_duration_sec <= 0.0:
        return notes
    limit_sec = float(audio_duration_sec) + 0.05
    kept = []
    for n in notes:
        start_s = float(n.start_sec)
        end_s = float(n.end_sec)
        if start_s >= limit_sec:
            continue
        if end_s > limit_sec:
            clamped_end = max(start_s + 0.06, limit_sec)
            start_tick = int(n.position_tick)
            end_tick = max(start_tick + 30, time_axis.sec_to_tick(clamped_end))
            n.duration_tick = end_tick - start_tick
            n.end_sec = time_axis.tick_to_sec(end_tick)
        kept.append(n)
    return kept


def sanitize_japanese_notes(
    notes: list,
    time_axis,
    min_note_sec: float = 0.075,
    audio_duration_sec: float | None = None,
) -> list:
    """Sanitize JP notes: replace small kana, strip noise, prune leading stub, trim tail."""
    if not notes:
        return notes
    for n in notes:
        tok = (n.lyric or "").strip()
        if tok in _JP_SMALL_KANA_TO_ROMAJI:
            n.lyric = _JP_SMALL_KANA_TO_ROMAJI[tok]
        elif tok in _JP_PARTICLE_MAP:
            n.lyric = _JP_PARTICLE_MAP[tok]

    cleaned = strip_timestamp_and_noise_notes(list(notes))
    cleaned = prune_leading_stub_notes(cleaned)
    cleaned = trim_japanese_tail_to_audio(cleaned, audio_duration_sec, time_axis)
    return cleaned


def moras_to_mms_words(moras: List[JapaneseMora]) -> list:
    """Convert JapaneseMora list into LyricWord objects for torchaudio MMS_FA acoustic alignment."""
    from .lyrics import LyricWord

    out = []
    prev_vowel = "a"
    for i, m in enumerate(moras):
        tok = re.sub(r"[^a-z]", "", (m.romaji or "").lower())
        if not tok:
            tok = prev_vowel
        else:
            for ch in reversed(tok):
                if ch in "aeiou":
                    prev_vowel = ch
                    break
        out.append(
            LyricWord(
                index=i,
                display=m.romaji,
                align_token=tok,
                syllables=1,
                line_index=m.line_index,
                stanza_index=0,
                line_start_sec=m.line_start_sec,
            )
        )
    return out


def _chunk_japanese_moras(moras: List[JapaneseMora], max_moras: int = 4) -> List[List[JapaneseMora]]:
    """Split a long unspaced Japanese mora list into 3-4 mora chunks for reliable MMS_FA anchoring.

    - Never splits a trailing 'n', elongation ('-'), or sokuon away from its preceding mora.
    - Prefers splitting right after common particle/boundary moras when chunk length >= 3.
    - Avoids leaving a tiny 1-mora orphan at the end by merging it into the previous chunk.
    """
    if len(moras) <= max_moras:
        return [moras] if moras else []

    boundary_romaji = {"wa", "ga", "o", "ni", "de", "to", "no", "e", "te", "ta", "ka", "mo"}
    chunks: List[List[JapaneseMora]] = []
    cur: List[JapaneseMora] = []

    for i, m in enumerate(moras):
        cur.append(m)
        nxt = moras[i + 1] if i + 1 < len(moras) else None
        # Do not cut right before a bound mora (elongation, sokuon, or moraic 'n')
        next_is_bound = bool(
            nxt is not None
            and (nxt.is_elongation or nxt.is_sokuon or (nxt.romaji or "").lower() in ("n", "-"))
        )
        if next_is_bound:
            continue

        at_soft_boundary = len(cur) >= 3 and (m.romaji or "").lower() in boundary_romaji
        at_hard_limit = len(cur) >= max_moras
        if at_soft_boundary or at_hard_limit:
            chunks.append(cur)
            cur = []

    if cur:
        if len(cur) == 1 and chunks:
            chunks[-1].extend(cur)
        else:
            chunks.append(cur)

    return chunks


def tokenize_japanese_words_and_moras(lyrics_text: str) -> Tuple[list, List[List[JapaneseMora]]]:
    """Group Japanese lyrics into whole romaji LyricWords for high-confidence MMS_FA alignment.

    Returns (mms_words, word_mora_groups) where each LyricWord corresponds 1:1 to a list
    of JapaneseMora tokens from the same whitespace-delimited word.
    """
    from .lyrics import LyricWord

    mms_words = []
    word_mora_groups: List[List[JapaneseMora]] = []
    mora_idx = 0
    word_idx = 0
    sung_line_idx = 0
    lrc_offset_sec = _extract_lrc_offset_sec(lyrics_text)

    for raw_line in (lyrics_text or "").splitlines():
        line_start_sec, line = _extract_lrc_timestamp_and_clean_line(raw_line, offset_sec=lrc_offset_sec)
        if not line:
            continue

        # Split on whitespace and Japanese/ASCII punctuation, then sub-chunk long unspaced phrases
        raw_chunks = [c for c in re.split(r"[\s　、。！？,!?;:・/]+", line) if c.strip()]
        added_words_in_line = 0
        for chunk in raw_chunks:
            chunk_moras = tokenize_japanese_moras(chunk)
            if not chunk_moras:
                continue
            for sub_moras in _chunk_japanese_moras(chunk_moras, max_moras=4):
                reindexed: List[JapaneseMora] = []
                for m in sub_moras:
                    reindexed.append(
                        JapaneseMora(
                            index=mora_idx,
                            display=m.display,
                            romaji=m.romaji,
                            line_index=sung_line_idx,
                            is_elongation=m.is_elongation,
                            is_sokuon=m.is_sokuon,
                            line_start_sec=line_start_sec,
                            followed_by_sokuon=m.followed_by_sokuon,
                        )
                    )
                    mora_idx += 1

                romaji_word = "".join(re.sub(r"[^a-z]", "", (m.romaji or "").lower()) for m in reindexed)
                if not romaji_word:
                    romaji_word = "a"
                mms_words.append(
                    LyricWord(
                        index=word_idx,
                        display=" ".join(m.romaji for m in reindexed),
                        align_token=romaji_word,
                        syllables=len(reindexed),
                        line_index=sung_line_idx,
                        stanza_index=0,
                        line_start_sec=line_start_sec,
                    )
                )
                word_mora_groups.append(reindexed)
                word_idx += 1
                added_words_in_line += 1

        if added_words_in_line > 0:
            sung_line_idx += 1

    return mms_words, word_mora_groups


def _merge_slots_to_count(
    word_slots: List[Tuple[float, float, int]],
    target_count: int,
) -> List[Tuple[float, float, int]]:
    """Merge over-segmented micro-notes down to target_count without bridging large silence gaps."""
    slots = list(word_slots)
    while len(slots) > target_count and len(slots) > 1:
        # Pick the shortest note, preferring merges that do NOT bridge a >0.35s silence gap
        best_pair = None
        best_score = (1e9, 1e9)
        for i in range(len(slots) - 1):
            a_st, a_en, a_midi = slots[i]
            b_st, b_en, b_midi = slots[i + 1]
            gap = max(0.0, b_st - a_en)
            merged_dur = b_en - a_st
            gap_pen = 10.0 if gap > 0.35 else gap
            dur_pen = 5.0 if merged_dur > 2.8 else 0.0
            score = (gap_pen + dur_pen, min(a_en - a_st, b_en - b_st) + abs(a_midi - b_midi) * 0.02)
            if score < best_score:
                best_score = score
                best_pair = i
        if best_pair is None:
            break
        a_st, a_en, a_midi = slots[best_pair]
        b_st, b_en, b_midi = slots[best_pair + 1]
        keep_midi = a_midi if (a_en - a_st) >= (b_en - b_st) else b_midi
        slots[best_pair : best_pair + 2] = [(a_st, min(b_en, a_st + 2.8), keep_midi)]
    return slots


def build_japanese_notes_from_mms_words(
    word_mora_groups: List[List[JapaneseMora]],
    aligned_mms_words: list,
    raw_notes: list,
    time_axis,
    aligned_note_cls,
) -> Tuple[list, list]:
    """Map MMS_FA-aligned romaji words onto game_large raw_notes while preserving exact pitches.

    - Uses MMS_FA word [start_sec, end_sec] spans strictly to decide which game_large notes
      belong to each word (fixing phrase timing and drift).
    - UTAU / Fast-Singing Anchor-to-Anchor Fallback: whenever a contiguous run of >=2 words
      has collapsed MMS_FA confidence (< 0.10), ignores MMS_FA timestamps for that run and
      maps its moras directly across the actual game_large notes between the previous good
      anchor and the next good anchor.
    - Keeps game_large MIDI pitches 100% intact (never overwrites pitches from FCPE).
    - Emits '+' holds (never '-' slurs) when a word spans extra notes, and splits the longest
      note(s) in a word's span when moras > notes so zero moras are dropped.
    """
    if not word_mora_groups or not aligned_mms_words or not raw_notes:
        return [], []

    aligned_by_idx = {}
    for aw in aligned_mms_words:
        w_obj = getattr(aw, "word", None)
        w_idx = getattr(w_obj, "index", None) if w_obj is not None else getattr(aw, "index", None)
        if w_idx is not None:
            aligned_by_idx[int(w_idx)] = aw

    sorted_raw = sorted(raw_notes, key=lambda rn: float(getattr(rn, "start_sec", 0.0)))
    used_raw: set[int] = set()
    mapped_slots: List[Tuple[float, float, int, str, bool]] = []
    flags: list = []
    last_midi = int(getattr(sorted_raw[0], "midi_note", 60))

    n_words = len(word_mora_groups)
    # Precompute word spans & confidences
    word_meta = []
    for wi, moras in enumerate(word_mora_groups):
        aw = aligned_by_idx.get(wi)
        if aw is None:
            word_meta.append(None)
            continue
        w_start = float(getattr(aw, "start_sec", 0.0))
        w_end = max(w_start + 0.06, float(getattr(aw, "end_sec", w_start + 0.2)))
        w_conf = float(getattr(aw, "confidence", 1.0))
        lrc_start = moras[0].line_start_sec if moras else None
        if lrc_start is not None and w_start < (float(lrc_start) - 5.0):
            w_start = max(0.0, float(lrc_start) - 0.35)
            if w_end <= w_start + 0.06:
                w_end = w_start + max(0.4, len(moras) * 0.25)
        word_meta.append((w_start, w_end, w_conf, lrc_start))

    wi = 0
    while wi < n_words:
        meta = word_meta[wi]
        if meta is None:
            wi += 1
            continue
        w_start, w_end, w_conf, lrc_start = meta
        moras = word_mora_groups[wi]

        # Detect contiguous collapsed-confidence run (UTAU / ultra-fast singing fallback)
        if w_conf < 0.10:
            run_end = wi
            while (
                run_end + 1 < n_words
                and word_meta[run_end + 1] is not None
                and word_meta[run_end + 1][2] < 0.10
            ):
                # Do NOT merge a run across a >2.5s instrumental break between consecutive words
                prev_end = word_meta[run_end][1]
                nxt_st = word_meta[run_end + 1][0]
                if (nxt_st - prev_end) > 2.5:
                    break
                run_end += 1

            if run_end > wi:
                # Anchor-to-anchor bounds: do not reach back across a >2.5s instrumental break
                prev_mapped_end = mapped_slots[-1][1] if mapped_slots else 0.0
                if mapped_slots and (w_start - prev_mapped_end) <= 2.5:
                    span_lo = prev_mapped_end - 0.04
                else:
                    span_lo = max(prev_mapped_end, w_start - 1.2)

                next_good_start = 1e9
                for nxt_i in range(run_end + 1, n_words):
                    if word_meta[nxt_i] is not None:
                        next_good_start = word_meta[nxt_i][0]
                        break
                run_last_end = word_meta[run_end][1]
                if next_good_start < 1e8 and (next_good_start - run_last_end) <= 2.5:
                    span_hi = next_good_start - 0.02
                elif next_good_start < 1e8:
                    span_hi = min(next_good_start - 0.02, run_last_end + 2.2)
                else:
                    span_hi = float(getattr(sorted_raw[-1], "end_sec", w_end)) + 0.15

                run_moras: List[JapaneseMora] = []
                for r_i in range(wi, run_end + 1):
                    run_moras.extend(word_mora_groups[r_i])
                    rm_meta = word_meta[r_i]
                    if rm_meta is not None:
                        flags.append(
                            {
                                "time_sec": round(rm_meta[0], 3),
                                "word": "".join(m.romaji for m in word_mora_groups[r_i]),
                                "confidence": round(rm_meta[2], 3),
                                "reason": "anchor_fallback_low_confidence",
                            }
                        )

                # Collect raw notes and split into contiguous clusters across >2.5s silence gaps
                # so instrumental-break vocal-bleed islands never steal real phrase moras.
                span_clusters: List[List[Tuple[int, float, float, int]]] = []
                for ri, rn in enumerate(sorted_raw):
                    if ri in used_raw:
                        continue
                    st = float(getattr(rn, "start_sec", 0.0))
                    en = float(getattr(rn, "end_sec", st + 0.1))
                    mid = 0.5 * (st + en)
                    if span_lo <= mid <= span_hi:
                        if (en - st) > 2.8:
                            en = st + 2.8
                        midi_val = int(getattr(rn, "midi_note", last_midi))
                        if not span_clusters or (st - span_clusters[-1][-1][2]) > 2.5:
                            span_clusters.append([(ri, st, en, midi_val)])
                        else:
                            span_clusters[-1].append((ri, st, en, midi_val))

                span_notes: List[Tuple[int, float, float, int]] = []
                if len(span_clusters) == 1:
                    span_notes = span_clusters[0]
                elif len(span_clusters) > 1:
                    target_n = len(run_moras)
                    ref_start = float(lrc_start) if lrc_start is not None else w_start
                    span_notes = min(
                        span_clusters,
                        key=lambda cl: (abs(len(cl) - target_n) + abs(cl[0][1] - ref_start) * 0.4, -len(cl)),
                    )

                if len(span_notes) >= 2:
                    for ri, _st, _en, midi_val in span_notes:
                        used_raw.add(ri)
                        last_midi = midi_val
                    raw_slots = [(st, en, mv) for (_ri, st, en, mv) in span_notes]
                    merged = _merge_slots_to_count(raw_slots, len(run_moras))
                    slots = _expand_note_slots_for_moras(merged, len(run_moras))
                    for (s, e, midi), m in zip(slots, run_moras):
                        mapped_slots.append((s, e, midi, m.romaji, m.followed_by_sokuon))
                    wi = run_end + 1
                    continue
                else:
                    # Drop the pre-added flags for this run and fall through to per-word handling
                    del flags[-(run_end - wi + 1) :]

        # Standard per-word mapping
        next_start = 1e9
        for nxt_i in range(wi + 1, n_words):
            if word_meta[nxt_i] is not None:
                next_start = word_meta[nxt_i][0]
                break

        win_lo = max(0.0, w_start - 0.07)
        win_hi = min(w_end + 0.07, next_start - 0.02) if next_start < 1e8 else (w_end + 0.15)
        if win_hi <= win_lo:
            win_hi = w_end + 0.05

        candidate_clusters: List[List[Tuple[int, float, float, int]]] = []
        for ri, rn in enumerate(sorted_raw):
            if ri in used_raw:
                continue
            st = float(getattr(rn, "start_sec", 0.0))
            en = float(getattr(rn, "end_sec", st + 0.1))
            mid = 0.5 * (st + en)
            if (win_lo <= st <= win_hi) or (w_start <= mid <= w_end):
                if (en - st) > 2.8:
                    en = st + 2.8
                midi_val = int(getattr(rn, "midi_note", last_midi))
                if not candidate_clusters or (st - candidate_clusters[-1][-1][2]) > 3.5:
                    candidate_clusters.append([(ri, st, en, midi_val)])
                else:
                    candidate_clusters[-1].append((ri, st, en, midi_val))

        word_slots: List[Tuple[float, float, int]] = []
        if candidate_clusters:
            if len(candidate_clusters) == 1:
                chosen_cluster = candidate_clusters[0]
            else:
                n_m = len(moras)
                def _cluster_cost(cl):
                    count_diff = abs(len(cl) - n_m)
                    lrc_pen = abs(cl[0][1] - float(lrc_start)) * 0.5 if lrc_start is not None else 0.0
                    return (count_diff + lrc_pen, -len(cl))
                chosen_cluster = min(candidate_clusters, key=_cluster_cost)
            for ri, st, en, midi_val in chosen_cluster:
                used_raw.add(ri)
                last_midi = midi_val
                word_slots.append((st, en, midi_val))

        if not word_slots:
            nearest = min(
                sorted_raw,
                key=lambda rn: abs(0.5 * (float(rn.start_sec) + float(rn.end_sec)) - 0.5 * (w_start + w_end)),
            )
            near_midi = int(getattr(nearest, "midi_note", last_midi))
            last_midi = near_midi
            word_slots = [(w_start, min(w_end, w_start + 2.8), near_midi)]

        n_moras = len(moras)
        word_slots = _merge_slots_to_count(word_slots, n_moras)
        slots = _expand_note_slots_for_moras(word_slots, n_moras)
        for (s, e, midi), m in zip(slots, moras):
            mapped_slots.append((s, e, midi, m.romaji, m.followed_by_sokuon))

        if w_conf < 0.15:
            flags.append(
                {
                    "time_sec": round(w_start, 3),
                    "word": "".join(m.romaji for m in moras),
                    "confidence": round(w_conf, 3),
                    "reason": "low_alignment_confidence",
                }
            )
        wi += 1

    mapped_slots.sort(key=lambda x: x[0])
    aligned_notes = []
    for idx_out, (st, en, midi, lyric_tok, has_sokuon) in enumerate(mapped_slots):
        adj_en = max(st + 0.06, en - 0.045) if (has_sokuon and (en - st) > 0.12) else en
        pos_tick = time_axis.sec_to_tick(st)
        end_tick = time_axis.sec_to_tick(adj_en)
        dur_tick = max(30, end_tick - pos_tick)
        aligned_notes.append(
            aligned_note_cls(
                position_tick=pos_tick,
                duration_tick=dur_tick,
                tone=int(midi),
                lyric=lyric_tok,
                start_sec=st,
                end_sec=adj_en,
                word_index=idx_out,
                confidence=1.0,
            )
        )
    return aligned_notes, flags


@dataclass
class _LyricLineBlock:
    line_index: int
    moras: List[JapaneseMora]
    lrc_start_sec: Optional[float]
    mms_anchor_start: Optional[float]
    mms_anchor_end: Optional[float]
    mms_confidence: float


def _build_lyric_line_blocks(
    word_mora_groups: List[List[JapaneseMora]],
    aligned_mms_words: list,
    max_block_moras: int = 24,
) -> List[_LyricLineBlock]:
    """Group word_mora_groups into lyric lines with sparse LRC / MMS_FA phrase anchors.

    MMS_FA is NEVER used for per-word or per-mora timing here—only aggregated into a
    sparse phrase-level start/end hint with a confidence score so high-confidence anchors
    guide phrase placement while low-confidence (e.g., fast UTAU) runs defer completely to
    game_large note onsets.
    """
    aligned_by_idx = {}
    for aw in (aligned_mms_words or []):
        w_obj = getattr(aw, "word", None)
        w_idx = getattr(w_obj, "index", None) if w_obj is not None else getattr(aw, "index", None)
        if w_idx is not None:
            aligned_by_idx[int(w_idx)] = aw

    # Group by original line_index preserving order
    grouped: List[Tuple[int, List[Tuple[int, List[JapaneseMora]]]]] = []
    for wi, moras in enumerate(word_mora_groups):
        if not moras:
            continue
        li = int(moras[0].line_index)
        if not grouped or grouped[-1][0] != li:
            grouped.append((li, [(wi, moras)]))
        else:
            grouped[-1][1].append((wi, moras))

    # Split abnormally long un-newlined blocks (> max_block_moras) at word boundaries
    chunked_lines: List[Tuple[int, List[Tuple[int, List[JapaneseMora]]], bool]] = []
    for li, items in grouped:
        total_m = sum(len(ms) for _, ms in items)
        if total_m <= max_block_moras:
            chunked_lines.append((li, items, True))
            continue
        cur: List[Tuple[int, List[JapaneseMora]]] = []
        cur_m = 0
        is_first = True
        for wi, ms in items:
            if cur and cur_m + len(ms) > max_block_moras:
                chunked_lines.append((li, cur, is_first))
                is_first = False
                cur = [(wi, ms)]
                cur_m = len(ms)
            else:
                cur.append((wi, ms))
                cur_m += len(ms)
        if cur:
            chunked_lines.append((li, cur, is_first))

    blocks: List[_LyricLineBlock] = []
    for li, items, is_first_chunk in chunked_lines:
        moras: List[JapaneseMora] = []
        lrc_start: Optional[float] = None
        mms_starts: List[Tuple[float, float]] = []
        mms_ends: List[float] = []
        confs: List[float] = []

        for wi, ms in items:
            moras.extend(ms)
            if is_first_chunk and lrc_start is None and ms[0].line_start_sec is not None:
                lrc_start = float(ms[0].line_start_sec)
            aw = aligned_by_idx.get(wi)
            if aw is not None:
                st = float(getattr(aw, "start_sec", 0.0))
                en = float(getattr(aw, "end_sec", st + 0.1))
                cf = float(getattr(aw, "confidence", 0.0))
                mms_starts.append((st, cf))
                mms_ends.append(en)
                confs.append(cf)

        mms_anchor_start: Optional[float] = None
        mms_anchor_end: Optional[float] = None
        mms_conf = 0.0
        if mms_starts:
            mms_anchor_start = mms_starts[0][0]
            mms_anchor_end = max(mms_ends)
            # Use top-half confidence so one mumbled syllable does not kill a solid line anchor
            sorted_c = sorted(confs, reverse=True)
            top_k = max(1, (len(sorted_c) + 1) // 2)
            mms_conf = sum(sorted_c[:top_k]) / float(top_k)

        blocks.append(
            _LyricLineBlock(
                line_index=li,
                moras=moras,
                lrc_start_sec=lrc_start,
                mms_anchor_start=mms_anchor_start,
                mms_anchor_end=mms_anchor_end,
                mms_confidence=mms_conf,
            )
        )
    return blocks


def _calibrate_and_validate_lrc_blocks(
    blocks: List[_LyricLineBlock],
    raw_slots: List[Tuple[float, float, int]],
) -> None:
    """Validate and globally offset-calibrate LRC anchors against acoustic MMS_FA / vocal slots.

    - Consistent clean LRC (|median_delta| <= 1.5s, MAD <= 1.5s): preserved unchanged.
    - Consistent uniform intro/master shift (1.5s < |median_delta| <= 15.0s, MAD <= 1.5s,
      >=70% inliers within ±2.5s): shifts all LRC timestamps by median_delta.
    - Non-uniform cut/drift/version mismatch (MAD > 1.5s, |median_delta| > 15.0s, or
      <60% inliers): soft-falls-back by clearing lrc_start_sec so onset+CTC+MMS_FA align cleanly.
    - Per-line outlier guard: even when global LRC passes, individual lines diverging >4.5s from
      a confident MMS_FA anchor (>=0.25) soft-fall-back to audio alignment.
    """
    timed_blocks = [b for b in blocks if b.lrc_start_sec is not None]
    if len(timed_blocks) < 2 or not raw_slots:
        return

    from statistics import median

    deltas = [
        float(b.mms_anchor_start) - float(b.lrc_start_sec)
        for b in timed_blocks
        if b.mms_anchor_start is not None and b.mms_confidence >= 0.20
    ]

    if len(deltas) >= 3:
        med_delta = float(median(deltas))
        abs_devs = [abs(d - med_delta) for d in deltas]
        mad = float(median(abs_devs))
        inlier_ratio = sum(1 for dev in abs_devs if dev <= 2.5) / float(len(deltas))

        if abs(med_delta) <= 1.5 and mad <= 1.5 and inlier_ratio >= 0.60:
            pass
        elif 1.5 < abs(med_delta) <= 15.0 and mad <= 1.5 and inlier_ratio >= 0.70:
            for b in timed_blocks:
                b.lrc_start_sec = max(0.0, float(b.lrc_start_sec) + med_delta)
            print(
                f"[Stage 3-JA] Calibrated global LRC offset: {med_delta:+.2f}s "
                f"(MAD={mad:.2f}s, inliers={inlier_ratio:.0%}, n={len(deltas)})."
            )
        else:
            for b in blocks:
                b.lrc_start_sec = None
            print(
                f"[Stage 3-JA] LRC mismatch detected (median_delta={med_delta:+.2f}s, "
                f"MAD={mad:.2f}s, inliers={inlier_ratio:.0%}); falling back to soft audio/CTC alignment."
            )
            return

        demoted = 0
        for b in timed_blocks:
            if (
                b.lrc_start_sec is not None
                and b.mms_anchor_start is not None
                and b.mms_confidence >= 0.25
                and abs(float(b.lrc_start_sec) - float(b.mms_anchor_start)) > 4.5
            ):
                b.lrc_start_sec = None
                demoted += 1
        if demoted:
            print(
                f"[Stage 3-JA] Soft-demoted {demoted} discordant LRC line(s) "
                "(>4.5s from confident audio anchor)."
            )
        return

    # Sparse / low-confidence MMS_FA (e.g. fast UTAU): run span sanity guard against vocal track end
    last_vocal_end = float(raw_slots[-1][1])
    max_lrc = max(float(b.lrc_start_sec) for b in timed_blocks)
    if max_lrc > last_vocal_end + 5.0:
        for b in blocks:
            b.lrc_start_sec = None
        print(
            f"[Stage 3-JA] LRC extends past vocal end ({max_lrc:.1f}s > {last_vocal_end:.1f}s); "
            "falling back to soft onset/CTC alignment."
        )


_JP_VOWEL_CHARS = ("a", "i", "u", "e", "o", "n")
_JP_VOWEL_TO_IDX = {ch: i for i, ch in enumerate(_JP_VOWEL_CHARS)}
_JP_CONSONANT_CHARS = "bcdfghjklmnpqrstvwyz"


def _extract_mora_phonemes(romaji: str) -> Tuple[str, int]:
    """Return (leading_consonant_char_or_empty, vowel_class_idx 0..5) for a Japanese romaji mora."""
    tok = re.sub(r"[^a-z]", "", (romaji or "").lower())
    if not tok:
        return "", 0
    if tok == "n":
        return "", 5
    # Core vowel is the last vowel in the mora (e.g. 'kyo' -> 'o', 'sha' -> 'a', 'tsu' -> 'u')
    v_idx = 0
    for ch in reversed(tok):
        if ch in _JP_VOWEL_TO_IDX:
            v_idx = _JP_VOWEL_TO_IDX[ch]
            break
    lead = tok[0] if (tok[0] in _JP_CONSONANT_CHARS) else ""
    if tok.startswith("ch"):
        lead = "t"
    elif tok.startswith("sh"):
        lead = "s"
    elif tok.startswith("ts"):
        lead = "t"
    elif tok.startswith("fu"):
        lead = "h"
    return lead, v_idx


def _build_note_acoustic_profiles(
    raw_slots: List[Tuple[float, float, int]],
    ctc_emissions: Optional[dict],
) -> Tuple[Optional[List[Tuple[float, ...]]], Optional[List[dict[str, float]]]]:
    """Precompute per-note relative CTC vowel costs and consonant onset costs from MMS_FA log_probs.

    Returns (vowel_costs, cons_costs) where:
      - vowel_costs[j][v] is the cost (lower is better; winning vowel = -0.75, mismatch up to +1.65)
        of assigning vowel class v in (a, i, u, e, o, n) to game_large note j.
      - cons_costs[j][c] is the onset cost adjustment ([-0.35, +0.25]) for leading consonant c.
    """
    if not ctc_emissions or not raw_slots:
        return None, None
    log_probs = ctc_emissions.get("log_probs")
    sec_per_frame = float(ctc_emissions.get("sec_per_frame", 0.0))
    char_to_id = ctc_emissions.get("char_to_id") or {}
    if log_probs is None or sec_per_frame <= 0.0 or not char_to_id:
        return None, None

    import numpy as np

    lp = np.asarray(log_probs, dtype=np.float32)
    if lp.ndim != 2 or lp.shape[0] < 4:
        return None, None
    n_frames, n_vocab = lp.shape

    vowel_cols = [char_to_id.get(ch, -1) for ch in _JP_VOWEL_CHARS]
    if any(c < 0 or c >= n_vocab for c in vowel_cols[:5]):
        return None, None
    # Fallback if 'n' missing
    if vowel_cols[5] < 0 or vowel_cols[5] >= n_vocab:
        vowel_cols[5] = vowel_cols[0]

    cons_cols = {ch: char_to_id[ch] for ch in _JP_CONSONANT_CHARS if ch in char_to_id and 0 <= char_to_id[ch] < n_vocab}
    cons_col_list = list(cons_cols.values())

    vowel_costs: List[Tuple[float, ...]] = []
    cons_costs: List[dict[str, float]] = []

    for st, en, _midi in raw_slots:
        dur = max(0.04, en - st)
        f0 = max(0, min(n_frames - 1, int(st / sec_per_frame)))
        f1 = max(f0 + 1, min(n_frames, int(en / sec_per_frame) + 1))
        seg = lp[f0:f1, vowel_cols]  # [L, 6]

        # Top-half mean per vowel class: robust to brief leading consonant / trailing breath frames
        seg_len = seg.shape[0]
        if seg_len <= 2:
            raw_v = seg.max(axis=0)
        else:
            k_top = max(1, (seg_len + 1) // 2)
            part = np.partition(seg, seg_len - k_top, axis=0)[seg_len - k_top :]
            raw_v = part.mean(axis=0)

        max_v = float(raw_v.max())
        if float(seg.max()) < -6.5:
            # Dead / <blank>-dominated CTC frames (<0.15% vowel prob): emit neutral scores
            # so noise-floor log-probs never inject spurious vowel/consonant preferences.
            vowel_costs.append((0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
            cons_costs.append({})
            continue
        # Relative cost: top vowel = -0.75 (strong reward), 2.4+ log-prob gap = +1.65 (strong penalty)
        v_c = tuple(round(min(2.4, max(0.0, max_v - float(val))) - 0.75, 4) for val in raw_v)
        vowel_costs.append(v_c)

        # Consonant onset window: 40ms pre-utterance to first 110ms (or 55% of note)
        c_f0 = max(0, min(n_frames - 1, int(max(0.0, st - 0.04) / sec_per_frame)))
        c_f1 = max(c_f0 + 1, min(n_frames, int((st + min(0.11, dur * 0.55)) / sec_per_frame) + 1))
        c_dict: dict[str, float] = {}
        if cons_col_list:
            c_seg = lp[c_f0:c_f1, cons_col_list]
            c_max_per_col = c_seg.max(axis=0)
            baseline = float(np.median(c_max_per_col))
            for ch, col_i in cons_cols.items():
                peak = float(lp[c_f0:c_f1, col_i].max())
                delta = peak - baseline
                if delta >= 1.5:
                    c_dict[ch] = -0.35
                elif delta >= 0.6:
                    c_dict[ch] = -0.15
                elif delta <= -1.2:
                    c_dict[ch] = 0.20
                else:
                    c_dict[ch] = 0.0
        cons_costs.append(c_dict)

    return vowel_costs, cons_costs


def _align_line_moras_acoustically(
    moras: List[JapaneseMora],
    line_notes: List[Tuple[float, float, int]],
    note_indices: List[int],
    vowel_costs: Optional[List[Tuple[float, ...]]],
    cons_costs: Optional[List[dict[str, float]]],
) -> List[Tuple[float, float, int]]:
    """Align M moras onto K game_large notes inside a single locked line using CTC acoustic scores.

    - If K == M: returns line_notes 1:1 untouched.
    - If K < M (game_large merged repeated-pitch moras): iteratively splits the note where
      splitting maximizes duration + acoustic fit for the resulting mora pair.
    - If K > M (game_large split a vibrato/held note): iteratively merges the adjacent pair
      with minimal pitch/gap/acoustic disruption.
    """
    n_moras = len(moras)
    slots = list(line_notes)
    if not slots or n_moras <= 0:
        return slots
    if len(slots) == n_moras:
        return slots

    if vowel_costs is None or cons_costs is None:
        if len(slots) > n_moras:
            return _merge_slots_to_count(slots, n_moras)
        return _expand_note_slots_for_moras(slots, n_moras)

    mora_ph = [_extract_mora_phonemes(m.romaji) for m in moras]

    if len(slots) > n_moras:
        # Track original note index for each slot to evaluate acoustic continuity
        slot_nidx = list(note_indices)
        while len(slots) > n_moras and len(slots) >= 2:
            best_i = 0
            best_score = 1e18
            for i in range(len(slots) - 1):
                s0, e0, m0 = slots[i]
                s1, e1, m1 = slots[i + 1]
                gap = max(0.0, s1 - e0)
                if gap > 1.2:
                    continue
                pitch_diff = abs(m1 - m0)
                comb_dur = e1 - s0
                # Acoustic similarity: if both notes have the same dominant vowel, merging them is much cleaner
                vc0 = vowel_costs[slot_nidx[i]]
                vc1 = vowel_costs[slot_nidx[i + 1]]
                dom0 = min(range(6), key=lambda v: vc0[v])
                dom1 = min(range(6), key=lambda v: vc1[v])
                ac_pen = 0.0 if dom0 == dom1 else 0.65
                sc = gap * 12.0 + pitch_diff * 0.45 + comb_dur * 0.8 + ac_pen
                if sc < best_score:
                    best_score = sc
                    best_i = i
            s0, e0, m0 = slots[best_i]
            s1, e1, m1 = slots[best_i + 1]
            dur0 = e0 - s0
            dur1 = e1 - s1
            keep_midi = m0 if dur0 >= dur1 else m1
            keep_nidx = slot_nidx[best_i] if dur0 >= dur1 else slot_nidx[best_i + 1]
            slots[best_i : best_i + 2] = [(s0, max(e0, e1), keep_midi)]
            slot_nidx[best_i : best_i + 2] = [keep_nidx]
        return slots

    # K < M: choose which note(s) to split by checking acoustic match of neighboring moras + duration
    slot_nidx = list(note_indices)
    while len(slots) < n_moras and slots:
        best_i = -1
        best_gain = -1e18
        cur_k = len(slots)
        for i in range(cur_k):
            s, e, midi = slots[i]
            dur = e - s
            if dur < 0.09:
                continue
            # Estimate which mora pair would land on this slot if split
            m_pos = min(n_moras - 2, max(0, int(round(i * (n_moras - 1) / max(1, cur_k - 1)))))
            _c0, v0 = mora_ph[m_pos]
            _c1, v1 = mora_ph[m_pos + 1]
            vc = vowel_costs[slot_nidx[i]]
            # Prefer splitting notes that are longer AND acoustically plausible for both moras
            ac_fit = -(vc[v0] + vc[v1]) * 0.25
            gain = dur * 2.5 + ac_fit
            if gain > best_gain:
                best_gain = gain
                best_i = i
        if best_i < 0:
            break
        s, e, midi = slots[best_i]
        mid = s + (e - s) * 0.5
        ni = slot_nidx[best_i]
        slots[best_i : best_i + 1] = [(s, mid, midi), (mid, e, midi)]
        slot_nidx[best_i : best_i + 1] = [ni, ni]
    return slots


def _recover_zero_coverage_island_spans(
    blocks: List[_LyricLineBlock],
    line_spans: List[Tuple[int, int]],
    raw_slots: List[Tuple[float, float, int]],
    gap_after: List[float],
    skip_cost_prefix: List[float],
    start_boundary_adj: List[float],
    end_boundary_adj: List[float],
    vowel_costs: Optional[List[Tuple[float, ...]]],
    cons_costs: Optional[List[dict[str, float]]],
    phrase_gap_sec: float = 0.85,
) -> None:
    """Localized onset-first DP recovery for major vocal islands with 0 MMS/CTC coverage.

    Only activates when BOTH:
      1. A major singing island (>=8 notes, >=5.0s, bounded by >2.2s gaps) has 0 confident
         MMS/LRC anchor coverage (or <25% active CTC vowel coverage), AND
      2. Overlapping or bordering lines suffer onset_ctc_dp_count_mismatch.

    Commits recovered monotonic spans only when total mora-count error strictly improves
    without increasing mismatch flags, leaving well-aligned tracks and un-lyriced solos untouched.
    """
    n_lines = len(blocks)
    n_notes = len(raw_slots)
    if n_lines == 0 or n_notes == 0 or len(line_spans) != n_lines:
        return

    def _is_mismatch(i: int) -> bool:
        s, e = line_spans[i]
        m = len(blocks[i].moras)
        return abs((e - s) - m) >= max(4, int(0.40 * m))

    # Build major vocal islands (same 2.2s gap definition as bleed-island detection)
    major_islands: List[Tuple[int, int]] = []
    cl_start = 0
    while cl_start < n_notes:
        cl_end = cl_start
        while cl_end + 1 < n_notes and gap_after[cl_end] <= 2.2:
            cl_end += 1
        isl_s, isl_e = cl_start, cl_end + 1
        isl_dur = raw_slots[isl_e - 1][1] - raw_slots[isl_s][0]
        if (isl_e - isl_s) >= 8 and isl_dur >= 5.0:
            major_islands.append((isl_s, isl_e))
        cl_start = isl_e

    if not major_islands:
        return

    has_ctc = vowel_costs is not None and cons_costs is not None
    INF = 1e18

    for isl_s, isl_e in major_islands:
        isl_start = raw_slots[isl_s][0]
        isl_end = raw_slots[isl_e - 1][1]

        has_anchor_cov = any(
            (b.lrc_start_sec is not None and (isl_start - 1.5) <= b.lrc_start_sec <= (isl_end + 1.5))
            or (
                b.mms_anchor_start is not None
                and b.mms_confidence >= 0.12
                and (isl_start - 1.5) <= b.mms_anchor_start <= (isl_end + 1.5)
            )
            for b in blocks
        )
        has_ctc_cov = True
        if has_ctc and vowel_costs is not None:
            active_ctc = sum(1 for j in range(isl_s, isl_e) if any(v != 0.0 for v in vowel_costs[j]))
            has_ctc_cov = (active_ctc / float(isl_e - isl_s)) >= 0.25

        if has_anchor_cov and has_ctc_cov:
            continue

        covered_in_isl = sum(max(0, min(e, isl_e) - max(s, isl_s)) for s, e in line_spans)
        ov = [i for i, (s, e) in enumerate(line_spans) if min(e, isl_e) > max(s, isl_s)]

        if ov:
            l_lo, l_hi = ov[0], ov[-1]
        else:
            split_l = next((i for i, (s, _e) in enumerate(line_spans) if s >= isl_e), n_lines)
            left_idx = (split_l - 1) if split_l > 0 else None
            right_idx = split_l if split_l < n_lines else None
            left_bad = (left_idx is not None) and (
                _is_mismatch(left_idx)
                or (blocks[left_idx].lrc_start_sec is None and blocks[left_idx].mms_confidence < 0.15)
            )
            right_bad = (right_idx is not None) and (
                _is_mismatch(right_idx)
                or (blocks[right_idx].lrc_start_sec is None and blocks[right_idx].mms_confidence < 0.15)
            )
            if left_bad and right_bad:
                l_lo, l_hi = left_idx, right_idx
            elif left_bad:
                l_lo = l_hi = left_idx
            elif right_bad:
                l_lo = l_hi = right_idx
            else:
                continue

        # Expand outward across contiguous mismatched / un-anchored lines (bounded at 8 lines per side)
        steps = 0
        while l_lo > 0 and steps < 8:
            prev_i = l_lo - 1
            if _is_mismatch(prev_i) or (blocks[prev_i].lrc_start_sec is None and blocks[prev_i].mms_confidence < 0.15):
                l_lo = prev_i
                steps += 1
            else:
                break
        steps = 0
        while (l_hi + 1) < n_lines and steps < 8:
            nxt_i = l_hi + 1
            if _is_mismatch(nxt_i) or (blocks[nxt_i].lrc_start_sec is None and blocks[nxt_i].mms_confidence < 0.15):
                l_hi = nxt_i
                steps += 1
            else:
                break

        old_flags = sum(1 for i in range(l_lo, l_hi + 1) if _is_mismatch(i))
        if old_flags == 0:
            continue

        left_bound = line_spans[l_lo - 1][1] if l_lo > 0 else 0
        right_bound = line_spans[l_hi + 1][0] if (l_hi + 1) < n_lines else n_notes
        n_lo = max(left_bound, min(line_spans[l_lo][0], isl_s))
        n_hi = min(right_bound, max(line_spans[l_hi][1], isl_e))

        sub_blocks = blocks[l_lo : l_hi + 1]
        sub_n_lines = len(sub_blocks)
        sub_n_notes = n_hi - n_lo
        if sub_n_notes < sub_n_lines:
            continue

        # Local monotonic onset-first DP (unrestricted search_win, non-tapered real-island skip)
        loc_layers: List[dict[int, Tuple[float, int, int]]] = []
        failed = False
        for li_sub, blk in enumerate(sub_blocks):
            m_cnt = len(blk.moras)
            min_k = max(1, int(m_cnt * 0.40))
            max_k = min(sub_n_notes, max(m_cnt + 6, int(m_cnt * 1.90) + 4))
            rem_lines = sub_n_lines - 1 - li_sub

            ac_probes: List[Tuple[int, float, int, str, int]] = []
            if has_ctc:
                mora_ph = [_extract_mora_phonemes(m.romaji) for m in blk.moras]
                used_m: set[int] = set()
                for off, w in ((0, 1.50), (1, 1.15), (2, 0.90)):
                    if off < m_cnt and off not in used_m:
                        c, v = mora_ph[off]
                        ac_probes.append((off, w, 0, c, v))
                        used_m.add(off)
                for off, w in ((0, 1.50), (1, 1.15), (2, 0.90)):
                    mi_end = m_cnt - 1 - off
                    if mi_end >= 0 and mi_end not in used_m:
                        c, v = mora_ph[mi_end]
                        ac_probes.append((off, w, 2, c, v))
                        used_m.add(mi_end)
                for frac in (0.38, 0.62):
                    mi_mid = int(round(frac * (m_cnt - 1)))
                    if 0 < mi_mid < m_cnt - 1 and mi_mid not in used_m:
                        c, v = mora_ph[mi_mid]
                        ac_probes.append((mi_mid, 0.85, 1, c, v))
                        used_m.add(mi_mid)

            if li_sub == 0:
                prev_ends = [n_lo]
                min_s = n_lo
            else:
                prev_layer = loc_layers[li_sub - 1]
                if not prev_layer:
                    failed = True
                    break
                prev_ends = sorted(prev_layer.keys())
                min_s = prev_ends[0]

            max_s = n_hi - 1 - rem_lines
            best_into_s: dict[int, Tuple[float, int]] = {}
            if li_sub == 0:
                for s in range(min_s, max_s + 1):
                    t_cost = (skip_cost_prefix[s] - skip_cost_prefix[n_lo]) + start_boundary_adj[s]
                    best_into_s[s] = (t_cost, n_lo)
            else:
                prev_layer = loc_layers[li_sub - 1]
                for s in range(min_s, max_s + 1):
                    best_c = INF
                    best_pe = -1
                    s_adj = start_boundary_adj[s]
                    for pe in prev_ends:
                        if pe > s:
                            break
                        tot = prev_layer[pe][0] + (skip_cost_prefix[s] - skip_cost_prefix[pe]) + s_adj
                        if tot < best_c:
                            best_c = tot
                            best_pe = pe
                    if best_pe >= 0:
                        best_into_s[s] = (best_c, best_pe)

            if not best_into_s:
                failed = True
                break

            cur_layer: dict[int, Tuple[float, int, int]] = {}
            denom_m = float(max(1, m_cnt - 1))
            lrc_t = blk.lrc_start_sec

            for s, (in_cost, best_pe) in best_into_s.items():
                a_cost = 0.0
                if lrc_t is not None:
                    diff = abs(raw_slots[s][0] - lrc_t)
                    huber = diff if diff <= 4.0 else (4.0 + (diff - 4.0) * 0.25)
                    a_cost = huber * 0.35

                max_e = min(n_hi - rem_lines, s + max_k)
                min_e = min(max_e, s + min_k)
                running_max_gap = 0.0
                for idx_g in range(s, min_e - 1):
                    if gap_after[idx_g] > running_max_gap:
                        running_max_gap = gap_after[idx_g]

                for e in range(min_e, max_e + 1):
                    if e - 2 >= s and (e - 2) >= (min_e - 1):
                        if gap_after[e - 2] > running_max_gap:
                            running_max_gap = gap_after[e - 2]

                    k = e - s
                    count_cost = abs(k - m_cnt) * 1.25
                    if k < m_cnt * 0.55:
                        count_cost += (m_cnt * 0.55 - k) * 1.4
                    elif k > m_cnt * 1.25:
                        count_cost += (k - m_cnt * 1.25) * 1.65

                    gap_pen = (running_max_gap - phrase_gap_sec) * 14.0 if running_max_gap > phrase_gap_sec else 0.0
                    end_adj = end_boundary_adj[e]

                    ac_cost = 0.0
                    if has_ctc and ac_probes and vowel_costs is not None and cons_costs is not None:
                        km1 = k - 1
                        for param, w, mode, lead_c, v_idx in ac_probes:
                            if mode == 0:
                                ni = s + param if param <= km1 else (e - 1)
                            elif mode == 2:
                                ni = (e - 1 - param) if param <= km1 else s
                            else:
                                ni = s + int(round((param / denom_m) * km1))
                            c_pen = cons_costs[ni].get(lead_c, 0.0) if lead_c else 0.0
                            ac_cost += w * (vowel_costs[ni][v_idx] + c_pen)

                    total_cost = in_cost + a_cost + count_cost + gap_pen + end_adj + ac_cost
                    prev_best = cur_layer.get(e)
                    if prev_best is None or total_cost < prev_best[0]:
                        cur_layer[e] = (total_cost, s, best_pe)

            if len(cur_layer) > 120:
                cur_layer = dict(sorted(cur_layer.items(), key=lambda kv: kv[1][0])[:120])
            loc_layers.append(cur_layer)

        if failed or not loc_layers or not loc_layers[-1]:
            continue

        best_e = min(
            loc_layers[-1].items(),
            key=lambda kv: kv[1][0] + (skip_cost_prefix[n_hi] - skip_cost_prefix[kv[0]]),
        )[0]
        new_spans: List[Tuple[int, int]] = [(0, 0)] * sub_n_lines
        cur_e = best_e
        for li_sub in range(sub_n_lines - 1, -1, -1):
            _c, s_i, pe_i = loc_layers[li_sub][cur_e]
            new_spans[li_sub] = (s_i, cur_e)
            cur_e = pe_i

        old_err = sum(
            abs((line_spans[i][1] - line_spans[i][0]) - len(blocks[i].moras))
            for i in range(l_lo, l_hi + 1)
        )
        new_err = sum(
            abs((e - s) - len(sub_blocks[k].moras))
            for k, (s, e) in enumerate(new_spans)
        )
        new_flags = sum(
            1
            for k, (s, e) in enumerate(new_spans)
            if abs((e - s) - len(sub_blocks[k].moras)) >= max(4, int(0.40 * len(sub_blocks[k].moras)))
        )
        new_covered_in_isl = sum(max(0, min(e, isl_e) - max(s, isl_s)) for s, e in new_spans)

        if (
            new_err < old_err
            and new_flags <= old_flags
            and (covered_in_isl > 0 or new_covered_in_isl > 0 or new_err <= old_err * 0.70)
        ):
            line_spans[l_lo : l_hi + 1] = new_spans
            print(
                f"[Stage 3-JA] Zero-coverage island recovery ({isl_start:.1f}s-{isl_end:.1f}s, "
                f"{isl_e - isl_s} notes): lines {l_lo}-{l_hi} mismatch {old_err} -> {new_err} "
                f"(flags {old_flags} -> {new_flags})."
            )


def build_japanese_notes_onset_first(
    word_mora_groups: List[List[JapaneseMora]],
    aligned_mms_words: list,
    raw_notes: list,
    time_axis,
    aligned_note_cls,
    phrase_gap_sec: float = 0.85,
    ctc_emissions: Optional[dict] = None,
) -> Tuple[list, list]:
    """CTC Emission-Guided Note-Onset-First Monotonic DP Aligner for Japanese vocals.

    Architecture (P0 / alpha36 - Option B):
    1. Promotes game_large raw_notes to the primary musical clock (preserving 100% exact
       note onsets and MIDI pitches even at 12+ moras/sec UTAU speeds).
    2. Extracts per-note relative CTC vowel & consonant onset profiles directly from the
       raw frame-level MMS_FA log-probability matrix (never using collapsed MMS_FA
       word timestamps as a clock).
    3. Scores every candidate (lyric_line -> game_large note slice) acoustically at its
       start, interior, and end moras, eliminating count-matching "note theft" across
       line and chorus boundaries.
    4. Per-note bleed-island classification: only isolated <=4-note vocal-bleed islands
       bounded by >2.2s silence get cheap skips (0.35); skipping real singing phrases
       incurs full penalty (2.8).
    5. Inside each acoustically locked line, runs acoustic split/merge so 100% of moras
       are mapped with zero drops.
    """
    if not word_mora_groups or not raw_notes:
        return [], []

    # Step 1: Build clean, chronologically sorted game_large note skeleton
    raw_slots: List[Tuple[float, float, int]] = []
    for rn in sorted(raw_notes, key=lambda n: float(getattr(n, "start_sec", 0.0))):
        st = float(getattr(rn, "start_sec", 0.0))
        en = float(getattr(rn, "end_sec", st + 0.1))
        if (en - st) < 0.02:
            continue
        if (en - st) > 2.8:
            en = st + 2.8
        midi_val = int(getattr(rn, "midi_note", 60))
        raw_slots.append((st, en, midi_val))

    if not raw_slots:
        return [], []

    blocks = _build_lyric_line_blocks(word_mora_groups, aligned_mms_words)
    if not blocks:
        return [], []
    _calibrate_and_validate_lrc_blocks(blocks, raw_slots)

    n_lines = len(blocks)
    n_notes = len(raw_slots)

    # Precompute CTC acoustic profiles per game_large note
    vowel_costs, cons_costs = _build_note_acoustic_profiles(raw_slots, ctc_emissions)
    has_ctc = vowel_costs is not None and cons_costs is not None

    # Precompute gaps between consecutive game_large notes: gap_after[i] = start[i+1] - end[i]
    gap_after = [0.0] * n_notes
    for i in range(n_notes - 1):
        gap_after[i] = max(0.0, raw_slots[i + 1][0] - raw_slots[i][1])

    # Classify isolated vocal-bleed islands (<=4 notes bounded by >2.2s silence) vs real singing phrases (>=5 notes)
    is_bleed_island = [False] * n_notes
    cl_start = 0
    while cl_start < n_notes:
        cl_end = cl_start
        while cl_end + 1 < n_notes and gap_after[cl_end] <= 2.2:
            cl_end += 1
        cl_len = cl_end - cl_start + 1
        has_left_break = (cl_start == 0) or (gap_after[cl_start - 1] > 2.2)
        has_right_break = (cl_end == n_notes - 1) or (gap_after[cl_end] > 2.2)
        if cl_len <= 4 and has_left_break and has_right_break:
            for k_i in range(cl_start, cl_end + 1):
                is_bleed_island[k_i] = True
        cl_start = cl_end + 1

    # Prefix sums for O(1) skip cost & real-note skip count over any slice [a, b)
    skip_cost_prefix = [0.0] * (n_notes + 1)
    real_skip_prefix = [0] * (n_notes + 1)
    for i in range(n_notes):
        skip_cost_prefix[i + 1] = skip_cost_prefix[i] + (0.35 if is_bleed_island[i] else 2.8)
        real_skip_prefix[i + 1] = real_skip_prefix[i] + (0 if is_bleed_island[i] else 1)

    # Precompute phrase-start and phrase-end boundary cues
    start_boundary_adj = [0.0] * n_notes
    end_boundary_adj = [0.0] * (n_notes + 1)
    for s in range(1, n_notes):
        prev_gap = gap_after[s - 1]
        prev_dur = raw_slots[s - 1][1] - raw_slots[s - 1][0]
        pitch_jump = abs(raw_slots[s][2] - raw_slots[s - 1][2])
        if prev_gap > 1.5:
            start_boundary_adj[s] = -1.45
            end_boundary_adj[s] = -1.05
        elif prev_gap > 0.32:
            start_boundary_adj[s] = -1.05
            end_boundary_adj[s] = -0.75
        elif prev_dur >= 0.38 and pitch_jump >= 5:
            start_boundary_adj[s] = -0.80
            end_boundary_adj[s] = -0.50
        elif prev_gap < 0.05 and prev_dur < 0.22 and pitch_jump <= 2:
            start_boundary_adj[s] = 0.40
            end_boundary_adj[s] = 0.20

    # If fewer raw notes than lyric lines, fall back to proportional global mapping
    if n_notes < n_lines:
        all_moras = [m for b in blocks for m in b.moras]
        expanded = _expand_note_slots_for_moras(raw_slots, len(all_moras))
        merged = _merge_slots_to_count(expanded, len(all_moras))
        aligned_notes = []
        for idx_out, ((st, en, midi), m) in enumerate(zip(merged, all_moras)):
            adj_en = max(st + 0.06, en - 0.045) if (m.followed_by_sokuon and (en - st) > 0.12) else en
            pos_tick = time_axis.sec_to_tick(st)
            end_tick = time_axis.sec_to_tick(adj_en)
            aligned_notes.append(
                aligned_note_cls(
                    position_tick=pos_tick,
                    duration_tick=max(30, end_tick - pos_tick),
                    tone=int(midi),
                    lyric=m.romaji,
                    start_sec=st,
                    end_sec=adj_en,
                    word_index=idx_out,
                    confidence=1.0,
                )
            )
        return aligned_notes, []

    # Step 2: Acoustic Monotonic DP mapping each lyric line l -> contiguous game_large slice [s, e)
    INF = 1e18
    dp_layers: List[dict[int, Tuple[float, int, int]]] = []

    total_moras_all = sum(len(b.moras) for b in blocks)
    cum_moras = 0
    # When CTC emissions are active, relax raw note-count weight so acoustic formants win over count-matching theft
    count_w = 0.60 if has_ctc else 1.25

    for l_idx, blk in enumerate(blocks):
        m_cnt = len(blk.moras)
        min_k = max(1, int(m_cnt * 0.40))
        max_k = min(n_notes, max(m_cnt + 6, int(m_cnt * 1.90) + 4))
        rem_lines = n_lines - 1 - l_idx

        # Pre-extract anchor moras for fast O(1) acoustic slice scoring (start, interior, end)
        mora_ph = [_extract_mora_phonemes(m.romaji) for m in blk.moras]
        # Build (mora_idx, weight, mode) tuples: mode 0 = from start, mode 1 = proportional, mode 2 = from end
        ac_probes: List[Tuple[int, float, int, str, int]] = []
        if has_ctc:
            used_m: set[int] = set()
            # First 3 moras locked to slice start (prevents stealing tail of previous line or starting late)
            for off, w in ((0, 1.50), (1, 1.15), (2, 0.90)):
                if off < m_cnt and off not in used_m:
                    c, v = mora_ph[off]
                    ac_probes.append((off, w, 0, c, v))
                    used_m.add(off)
            # Last 3 moras locked to slice end (prevents stealing start of next line)
            for off, w in ((0, 1.50), (1, 1.15), (2, 0.90)):
                mi_end = m_cnt - 1 - off
                if mi_end >= 0 and mi_end not in used_m:
                    c, v = mora_ph[mi_end]
                    ac_probes.append((off, w, 2, c, v))
                    used_m.add(mi_end)
            # Up to 2 interior moras sampled proportionally
            for frac in (0.38, 0.62):
                mi_mid = int(round(frac * (m_cnt - 1)))
                if 0 < mi_mid < m_cnt - 1 and mi_mid not in used_m:
                    c, v = mora_ph[mi_mid]
                    ac_probes.append((mi_mid, 0.85, 1, c, v))
                    used_m.add(mi_mid)

        # Sparse anchor time & weight (LRC or high-confidence MMS_FA line hint only)
        if blk.lrc_start_sec is not None:
            anchor_t = blk.lrc_start_sec
            anchor_w = 0.85
            search_win = 10.0
        elif blk.mms_anchor_start is not None:
            anchor_t = blk.mms_anchor_start
            if blk.mms_confidence >= 0.15:
                anchor_w = (0.45 if has_ctc else 0.65) * min(1.0, blk.mms_confidence / 0.35)
                search_win = 10.0
            else:
                anchor_w = 0.04
                search_win = 18.0
        else:
            anchor_t = None
            anchor_w = 0.0
            search_win = 1e9

        if l_idx == 0:
            prev_ends = [0]
            min_s = 0
        else:
            prev_layer = dp_layers[l_idx - 1]
            if not prev_layer:
                return build_japanese_notes_from_mms_words(
                    word_mora_groups, aligned_mms_words, raw_notes, time_axis, aligned_note_cls
                )
            prev_ends = sorted(prev_layer.keys())
            min_s = prev_ends[0]

        max_s = n_notes - 1 - rem_lines
        cand_s: List[int] = []
        for s in range(min_s, max_s + 1):
            if anchor_t is not None and abs(raw_slots[s][0] - anchor_t) > search_win:
                continue
            cand_s.append(s)

        if not cand_s and blk.lrc_start_sec is not None and blk.mms_anchor_start is not None:
            # Soft fallback when an LRC timestamp has no vocal notes inside search_win
            anchor_t = blk.mms_anchor_start
            anchor_w = 0.0
            for s in range(min_s, max_s + 1):
                if abs(raw_slots[s][0] - anchor_t) <= 15.0:
                    cand_s.append(s)

        if not cand_s:
            if blk.lrc_start_sec is not None:
                anchor_w = 0.0
            exp_s = int((cum_moras / max(1, total_moras_all)) * n_notes)
            lo_s = max(min_s, exp_s - 45)
            hi_s = min(max_s, exp_s + 45)
            cand_s = list(range(lo_s, hi_s + 1))

        best_into_s: dict[int, Tuple[float, int]] = {}
        if l_idx == 0:
            has_conf_anchor = (
                anchor_t is not None
                and anchor_w > 0.0
                and (blk.lrc_start_sec is not None or blk.mms_confidence >= 0.25)
            )
            anchor_floor_cost = 0.0
            if has_conf_anchor:
                s_floor = next(
                    (i for i in range(n_notes) if raw_slots[i][0] >= (anchor_t - 0.5)),
                    0,
                )
                anchor_floor_cost = skip_cost_prefix[s_floor]
            for s in cand_s:
                if has_conf_anchor:
                    intro_skip = max(0.0, skip_cost_prefix[s] - anchor_floor_cost)
                else:
                    intro_skip = skip_cost_prefix[s]
                    if intro_skip > 14.0:
                        intro_skip = 14.0 + (intro_skip - 14.0) * 0.10
                t_cost = intro_skip + start_boundary_adj[s]
                best_into_s[s] = (t_cost, 0)
        else:
            prev_layer = dp_layers[l_idx - 1]
            def _populate_transitions(s_list, max_real_skip):
                out_map = {}
                for s in s_list:
                    best_c = INF
                    best_pe = -1
                    s_adj = start_boundary_adj[s]
                    for pe in prev_ends:
                        if pe > s:
                            break
                        r_skip = real_skip_prefix[s] - real_skip_prefix[pe]
                        if r_skip > max_real_skip:
                            continue
                        prev_cost = prev_layer[pe][0]
                        raw_skip_c = skip_cost_prefix[s] - skip_cost_prefix[pe]
                        # Cap/taper skip penalty across genuine multi-bar instrumental/ad-lib breaks (>10 notes)
                        if raw_skip_c > 28.0:
                            raw_skip_c = 28.0 + (raw_skip_c - 28.0) * 0.18
                        trans = raw_skip_c + s_adj
                        tot = prev_cost + trans
                        if tot < best_c:
                            best_c = tot
                            best_pe = pe
                    if best_pe >= 0:
                        out_map[s] = (best_c, best_pe)
                return out_map

            best_into_s = _populate_transitions(cand_s, 48)
            if not best_into_s:
                # Bridge/solo exceeded search_win or 48 ad-lib notes: widen to all valid monotonic starts
                all_valid_s = list(range(min_s, max_s + 1))
                best_into_s = _populate_transitions(all_valid_s, n_notes)

        cur_layer: dict[int, Tuple[float, int, int]] = {}
        denom_m = float(max(1, m_cnt - 1))

        for s, (in_cost, best_pe) in best_into_s.items():
            a_cost = 0.0
            if anchor_t is not None and anchor_w > 0.0:
                diff = abs(raw_slots[s][0] - anchor_t)
                huber = diff if diff <= 4.0 else (4.0 + (diff - 4.0) * 0.25)
                a_cost = huber * anchor_w

            max_e = min(n_notes - rem_lines, s + max_k)
            min_e = min(max_e, s + min_k)
            running_max_gap = 0.0
            for idx_g in range(s, min_e - 1):
                if gap_after[idx_g] > running_max_gap:
                    running_max_gap = gap_after[idx_g]

            for e in range(min_e, max_e + 1):
                if e - 2 >= s and (e - 2) >= (min_e - 1):
                    if gap_after[e - 2] > running_max_gap:
                        running_max_gap = gap_after[e - 2]

                k = e - s
                count_cost = abs(k - m_cnt) * count_w
                if k < m_cnt * 0.55:
                    count_cost += (m_cnt * 0.55 - k) * 1.4
                elif k > m_cnt * 1.25:
                    count_cost += (k - m_cnt * 1.25) * 1.65

                gap_pen = (running_max_gap - phrase_gap_sec) * 14.0 if running_max_gap > phrase_gap_sec else 0.0
                end_adj = end_boundary_adj[e]

                # CTC acoustic formant match across start, middle, and end of candidate slice [s, e)
                ac_cost = 0.0
                if has_ctc and ac_probes:
                    km1 = k - 1
                    for param, w, mode, lead_c, v_idx in ac_probes:
                        if mode == 0:
                            ni = s + param if param <= km1 else (e - 1)
                        elif mode == 2:
                            ni = (e - 1 - param) if param <= km1 else s
                        else:
                            ni = s + int(round((param / denom_m) * km1))
                        c_pen = cons_costs[ni].get(lead_c, 0.0) if lead_c else 0.0
                        ac_cost += w * (vowel_costs[ni][v_idx] + c_pen)

                total_cost = in_cost + a_cost + count_cost + gap_pen + end_adj + ac_cost
                prev_best = cur_layer.get(e)
                if prev_best is None or total_cost < prev_best[0]:
                    cur_layer[e] = (total_cost, s, best_pe)

        if len(cur_layer) > 90:
            top_items = sorted(cur_layer.items(), key=lambda kv: kv[1][0])[:90]
            cur_layer = dict(top_items)

        dp_layers.append(cur_layer)
        cum_moras += m_cnt

    # Step 3: Backtrack optimal line -> [s, e) assignment
    last_layer = dp_layers[-1]
    if not last_layer:
        return build_japanese_notes_from_mms_words(
            word_mora_groups, aligned_mms_words, raw_notes, time_axis, aligned_note_cls
        )

    def _final_score(kv):
        e_end, (cost, _s, _pe) = kv
        rem_skip = skip_cost_prefix[n_notes] - skip_cost_prefix[e_end]
        if e_end < n_notes and e_end > 0:
            end_gap = gap_after[e_end - 1]
            end_dur = raw_slots[e_end - 1][1] - raw_slots[e_end - 1][0]
            # If the last lyric line finishes on a real breath/rest (>=0.65s) or a long held final note (>=1.2s),
            # trailing notes are likely an un-lyriced vocal outro/ad-lib tag — cap skip cost so we don't stretch lines.
            if end_gap >= 0.65 or end_dur >= 1.2:
                rem_skip = min(rem_skip, 7.5)
        return cost + rem_skip

    best_e = min(last_layer.items(), key=_final_score)[0]
    line_spans: List[Tuple[int, int]] = [(0, 0)] * n_lines
    cur_e = best_e
    for l_idx in range(n_lines - 1, -1, -1):
        _cost, s_idx, prev_e = dp_layers[l_idx][cur_e]
        line_spans[l_idx] = (s_idx, cur_e)
        cur_e = prev_e

    _recover_zero_coverage_island_spans(
        blocks=blocks,
        line_spans=line_spans,
        raw_slots=raw_slots,
        gap_after=gap_after,
        skip_cost_prefix=skip_cost_prefix,
        start_boundary_adj=start_boundary_adj,
        end_boundary_adj=end_boundary_adj,
        vowel_costs=vowel_costs,
        cons_costs=cons_costs,
        phrase_gap_sec=phrase_gap_sec,
    )

    # Step 4: Intra-line acoustic mora-to-note mapping (preserving exact pitches & onsets)
    mapped_slots: List[Tuple[float, float, int, str, bool]] = []
    flags: list = []

    for l_idx, (blk, (s_idx, e_idx)) in enumerate(zip(blocks, line_spans)):
        line_notes = list(raw_slots[s_idx:e_idx])
        line_nidx = list(range(s_idx, e_idx))
        n_moras = len(blk.moras)
        n_assigned = len(line_notes)

        line_notes = _align_line_moras_acoustically(
            blk.moras, line_notes, line_nidx, vowel_costs, cons_costs
        )

        for (st, en, midi), m in zip(line_notes, blk.moras):
            mapped_slots.append((st, en, midi, m.romaji, m.followed_by_sokuon))

        mismatch = abs(n_assigned - n_moras)
        if mismatch >= max(4, int(0.40 * n_moras)):
            flags.append(
                {
                    "time_sec": round(line_notes[0][0], 3) if line_notes else 0.0,
                    "word": "".join(m.romaji for m in blk.moras[:6]),
                    "confidence": round(blk.mms_confidence, 3),
                    "reason": f"onset_ctc_dp_count_mismatch_{n_assigned}_vs_{n_moras}",
                }
            )
        elif (not has_ctc) and blk.lrc_start_sec is None and blk.mms_confidence < 0.10:
            flags.append(
                {
                    "time_sec": round(line_notes[0][0], 3) if line_notes else 0.0,
                    "word": "".join(m.romaji for m in blk.moras[:6]),
                    "confidence": round(blk.mms_confidence, 3),
                    "reason": "onset_dp_low_mms_anchor",
                }
            )

    mapped_slots.sort(key=lambda x: x[0])
    aligned_notes = []
    for idx_out, (st, en, midi, lyric_tok, has_sokuon) in enumerate(mapped_slots):
        adj_en = max(st + 0.06, en - 0.045) if (has_sokuon and (en - st) > 0.12) else en
        pos_tick = time_axis.sec_to_tick(st)
        end_tick = time_axis.sec_to_tick(adj_en)
        dur_tick = max(30, end_tick - pos_tick)
        aligned_notes.append(
            aligned_note_cls(
                position_tick=pos_tick,
                duration_tick=dur_tick,
                tone=int(midi),
                lyric=lyric_tok,
                start_sec=st,
                end_sec=adj_en,
                word_index=idx_out,
                confidence=1.0,
            )
        )
    return aligned_notes, flags
