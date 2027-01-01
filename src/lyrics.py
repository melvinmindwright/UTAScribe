"""English lyric normalization and phonetic syllable estimation for OpenUTAU EN to JA."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import re
import unicodedata
from typing import List, Optional

try:
    import pyphen  # type: ignore

    _HYPHENATOR = pyphen.Pyphen(lang="en_US")
except Exception:
    _HYPHENATOR = None

_G2P_INSTANCE = None
_G2P_CHECKED = False


def _get_g2p():
    """Lazy-load g2p_en if installed so phonetic syllable counting works automatically."""
    global _G2P_INSTANCE, _G2P_CHECKED
    if not _G2P_CHECKED:
        _G2P_CHECKED = True
        try:
            from g2p_en import G2p  # type: ignore

            _G2P_INSTANCE = G2p()
        except Exception:
            _G2P_INSTANCE = None
    return _G2P_INSTANCE


_LRC_TIME_RE = re.compile(r"^\s*\[(\d{1,3}):(\d{2}(?:\.\d{1,3})?)\]")
_LRC_ANY_TIME_RE = re.compile(r"\[(\d{1,3}):(\d{2}(?:\.\d{1,3})?)\]")
_LRC_META_LINE_RE = re.compile(
    r"^\s*\[(?:ti|ar|al|au|by|offset|re|ve|length|tool|id):[^\]]*\]\s*$",
    re.IGNORECASE,
)
_CREDIT_LINE_RE = re.compile(
    r"^(?:"
    r"(?:lyrics|synced|sync|lrc|timed|composed|written|produced|arranged|mixed|mastered|"
    r"translated|translation|transcribed|subtitles?|captions?|words\s*(?:&|and)\s*music)\s*(?:by\b|[:：])"
    r"|shared\s+via\b.+\bby\b"
    r"|(?:source|uploader|uploaded\s+by|copyright|©)\s*[:：]"
    r"|(?:作詞|作曲|編曲|歌唱?|翻訳|訳詞|制作|提供)\s*[:：／/]"
    r")",
    re.IGNORECASE,
)
_STANDALONE_CUE_RE = re.compile(
    r"^(?:instrumental|music|intro|outro|interlude|(?:guitar|piano|synth|drum|bass)?\s*solo|"
    r"musical\s+break|instrumental\s+break|間奏|前奏|後奏|イントロ|アウトロ)$",
    re.IGNORECASE,
)
_RIP_HEADER_LINE_RE = re.compile(
    r"(?:"
    r"(?<![A-Za-z0-9])(?:ytsave\.to|y2mate\.com|yt5s\.com|savefrom\.net|youtube[_\s-]*media)(?![A-Za-z0-9])"
    r"|\bofficial[\s_-]+(?:music[\s_-]+|lyric(?:s)?[\s_-]+|hd[\s_-]+|4k[\s_-]+|hq[\s_-]+)?(?:video|audio|visualizer|visualiser|mv|pv)\b"
    r"|\blyric(?:s)?[\s_-]+video\b"
    r"|\b(?:2160|1440|1080|720|480)p(?:60|30)?\b"
    r"|\b\d{2,3}\s*kbps\b"
    r"|\b(?:flac|mp3|webrip|web-dl)\b"
    r")",
    re.IGNORECASE,
)
_SECTION_TAG_RE = re.compile(r"\[[^\]]*\]|\([^)]*\)")
_REPEAT_RE = re.compile(r"\b[xX]\d+\b")
_NON_ALPHA_KEEP_APOSTROPHE_RE = re.compile(r"[^a-zA-Z'\-\s]")
_VOWEL_CLUSTER_RE = re.compile(r"[aeiouy]+", re.IGNORECASE)


def is_non_sung_metadata_line(
    raw_line: str,
    line_ts: Optional[float] = None,
    sung_lines_so_far: int = 0,
) -> bool:
    """Return True for LRC metadata tags, credit/footer lines, standalone cues, or upload/rip headers.

    Inspected BEFORE bracket stripping (removing only leading [mm:ss.xx] timestamps) so
    compound headers like `[00:00.00] Artist - Title (Official Music Video)` are caught
    without affecting sung sentences containing bare words like "official", "audio", or "video".
    """
    if not raw_line:
        return True
    s = raw_line.strip()
    if not s:
        return True
    if _LRC_META_LINE_RE.match(s):
        return True

    no_ts = _LRC_ANY_TIME_RE.sub("", s).strip()
    if not no_ts:
        return True

    # Check compound YouTube/rip headers BEFORE stripping (...) / [...]
    if _RIP_HEADER_LINE_RE.search(no_ts):
        return True

    # Check credit/attribution lines (with or without outer brackets)
    no_outer = no_ts.strip("[]()【】<>").strip()
    if _CREDIT_LINE_RE.match(no_ts) or _CREDIT_LINE_RE.match(no_outer):
        return True

    # Standalone instrumental / section cue line (e.g. [Instrumental], [01:45.00] Instrumental, 間奏)
    cue_candidate = re.sub(r"[\[\]()（）【】〈〉《》♪♫★☆~〜•·\-–—_.!?]+", " ", no_ts)
    cue_candidate = re.sub(r"\s+", " ", cue_candidate).strip()
    if cue_candidate and _STANDALONE_CUE_RE.fullmatch(cue_candidate):
        return True

    return False

# Common English words whose sung syllable count is often mis-estimated by simple rules.
_SYLLABLE_OVERRIDES: dict[str, int] = {
    "fire": 2,
    "hour": 2,
    "our": 1,
    "flower": 2,
    "power": 2,
    "forever": 3,
    "every": 2,
    "everything": 3,
    "different": 2,
    "beautiful": 3,
    "quiet": 2,
    "real": 1,
    "world": 1,
    "through": 1,
    "you're": 1,
    "i'm": 1,
    "we're": 1,
    "they're": 1,
    "don't": 1,
    "won't": 1,
    "can't": 1,
    "didn't": 2,
    "couldn't": 2,
    "wouldn't": 2,
    "shouldn't": 2,
    "isn't": 2,
    "wasn't": 2,
    "haven't": 2,
    "gonna": 2,
    "wanna": 2,
    "gotta": 2,
    "kinda": 2,
    "outta": 2,
    "tryna": 2,
    "baby": 2,
    "maybe": 2,
    "tonight": 2,
    "away": 2,
    "again": 2,
    "heaven": 2,
    "broken": 2,
    "falling": 2,
    "calling": 2,
    "running": 2,
    "nothing": 2,
    "something": 2,
    "someone": 2,
}


@dataclass(frozen=True)
class LyricWord:
    """Normalized word ready for both MMS_FA alignment and OpenUTAU EN to JA."""

    index: int
    display: str      # Plain English written into OpenUTAU note lyric
    align_token: str  # Lowercase a-z + ' token passed to torchaudio MMS_FA
    syllables: int    # Estimated syllable count (used to decide '+' vs '+~')
    line_index: int = 0    # v3.8.2: 0-based sung lyric line index
    stanza_index: int = 0  # v3.8.2: 0-based stanza/section index (split on blank lines or [Section] tags)
    line_start_sec: Optional[float] = None  # v3.8.9l: Optional synced LRC line start timestamp (seconds)


def count_arpabet_syllables(phonemes: List[str]) -> int:
    """Count phonetic syllables from an ARPAbet phoneme list (vowel nuclei end in 0/1/2)."""
    count = sum(1 for ph in phonemes if ph and ph[-1] in ("0", "1", "2"))
    return max(1, count) if phonemes else 0


@lru_cache(maxsize=4096)
def _phonetic_syllable_count(word: str) -> Optional[int]:
    """Return phonetic vowel-nucleus count via g2p_en if available, else None."""
    g2p = _get_g2p()
    if g2p is None:
        return None
    try:
        phones = [p for p in g2p(word) if p.strip()]
        cnt = count_arpabet_syllables(phones)
        return cnt if cnt > 0 else None
    except Exception:
        return None


def estimate_english_syllables(word: str) -> int:
    """Estimate English syllable count: overrides -> phonetic g2p_en -> pyphen -> vowel heuristic."""
    cleaned = word.strip().lower().strip("'")
    if not cleaned:
        return 1
    if cleaned in _SYLLABLE_OVERRIDES:
        return _SYLLABLE_OVERRIDES[cleaned]

    phonetic_cnt = _phonetic_syllable_count(cleaned)
    if phonetic_cnt is not None:
        return phonetic_cnt

    if _HYPHENATOR is not None:
        parts = [p for p in _HYPHENATOR.inserted(cleaned).split("-") if p]
        if parts:
            return max(1, len(parts))

    # Fallback vowel-cluster heuristic
    alpha_only = re.sub(r"[^a-z]", "", cleaned)
    if not alpha_only:
        return 1
    clusters = _VOWEL_CLUSTER_RE.findall(alpha_only)
    count = len(clusters)
    if alpha_only.endswith("e") and not alpha_only.endswith("le") and count > 1:
        count -= 1
    return max(1, count)


def parse_english_lyrics(raw_text: str) -> List[LyricWord]:
    """Strip non-sung markers and return normalized LyricWord list with line & stanza indices."""
    words: List[LyricWord] = []
    line_idx = 0
    stanza_idx = 0
    stanza_has_words = False

    for raw_line in raw_text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            if stanza_has_words:
                stanza_idx += 1
                stanza_has_words = False
            continue

        # Extract optional leading synced LRC timestamp (e.g. [01:33.50]) before stripping brackets
        line_ts: Optional[float] = None
        m_lrc = _LRC_TIME_RE.match(stripped)
        if m_lrc:
            try:
                line_ts = int(m_lrc.group(1)) * 60.0 + float(m_lrc.group(2))
            except Exception:
                line_ts = None

        # Skip LRC meta tags, credit/footer lines, standalone instrumental cues, and upload/rip headers
        if is_non_sung_metadata_line(stripped, line_ts=line_ts, sung_lines_so_far=line_idx):
            if stanza_has_words:
                stanza_idx += 1
                stanza_has_words = False
            continue

        # Remove bracketed/parenthetical tags like [Chorus], [Verse 1], [01:33.50], (x2)
        text = _SECTION_TAG_RE.sub(" ", stripped)
        text = _REPEAT_RE.sub(" ", text)
        # Normalize curly apostrophes and dashes
        text = text.replace("\u2019", "'").replace("\u2018", "'").replace("\u2014", " ").replace("\u2013", " ")
        # v3.3.0: Fold Latin diacritics (e.g., "façade" -> "facade", "café" -> "cafe", "naïve" -> "naive")
        # so accented characters are never stripped into mid-word whitespace splits.
        text = "".join(ch for ch in unicodedata.normalize("NFKD", text) if unicodedata.category(ch) != "Mn")
        text = _NON_ALPHA_KEEP_APOSTROPHE_RE.sub(" ", text)

        # Split hyphenated compounds into separate singable words (e.g., "well-known" -> "well", "known")
        line_words: List[LyricWord] = []
        for chunk in text.split():
            for sub in chunk.split("-"):
                sub = sub.strip("'")
                if not sub:
                    continue
                align_tok = re.sub(r"[^a-z']", "", sub.lower())
                if not align_tok or not any(ch.isalpha() for ch in align_tok):
                    continue
                display = sub.lower()
                line_words.append(
                    LyricWord(
                        index=len(words) + len(line_words),
                        display=display,
                        align_token=align_tok,
                        syllables=estimate_english_syllables(display),
                        line_index=line_idx,
                        stanza_index=stanza_idx,
                        line_start_sec=line_ts,
                    )
                )

        if line_words:
            words.extend(line_words)
            line_idx += 1
            stanza_has_words = True
        else:
            # Tag-only line like "[Chorus]" also marks a stanza boundary
            if stanza_has_words:
                stanza_idx += 1
                stanza_has_words = False

    return words
