"""Zero-key LRCLIB lyrics fetcher with smart filename/track-number sanitization and fallbacks."""
from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from typing import Dict, List, Optional, Tuple

_DOWNLOADER_PREFIX_RE = re.compile(
    r"^(?:ytsave\.to[_\s-]*youtube[_\s-]*media|y2mate\.com|yt5s\.com|yt1s\.com|"
    r"savefrom\.net|loader\.to|snapinsta|cobalt\.tools|ssyoutube\.com)[_\s-]*"
    r"(?:[A-Za-z0-9_-]{11}[_\s-]+)?",
    re.IGNORECASE,
)

# Standalone 11-char YouTube ID prefix/suffix token when surrounded by underscores or spaces (e.g. _Kqk2nHsdDdo_)
_YT_ID_TOKEN_RE = re.compile(r"(?:^|[_\s])([A-Za-z0-9_-]{11})(?=[_\s])")

# Trailing 8-hex hash appended by safe_project_slug (underscore-prefixed, or space/hyphen-separated mixed hex+digit)
_TRAILING_HASH_RE = re.compile(
    r"(?:_[0-9a-f]{8}|(?<=[\s_-])(?=[0-9a-f]*[a-f])(?=[0-9a-f]*\d)[0-9a-f]{8})$",
    re.IGNORECASE,
)

_BRACKET_JUNK_RE = re.compile(
    r"[\[(]\s*(?:official\s*(?:music\s*|lyric(?:s)?\s*|hd\s*|4k\s*|hq\s*)?(?:video|audio|lyric\s*video|visualizer|visualiser|mv|pv)|"
    r"official\s+lyrics?|music\s+video|lyrics?\s+video|audio\s+only|full\s+audio|"
    r"lyrics?|audio|(?:2160|1440|1080|720|480|360)p(?:60|30)?|uhd|fhd|hd|hq|4k|8k|mv|pv|"
    r"\d{2,3}\s*k(?:bps)?|flac|\d{4}[\s_-]*remaster(?:ed)?|remaster(?:ed)?(?:[\s_-]*\d{4})?|"
    r"explicit|clean|radio\s*edit|album\s*version|bonus\s*track|live|mono|stereo|"
    r"feat\.?[^\])]*|ft\.?[^\])]*)\s*[\])]",
    re.IGNORECASE,
)

# Bare underscore-delimited numeric bitrates (_320, _256, _192, _128), stripped before '_' -> ' '
_TRAILING_UNDERSCORE_BITRATE_RE = re.compile(
    r"(?:_(?:\d{2,3}_)?(?:320|256|192|128))+$",
    re.IGNORECASE,
)

_TRAILING_RIP_JUNK_RE = re.compile(
    r"(?:[\s_-]+(?:\d{2,3}[\s_-]+)?(?:"
    r"(?:2160|1440|1080|720|480|360|240)p(?:60|30)?"
    r"|4k|8k|uhd|fhd|hd|hq"
    r"|vbr|cbr|\d{2,3}\s*k(?:bps)?|flac|mp3|wav|m4a|ogg|aac|opus|web[\s_-]?dl|webrip"
    r"))+$",
    re.IGNORECASE,
)

_TRAILING_NOISE_WORDS_RE = re.compile(
    r"(?:[\s_\-–—|]+)(?:"
    r"official\s+(?:music\s+|lyric(?:s)?\s+|hd\s+|4k\s+|hq\s+)?(?:video|audio|visualizer|visualiser|mv|pv)"
    r"|official\s+lyrics?"
    r"|(?:music|lyric(?:s)?)\s+video"
    r"|audio\s+only|full\s+audio"
    r"|\d{4}[\s_-]+remaster(?:ed)?"
    r"|remaster(?:ed)?(?:[\s_-]+\d{4})?"
    r")(?:\b.*)?$",
    re.IGNORECASE,
)

# Applied BEFORE '_' -> ' ' so '03_Everlong' strips cleanly while '21 Guns', '1979', and 'Track 8' survive
_LEADING_TRACK_RE = re.compile(
    r"^(?:(?:cd|disc|disk|side)\s*\d+\s*[-._\s]\s*)?"
    r"(?:"
    r"track\s*#?\s*\d{1,3}\s*[-._):]\s*"
    r"|#\d{1,3}(?:\s*[-._)]\s*|\s+)"
    r"|\d{1,2}\s*[-.]\s*\d{1,3}(?:\s*[-._)]\s*|\s+)"
    r"|\d{1,3}\s*[-._)]\s*"
    r"|0\d{1,2}\s+"
    r")",
    re.IGNORECASE,
)

_PURE_TRACK_SEG_RE = re.compile(
    r"^(?:(?:cd|disc|disk)\s*\d+|track\s*#?\s*\d{1,3}|(?:\d{1,2}[-.])?\d{1,3}|[A-Da-d]\d)$",
    re.IGNORECASE,
)


def _fmt_dur(sec_val) -> str:
    try:
        s = int(round(float(sec_val)))
        return f"{s // 60}:{s % 60:02d}"
    except Exception:
        return "?:??"


def strip_track_and_rip_junk(text: str) -> str:
    """Strip downloader prefixes, YouTube IDs, 8-hex hashes, track/disc numbers, and rip/quality suffixes."""
    if not text:
        return ""
    s = text.strip()
    s = _DOWNLOADER_PREFIX_RE.sub("", s)
    s = re.sub(r"^.*?youtube[_\s-]*media[_\s-]+[A-Za-z0-9_-]{11}[_\s-]+", "", s, flags=re.IGNORECASE)
    s = _TRAILING_HASH_RE.sub("", s)
    s = _TRAILING_UNDERSCORE_BITRATE_RE.sub("", s)
    s = _TRAILING_RIP_JUNK_RE.sub("", s)
    s = _BRACKET_JUNK_RE.sub(" ", s)
    # Strip any remaining generic trailing [1080p] / (Audio) brackets
    s = re.sub(r"[\[(][^\])]*[\])]", " ", s)
    s = _LEADING_TRACK_RE.sub("", s.strip())
    s = s.replace("_", " ")
    s = re.sub(r"\s+", " ", s).strip(" -._|")
    for _ in range(3):
        prev = s
        s = _TRAILING_NOISE_WORDS_RE.sub("", s).strip(" -._|")
        s = _TRAILING_RIP_JUNK_RE.sub("", s).strip(" -._|")
        s = _TRAILING_HASH_RE.sub("", s).strip(" -._|")
        s = _LEADING_TRACK_RE.sub("", s).strip(" -._|")
        if s == prev:
            break
    return re.sub(r"\s+", " ", s).strip(" -._|")


def parse_clean_artist_title(raw: str) -> Tuple[str, str, str]:
    """
    Parse a raw filename stem or search string into (artist, title, clean_query).
    Drops track numbers, album middle segments, YouTube downloader prefixes, 8-hex hashes,
    and unbracketed/bracketed rip & quality suffixes while preserving real title numbers.
    """
    if not raw or not raw.strip():
        return "", "", ""

    s = raw.strip()
    # Remove file extension if user pasted a filename
    s = re.sub(r"\.(?:mp3|flac|wav|m4a|ogg|aac|opus|wma|mp4|mkv|webm)$", "", s, flags=re.IGNORECASE)

    # Strip known downloader prefix + 11-char YT ID, trailing 8-hex hash, and rip suffixes BEFORE '_' -> ' '
    s = _DOWNLOADER_PREFIX_RE.sub("", s)
    # Also catch generic `..._YouTube_Media_<11char>_` if domain changed
    s = re.sub(r"^.*?youtube[_\s-]*media[_\s-]+[A-Za-z0-9_-]{11}[_\s-]+", "", s, flags=re.IGNORECASE)
    s = _TRAILING_HASH_RE.sub("", s)
    s = _TRAILING_UNDERSCORE_BITRATE_RE.sub("", s)
    s = _TRAILING_RIP_JUNK_RE.sub("", s)
    s = _BRACKET_JUNK_RE.sub(" ", s)
    s = re.sub(r"[\[(][^\])]*[\])]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()

    # Split on spaced hyphens ` - ` or em/en dashes first (standard Artist - Album - Track - Title)
    raw_parts = [seg.strip() for seg in re.split(r"\s+[-–—]\s+", s) if seg.strip()]
    parts: List[str] = []
    for seg in raw_parts:
        if _PURE_TRACK_SEG_RE.fullmatch(seg):
            continue
        cleaned_seg = strip_track_and_rip_junk(seg)
        if cleaned_seg and not _PURE_TRACK_SEG_RE.fullmatch(cleaned_seg):
            parts.append(cleaned_seg)

    if len(parts) >= 3:
        # e.g. 'Artist - Album - 07 Song Title' -> keep Artist (first) and Song Title (last)
        artist, title = parts[0], parts[-1]
        if artist.lower() == title.lower() and len(parts) >= 2:
            title = parts[1]
        return artist, title, f"{artist} - {title}"

    if len(parts) == 2:
        artist, title = parts[0], parts[1]
        return artist, title, f"{artist} - {title}"

    single = parts[0] if parts else strip_track_and_rip_junk(s)
    # Handle hyphen-slugged downloader stems like 'Superheaven-Sounds-of-Goodbyes-Official-Audio'
    # while keeping 2-token Word-Digits band names like 'Blink-182' or 'Sum-41' intact.
    if "-" in single and " " not in single:
        slug_tokens = [t for t in single.split("-") if t]
        if not (len(slug_tokens) == 2 and slug_tokens[1].isdigit()):
            while len(slug_tokens) > 1 and _PURE_TRACK_SEG_RE.fullmatch(slug_tokens[0]):
                slug_tokens.pop(0)
            single = " ".join(slug_tokens)
            single = strip_track_and_rip_junk(single)

    return "", single, single


def _fetch_lrclib_json(url: str, timeout: float) -> List[dict]:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "UTAScribe-Studio/4.0 (vocal alignment workstation)"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return data if isinstance(data, list) else []


def search_lrclib_matches(query: str, timeout: float = 10.0) -> Tuple[str, Dict[str, str]]:
    """Search LRCLIB with automatic track-number/junk stripping and multi-stage fallback."""
    q_raw = (query or "").strip()
    if not q_raw:
        return "Enter a song title (and artist, e.g. 'Artist - Song') first.", {}

    artist_hint, title_hint, q_clean = parse_clean_artist_title(q_raw)
    if not q_clean:
        q_clean = q_raw

    urls_to_try: List[str] = []
    # 1. Structured artist + track search when 'Artist - Song' is clear
    if artist_hint and title_hint:
        params = urllib.parse.urlencode({"artist_name": artist_hint, "track_name": title_hint})
        urls_to_try.append(f"https://lrclib.net/api/search?{params}")
        urls_to_try.append("https://lrclib.net/api/search?q=" + urllib.parse.quote(f"{artist_hint} {title_hint}"))

    # 2. Cleaned free-text search
    q_url = "https://lrclib.net/api/search?q=" + urllib.parse.quote(q_clean)
    if q_url not in urls_to_try:
        urls_to_try.append(q_url)

    # 3. De-punctuated fallback (e.g. apostrophes/hyphens) and raw fallback if different
    q_alnum = re.sub(r"[^\w\s]", " ", q_clean)
    q_alnum = re.sub(r"\s+", " ", q_alnum).strip()
    if q_alnum and q_alnum.lower() != q_clean.lower():
        urls_to_try.append("https://lrclib.net/api/search?q=" + urllib.parse.quote(q_alnum))

    if title_hint and artist_hint:
        # Last-resort title-only search if artist tag had a typo or 'feat.' mismatch
        urls_to_try.append("https://lrclib.net/api/search?q=" + urllib.parse.quote(title_hint))

    items: List[dict] = []
    last_err: Optional[Exception] = None
    seen_ids = set()

    for url in urls_to_try:
        try:
            batch = _fetch_lrclib_json(url, timeout=timeout)
            for it in batch:
                it_id = it.get("id") or (it.get("artistName"), it.get("trackName"), it.get("duration"))
                if it_id not in seen_ids:
                    seen_ids.add(it_id)
                    items.append(it)
            if items:
                break
        except Exception as exc:
            last_err = exc

    if not items and last_err is not None:
        return f"LRCLIB lookup failed: {last_err}", {}

    if not items:
        shown = f"'{q_clean}'" if q_clean == q_raw else f"'{q_clean}' (cleaned from '{q_raw}')"
        return f"No LRCLIB matches found for {shown}. Try 'Artist - Song' or paste lyrics manually.", {}

    matches: Dict[str, str] = {}
    for idx, item in enumerate(items):
        synced = (item.get("syncedLyrics") or "").strip()
        plain = (item.get("plainLyrics") or "").strip()
        has_synced = bool(synced and "[" in synced and ":" in synced)
        chosen = synced if has_synced else plain
        if not chosen:
            continue
        title = item.get("trackName") or item.get("name") or q_clean
        artist = item.get("artistName") or "Unknown Artist"
        album = item.get("albumName") or ""
        dur = _fmt_dur(item.get("duration"))
        sync_tag = " [Synced LRC]" if has_synced else ""
        label = f"{len(matches) + 1}. {artist} — {title} ({dur})" + (f" [{album}]" if album else "") + sync_tag
        matches[label] = chosen
        if len(matches) >= 12:
            break

    if not matches:
        return f"Found {len(items)} entries for '{q_clean}', but none had usable lyrics.", {}

    cleaned_note = f" (cleaned to '{q_clean}')" if q_clean.lower() != q_raw.lower() else ""
    return f"Found {len(matches)} match(es){cleaned_note} — pick the right track below.", matches
