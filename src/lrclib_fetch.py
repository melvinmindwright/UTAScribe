"""Zero-key LRCLIB lyrics fetcher returning multiple selectable matches."""
from __future__ import annotations

import json
import urllib.parse
import urllib.request
from typing import Dict, List, Tuple


def _fmt_dur(sec_val) -> str:
    try:
        s = int(round(float(sec_val)))
        return f"{s // 60}:{s % 60:02d}"
    except Exception:
        return "?:??"


def search_lrclib_matches(query: str, timeout: float = 10.0) -> Tuple[str, Dict[str, str]]:
    """Search LRCLIB and return (status_message, {display_label: plain_lyrics})."""
    q = query.strip()
    if not q:
        return "Enter a song title (and artist, e.g. 'Artist - Song') first.", {}

    url = "https://lrclib.net/api/search?q=" + urllib.parse.quote(q)
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "SongToUSTX-Studio/0.2 (non-commercial UTAU fan tool)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            items = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        return f"LRCLIB lookup failed: {exc}", {}

    if not items:
        return f"No LRCLIB matches found for '{q}'. Try adding the artist name or paste lyrics manually.", {}

    matches: Dict[str, str] = {}
    for idx, item in enumerate(items):
        synced = (item.get("syncedLyrics") or "").strip()
        plain = (item.get("plainLyrics") or "").strip()
        has_synced = bool(synced and "[" in synced and ":" in synced)
        chosen = synced if has_synced else plain
        if not chosen:
            continue
        title = item.get("trackName") or item.get("name") or q
        artist = item.get("artistName") or "Unknown Artist"
        album = item.get("albumName") or ""
        dur = _fmt_dur(item.get("duration"))
        sync_tag = " [Synced LRC]" if has_synced else ""
        label = f"{idx + 1}. {artist} — {title} ({dur})" + (f" [{album}]" if album else "") + sync_tag
        matches[label] = chosen
        if len(matches) >= 12:
            break

    if not matches:
        return f"Found {len(items)} entries for '{q}', but none had plain lyrics.", {}

    return f"Found {len(matches)} match(es) — pick the right artist/track below (or click Clear Lyrics).", matches

