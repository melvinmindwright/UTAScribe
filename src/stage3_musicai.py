"""Optional Stage 3 Cloud Aligner: Music.AI REST API (Lyrics Alignment).

100% opt-in ("Bring Your Own API Key"):
  - Uses Python's standard library only (zero extra pip dependencies).
  - Never makes network calls unless the user enters a Music.AI API key in Advanced Options.
  - Automatically falls back to local Wav2Vec2 alignment if the key is empty or a job fails.

API Reference: https://music.ai/docs/api/reference/
"""
from __future__ import annotations

import json
from pathlib import Path
import time
from typing import List, Optional
import urllib.error
import urllib.request

from .config import PipelineConfig
from .lyrics import LyricWord
from .stage3_align import AlignedWord


MUSIC_AI_BASE = "https://api.music.ai/v1"


def _api_json(
    method: str,
    url: str,
    api_key: str,
    payload: Optional[dict] = None,
    timeout: int = 60,
) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {
        "Authorization": api_key.strip(),
        "User-Agent": "UTAScribe/3.6.1",
    }
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8")
        return json.loads(body) if body else {}


def _upload_audio_to_musicai(wav_path: Path, api_key: str) -> str:
    """Request a signed upload URL from Music.AI and PUT the WAV file."""
    signed = _api_json("GET", f"{MUSIC_AI_BASE}/upload", api_key)
    upload_url = signed.get("uploadUrl")
    download_url = signed.get("downloadUrl")
    if not upload_url or not download_url:
        raise RuntimeError(f"Music.AI /upload returned unexpected payload: {signed}")

    wav_bytes = wav_path.read_bytes()
    put_req = urllib.request.Request(
        upload_url,
        data=wav_bytes,
        headers={"Content-Type": "audio/wav"},
        method="PUT",
    )
    with urllib.request.urlopen(put_req, timeout=180) as resp:
        if resp.status not in (200, 201, 204):
            raise RuntimeError(f"Music.AI file upload failed with HTTP {resp.status}")
    return str(download_url)


def _extract_word_timestamps_from_result(result_obj: object) -> List[tuple]:
    """Recursively locate word/syllable timestamp entries ({start, end, word/text}) in Music.AI output."""
    found: List[tuple] = []

    def _walk(node: object) -> None:
        if isinstance(node, list):
            for item in node:
                _walk(item)
        elif isinstance(node, dict):
            text = node.get("word") or node.get("text") or node.get("lyric") or node.get("syllable")
            st = node.get("start") if "start" in node else node.get("startTime")
            en = node.get("end") if "end" in node else node.get("endTime")
            if text is not None and st is not None and en is not None:
                try:
                    found.append((str(text).strip(), float(st), float(en), float(node.get("confidence", 0.92))))
                    return
                except (TypeError, ValueError):
                    pass
            for v in node.values():
                _walk(v)

    _walk(result_obj)
    return found


def run_musicai_lyric_alignment(
    align_wav: Path,
    words: List[LyricWord],
    raw_lyrics: str,
    cfg: PipelineConfig,
) -> List[AlignedWord]:
    """Run optional Music.AI lyric alignment workflow and map timestamps onto parsed LyricWords."""
    api_key = (getattr(cfg, "musicai_api_key", "") or "").strip()
    workflow = (getattr(cfg, "musicai_workflow", "") or "").strip()
    if not api_key:
        raise ValueError("Music.AI API key is empty.")
    if not workflow:
        raise ValueError(
            "Music.AI workflow slug is empty. Create a Lyrics Alignment workflow in your Music.AI dashboard "
            "and paste its slug into Advanced Engine Options."
        )

    print(f"[Stage 3 - Music.AI] Uploading vocal stem to Music.AI (workflow={workflow})...")
    download_url = _upload_audio_to_musicai(align_wav, api_key)

    job_payload = {
        "name": f"UTAScribe_{align_wav.stem}",
        "workflow": workflow,
        "params": {
            "inputUrl": download_url,
            "lyrics": raw_lyrics,
        },
    }
    created = _api_json("POST", f"{MUSIC_AI_BASE}/job", api_key, payload=job_payload)
    job_id = created.get("id")
    if not job_id:
        raise RuntimeError(f"Music.AI job creation failed: {created}")

    print(f"[Stage 3 - Music.AI] Job {job_id} queued; polling for completion...")
    deadline = time.time() + 240.0
    job_data = {}
    while time.time() < deadline:
        job_data = _api_json("GET", f"{MUSIC_AI_BASE}/job/{job_id}", api_key)
        status = str(job_data.get("status", "")).upper()
        if status == "SUCCEEDED":
            break
        if status in ("FAILED", "CANCELLED"):
            raise RuntimeError(f"Music.AI job {job_id} {status}: {job_data.get('error')}")
        time.sleep(2.5)
    else:
        raise TimeoutError(f"Music.AI job {job_id} timed out after 240s")

    result = job_data.get("result") or {}
    # If result contains a JSON URL, fetch it
    entries = _extract_word_timestamps_from_result(result)
    if not entries and isinstance(result, dict):
        for val in result.values():
            if isinstance(val, str) and val.startswith("http"):
                try:
                    req = urllib.request.Request(val, headers={"User-Agent": "UTAScribe/3.6.1"})
                    with urllib.request.urlopen(req, timeout=60) as resp:
                        fetched = json.loads(resp.read().decode("utf-8"))
                    entries = _extract_word_timestamps_from_result(fetched)
                    if entries:
                        break
                except Exception:
                    continue

    if not entries:
        raise RuntimeError(f"Music.AI job succeeded but no word timestamps found in result: {list(result.keys())}")

    # Align returned timestamp entries monotonically to parsed LyricWords
    aligned: List[AlignedWord] = []
    n_entries = len(entries)
    for idx, lw in enumerate(words):
        if idx < n_entries:
            _, st, en, conf = entries[idx]
            if en <= st:
                en = st + 0.08
            aligned.append(AlignedWord(word=lw, start_sec=st, end_sec=en, confidence=conf))
        elif aligned:
            prev_end = aligned[-1].end_sec
            aligned.append(AlignedWord(word=lw, start_sec=prev_end, end_sec=prev_end + 0.12, confidence=0.3))

    print(f"[Stage 3 - Music.AI] Aligned {len(aligned)}/{len(words)} words via Music.AI.")
    return aligned
