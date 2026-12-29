"""UTAScribe QA & Regression Sanity Checker.

Usage:
    python tools/qa_check.py path/to/output.svp [path/to/alignment_report.json]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def check_svp(svp_path: Path, report_path: Path | None = None) -> int:
    svp = json.loads(svp_path.read_text(encoding="utf-8"))
    bpm = float(svp["time"]["tempo"][0]["bpm"])
    notes = svp["tracks"][0]["mainGroup"]["notes"]

    def b2s(blicks: float) -> float:
        return blicks / 705600000.0 * (60.0 / bpm)

    long_notes = []
    for idx, n in enumerate(notes):
        dur_s = b2s(n["duration"])
        if dur_s > 2.5:
            long_notes.append((idx, round(b2s(n["onset"]), 2), round(dur_s, 2), n["lyrics"], n["pitch"]))

    print(f"SVP: {svp_path.name} | BPM: {bpm:.2f} | Notes: {len(notes)}")
    print(f"Notes > 2.5s: {len(long_notes)}")
    for ln in long_notes[:15]:
        print(f"  idx={ln[0]} t={ln[1]}s dur={ln[2]}s lyric='{ln[3]}' midi={ln[4]}")

    if report_path and report_path.exists():
        rep = json.loads(report_path.read_text(encoding="utf-8"))
        reasons: dict[str, int] = {}
        for fl in rep.get("flags", []):
            r = fl.get("reason", "unknown")
            reasons[r] = reasons.get(r, 0) + 1
        print(
            f"Report: v{rep.get('utascribe_version')} | elapsed={rep.get('elapsed_sec')}s | "
            f"words={rep.get('aligned_words')}/{rep.get('total_words')} | flagged={rep.get('flagged_count')}"
        )
        print(f"Flag breakdown: {reasons}")

    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python tools/qa_check.py <file.svp> [alignment_report.json]")
        sys.exit(1)
    svp_p = Path(sys.argv[1])
    rep_p = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    sys.exit(check_svp(svp_p, rep_p))
