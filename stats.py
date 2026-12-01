"""Show outreach summary statistics from outreach_log.csv."""

from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path

LOG_PATH = Path(__file__).resolve().parent / "outreach_log.csv"


def main() -> int:
    if not LOG_PATH.exists():
        print("No outreach_log.csv found yet. Run outreach.py first.")
        return 0

    rows = []
    with LOG_PATH.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        print("outreach_log.csv is empty.")
        return 0

    counts = Counter((r.get("status") or "unknown").strip() for r in rows)
    sent_scores = [
        float(r["match_score"])
        for r in rows
        if r.get("status") in ("sent", "sent_no_note", "sent_inmail") and r.get("match_score")
    ]
    skill_counts: Counter[str] = Counter()
    for r in rows:
        if r.get("status") in ("sent", "sent_no_note", "sent_inmail"):
            for sk in (r.get("matched_skills") or "").split(","):
                s = sk.strip()
                if s and s.lower() != "none":
                    skill_counts[s] += 1

    print("=" * 50)
    print("LinkedIn Outreach Summary")
    print("=" * 50)
    print(f"Total logged events : {len(rows)}")
    for status, cnt in counts.most_common():
        print(f"  {status:22s}: {cnt}")
    if sent_scores:
        avg = sum(sent_scores) / len(sent_scores)
        print(f"\nAverage match score (sent): {avg:.1f}%")
    if skill_counts:
        top_skills = ", ".join(f"{k} ({v})" for k, v in skill_counts.most_common(6))
        print(f"Top matched skills (sent) : {top_skills}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
