#!/usr/bin/env python3
"""Merge "last offered" findings into data/courses.csv.

Reads every CSV in data/findings/ with columns:
    School, Course #, Last offered, Evidence
(Evidence = URL or short note on where the term came from.)

For each finding it sets the course's "Last offered" value and records the
evidence in a "Last offered evidence" column (added if missing).

Rules:
  - School and Course # must match an existing row exactly; unmatched findings
    are reported, never silently dropped or appended.
  - A finding never overwrites an existing specific term with "Not found ...".
  - Files are applied in sorted filename order, so later files win.

Usage:  python scripts/merge_findings.py [--dry-run]
"""
import csv
import glob
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COURSES = os.path.join(ROOT, "data", "courses.csv")
FINDINGS = os.path.join(ROOT, "data", "findings", "*.csv")
EVID = "Last offered evidence"


def main(dry_run: bool) -> None:
    with open(COURSES, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
        fields = list(rows[0].keys())
    if EVID not in fields:
        fields.insert(fields.index("Last offered") + 1, EVID)
        for r in rows:
            r[EVID] = ""

    index = {(r["School"], r["Course #"]): r for r in rows}
    changed, unmatched, skipped = 0, [], []

    for path in sorted(glob.glob(FINDINGS)):
        with open(path, newline="", encoding="utf-8") as f:
            for fnd in csv.DictReader(f):
                key = (fnd["School"].strip(), fnd["Course #"].strip())
                val = fnd["Last offered"].strip()
                row = index.get(key)
                if row is None:
                    unmatched.append((os.path.basename(path), *key))
                    continue
                old = row["Last offered"]
                if val.startswith("Not found") and old and not old.startswith("Not found"):
                    skipped.append((key, old, val))
                    continue
                if old != val or row[EVID] != fnd.get("Evidence", ""):
                    row["Last offered"] = val
                    row[EVID] = fnd.get("Evidence", "").strip()
                    changed += 1

    print(f"updated {changed} rows")
    for u in unmatched:
        print("UNMATCHED", *u)
    for s in skipped:
        print("KEPT existing", s)
    remaining = sum(1 for r in rows if r["Last offered"].startswith("Not found"))
    print(f"still 'Not found': {remaining} of {len(rows)}")

    if not dry_run:
        with open(COURSES, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main("--dry-run" in sys.argv)
