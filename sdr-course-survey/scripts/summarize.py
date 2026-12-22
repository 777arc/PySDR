#!/usr/bin/env python3
"""Regenerate data/by_school.csv and print last-offered coverage per school."""
import collections
import csv
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CATS = [
    "SDR & hands-on radio",
    "Wireless & communication systems",
    "Comm theory, info theory & coding",
    "RF, microwave & antennas",
    "Radar & EW",
    "Signal processing & estimation",
    "Wireless networks",
]

with open(os.path.join(ROOT, "data", "courses.csv"), newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

schools = list(dict.fromkeys(r["School"] for r in rows))
by_cat = collections.defaultdict(collections.Counter)
missing = collections.Counter()
for r in rows:
    by_cat[r["School"]][r["Category"]] += 1
    if r["Last offered"].startswith("Not found"):
        missing[r["School"]] += 1

with open(os.path.join(ROOT, "data", "by_school.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["School", "Total", *CATS])
    for s in schools:
        w.writerow([s, sum(by_cat[s].values()), *[by_cat[s][c] for c in CATS]])

print(f"{'School':28} total  not-found")
for s in schools:
    print(f"{s:28} {sum(by_cat[s].values()):5}  {missing[s]:9}")
print(f"{'ALL':28} {len(rows):5}  {sum(missing.values()):9}")
