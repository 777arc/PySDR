# Findings

Drop one CSV per school (or per batch) here, e.g. `ohio_state.csv`, with this header:

```
School,Course #,Last offered,Evidence
Ohio State,ECE 5011,Spring 2026,https://content.osu.edu/v2/classes/search?q=ECE%205011&campus=col&term=1262
```

- `School` and `Course #` must match `data/courses.csv` exactly.
- `Last offered` follows the conventions in CLAUDE.md.
- `Evidence` is the URL (or a short note) that shows the term.

Then run `python scripts/merge_findings.py` (add `--dry-run` first to preview).
