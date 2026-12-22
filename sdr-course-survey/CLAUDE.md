# SDR / RF / Wireless course survey: project context

## What this project is
A survey of courses related to **software-defined radio (SDR), RF signal processing and wireless communications** at 36 US universities. Each course has a **"Last offered"** value saying when it was most recently taught (or is next scheduled).

The work started in a Claude chat. It produced a live Claude Sheet with two tabs, "Courses" and "By school". `data/courses.csv` is an exact copy of that sheet as of 2026-11-12. **From now on this repo is the source of truth.** The sheet will not update itself. To refresh it, re-import `data/courses.csv`.

## Files
| Path | What it is |
|---|---|
| `data/courses.csv` | Main table: 679 courses, 36 schools. Columns: School, Course #, Title, Category, Level, Last offered, Notes, Source |
| `data/by_school.csv` | Course count per school and category. Regenerate it with `scripts/summarize.py` |
| `data/findings/*.csv` | New last-offered findings, one file per batch. See `data/findings/README.md` |
| `scripts/merge_findings.py` | Merges the findings into `courses.csv` and adds a "Last offered evidence" column |
| `scripts/summarize.py` | Rebuilds by_school.csv and prints how many rows are still "Not found" per school |
| `history/build_courses.py` | The script that built the original course list, kept for provenance (writes `courses.csv`/`summary.csv` in its CWD) |
| `history/last.py` | The last-offered findings from the chat session, with their sources in comments |

## Conventions (keep these consistent)
**Category** is exactly one of:
- SDR & hands-on radio
- Wireless & communication systems
- Comm theory, info theory & coding
- RF, microwave & antennas
- Radar & EW
- Signal processing & estimation
- Wireless networks

**Level** is one of: Undergrad, Grad, UG/Grad.

**Last offered** takes one of these forms:
- `Fall 2026`, `Spring 2025`, `Winter 2026`, `Autumn 2026` (use the school's own term names): the most recent term the course actually ran, per a schedule, course page or dated syllabus. **Today is 2026-11-12**, so the current term (Fall/Autumn 2026) counts as "last offered" when the course is running now.
- `Next: Spring 2027` or `Scheduled Winter 2027`: only a future offering was found.
- `Spring 2026 (scheduled Spring 2027)`: both a past and a future offering were found.
- `... (inferred: offered every Fall)` or `... (inferred from dept rotation)`: derived from a catalog pattern, not an actual listing. Upgrade these to real terms when a schedule confirms them.
- `Not in <source> <term range>`: checked and absent, e.g. `Not in Rice schedules Spring 2025-Fall 2026`. Always name the range you checked.
- `Not found (<reason>)`: not yet determined. **These are the remaining work.**

Never guess a term. If a schedule only shows the current or next term, say exactly that.

## Status and remaining work
About 290 of 679 rows have a real answer. **About 387 rows are still "Not found".** In the chat session they were blocked because the class-search pages need JavaScript or sat behind bot blocks, and only a non-JS fetcher was available. Locally you have a real network connection and can run Playwright or headless Chromium, so most of these should now be reachable.

Run `python scripts/summarize.py` for current counts. As of the handoff:

| School | Not found / total | Why it was blocked | Where to start |
|---|---|---|---|
| Naval Postgraduate School | 33/33 | No public schedule | Probably not obtainable. Check the NPS course catalog and ECE faculty pages or syllabi. A "Not in…" result is fine here |
| Stevens | 29/29 | Not publicly searchable | Stevens' public schedule of classes or Workday guest search |
| Arizona State | 26/26 | Class search needs JS | catalog.apps.asu.edu/catalog/classes. Watch the network tab for its JSON API |
| Virginia Tech | 25/26 | Timetable form | VT Timetable of Classes (public Banner form, takes POSTs) |
| UT Dallas | 23/23 | CourseBook blocks bots | coursebook.utdallas.edu works in a real browser. Past terms are searchable |
| NC State | 22/23 | Class search not public to fetcher | NC State registrar class search (JS) |
| Michigan | 20/21 | Schedule not searchable | LSA/Engineering course guide or Wolverine Access schedule of classes. Also the ECE dept course pages |
| Ohio State | 20/21 | Fetcher truncated | **Easy:** `https://content.osu.edu/v2/classes/search?q=ECE%205011&campus=col&term=1262` returns JSON. Term codes: 1258=Autumn 2025, 1262=Spring 2026, 1264=Summer 2026, 1268=Autumn 2026 |
| Rutgers | 20/22 | Needs JS | Rutgers Schedule of Classes. Look for its JSON course API (year / term / campus=NB) |
| UT Austin | 20/24 | Course schedule needs a UT EID login | Probably blocked without a login. Try dept pages, faculty course pages and "Spring 2026 courses" flyers (one was used for 4 rows) |
| Northeastern | 19/19 | Not searchable | Northeastern's public Banner class search, or SearchNEU |
| WPI | 17/17 | Listings need JS | courselistings.wpi.edu |
| Purdue | 15/17 | Not searchable | Purdue's class schedule. Also check for a public Purdue course API |
| Cleveland State | 14/14 | No public schedule found | CSU class search (Campus Solutions guest) |
| Stanford | 13/15 | ExploreCourses robots-blocked for the fetcher | explorecourses.stanford.edu works in a browser and lists "Terms offered" per year |
| Iowa State | 11/11 | Not searchable | classes.iastate.edu. Also, the course numbers were missing from the catalog page used, so the rows say "(not shown)". Fix those Course # values too |
| UCLA | 11/15 | Needs JS | UCLA Schedule of Classes (registrar), plus the ECE dept's past course offerings |
| NYU Tandon | 9/10 | Not searchable | NYU public class search (Albert guest) |
| Notre Dame | 9/10 | Not public to fetcher | Notre Dame class search |
| Georgia Tech | 9/39 | OSCAR not searchable | GT's Banner 9 guest class search. Also replace the "On/Not on ECE's projected grad schedule…" rows with exact terms |
| Drexel | 8/12 | Not checked yet | termmasterschedule.drexel.edu is public plain HTML and should be easy |
| Purdue Fort Wayne | 5/6 | Not searchable | PFW class schedule |
| Johns Hopkins (Homewood) | 4/48 | Homewood schedule | sis.jhu.edu/classes public search |
| USC | 3/5 | Needs JS | classes.usc.edu |
| SMU | 2/3 | Catalog pages errored | SMU class search |

The "Where to start" entries are leads, not verified endpoints, except for Ohio State's, which returned data during the chat. Check each one before relying on it.

## How to work
1. Work one school at a time. Get every course's most recent offering, checking roughly Fall 2024 through Spring 2027 where the schedule allows.
2. Prefer bulk sources: one term listing for the whole department beats per-course lookups. Where a JSON API sits behind a JS page, call the API directly with `requests`. Use Playwright only when you have to.
3. Write the results to `data/findings/<school>.csv` with an Evidence URL for every row, then run `scripts/merge_findings.py --dry-run`, then run it for real.
4. Run `scripts/summarize.py` to confirm the counts went down.
5. Be polite to university servers: throttle requests (about 1 per second), respect robots.txt for automated crawling, and don't hammer search endpoints.
6. Relevant courses not in the table can be added. Append them to `courses.csv` inside their school's block, with Notes = "Added during schedule check".

## Optional extras the user may ask for
- Re-check the "inferred" rows (Utah, Arizona) against real schedules.
- Export to .xlsx with a filter on Category and Last offered.
