# Known limitations

## Machine learning

- Two-class targets only. No regression or multiclass.
- One stratified split. No cross-validation, tuning, threshold choice or calibration.
- SMOTE interpolates encoded categories, which can produce in-between values. SMOTE-NC is not implemented.
- Forward and backward fill cannot be used for training.
- "Drop rows with missing values" means such rows cannot be scored, so a model may be evaluated on fewer rows. The
  count is shown.
- The suggested target is simply the last column and may not have two values.

- The leakage audit checks step order against the split only, not the columns, duplicate rows, groups or time.
- The case study's live run took 28 seconds the first time and 14 with libraries loaded on Render (27 December 2026,
  one measurement each). It has its own limit of 75 seconds (`LIVE_RUN_TIMEOUT`); if it is exceeded, or the server is
  busy, the recorded figures still show. Locally its peak was about 190 MB for a process running only it.

## Hosting

- Fitted models and jobs live in one process. A restart, sleep or redeploy loses them; more than one process or
  instance would break prediction and job status.
- Training runs one job at a time, with up to three queued or running.
- Previews, predictions and PDF export must finish within 30 seconds. Only the case study's live run has longer.

## Resources (measured locally, not on Render)

`python -m scripts.measure_resources`, arm64, one process per row, training code only
([resources.json](evidence/resources.json)):

| Scenario | Training rows | Seconds | Peak memory, MB |
| --- | --- | --- | --- |
| Server imported, no training library loaded | - | - | 94 |
| stroke.csv, 8 models | 4,088 | 9.2 | 334 |
| `scripts/data/neo_v2.csv`, 90,836 rows (SVM refused) | 72,668 | 10.3 | 261 |
| 47 number columns at the row limit (SVM refused) | 80,000 | 55.1 | 405 |
| SVM alone, 100 columns at its limit | 10,000 | 8.9 | 450 |

Times include loading the libraries on first use, and vary with what else the machine is doing.

A running server also holds the web stack, up to 80 MB of cached tables and up to 60 MB of models. **These figures do
not show that the app fits a 512 MB host: the worst cases added together exceed it.** The defaults were lowered during
this work (80,000 training rows, 10,000 for SVM, 60 MB of models, 80 MB of tables). On a smaller or slower host lower
them further through the environment. K-Nearest Neighbors stores its training rows (29 MB in the wide
case); a model over 40 MB is scored but not kept.

One table is read at a time, workbooks are refused above 64 MB unpacked and the table cache counts text at its real
size.

## Other

- A CSV cell starting with `=`, `+`, `-` or `@` that is not a number is exported with a leading apostrophe. If such a
  value is a category and the file is uploaded again, it no longer matches.
- Prediction takes CSV only, though training also reads XLSX.
- A dataset whose compressed file exceeds 15 MB cannot be restored after a restart.
- The per-address rate limit uses the connecting address. Behind a proxy this may be the proxy's, making the limit
  shared by all users. Not verified on Render.
- AniExplorer's routes share this process, its memory and its per-address rate limit.
- The session token is in localStorage, so a script injected into the page could read it.
- Not tested in Firefox, on real phones or with a screen reader. The ModelStrata flows ran in Chromium only.
