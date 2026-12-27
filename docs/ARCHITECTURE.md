# Architecture

ModelStrata is a static React app and one FastAPI process. The same process can also serve the API of AniExplorer, an
unrelated product, as an add-on.

```mermaid
flowchart LR
  B[Browser: React workbench] -- HTTPS JSON, session id + token --> A[FastAPI, one process]
  A --> M[(MongoDB: session record, uploaded file, last scores)]
  A --> S[Process memory: parsed tables, fitted models, training jobs]
  A -. optional summary + question .-> G[Groq]
  X[AniExplorer web app] -- /aniexplorer --> A
  A -. add-on only .-> L[MyAnimeList API]
```

## Backend

| Module | Responsibility |
| --- | --- |
| `ml/recipe.py` | Strict schema of a recipe and of the recipe file. No data or learned values |
| `ml/engine.py` | `fit_step` is the only code that learns from data; `apply_step` uses what was learned |
| `ml/training.py` | Target, split, preparation, balancing, fitting, metrics |
| `ml/pipeline.py` | `FittedPipeline`: fitted steps, column list and estimator. `score` never fits |
| `ml/inference.py` | Reads a new CSV, checks and types columns, scores, writes safe CSV |
| `ml/inspect.py` | Before/after description of one step |
| `ml/audit.py` | Finds preparation that sees test rows, from step order alone |
| `case_studies/`, `routes/case_studies.py` | Recorded benchmarks, their recipes, the bounded live run |
| `sessions.py` | Upload, restore from storage, access check, recipe saving, compute slots |
| `store.py` | Bounded caches of sessions and fitted models |

`ml/libraries.py` imports scikit-learn, XGBoost, LightGBM and imbalanced-learn when they are first needed, not at
start-up. The PDF library is loaded the same way.

## The AniExplorer add-on

| Aspect | How it is kept apart |
| --- | --- |
| Code | `app/addons/aniexplorer/` only; `main.py` includes its router when `ANIEXPLORER_ENABLED` is on (the default) |
| Data | its own model file, `id_weights.pkl`; no use of the workbench's database collections |
| Loading | the model is read on the first AniExplorer request; its requests load no training libraries |
| Configuration | `MAL_CLIENT_ID`, used by nothing else |
| Removal | set `ANIEXPLORER_ENABLED=0`, or delete the folder and its two lines in `main.py` |

It still shares the process, so it shares its memory and the per-address rate limit. `tests/test_isolation.py` checks
both directions. The web app for it is in [its own repository](https://github.com/ro-rok/AniExplorer).

## Frontend

| Folder | Contents |
| --- | --- |
| `src/site/` | homepage |
| `src/workbench/` | the workbench screens, layout and motion |
| `src/app/` | logic and parts the screens share: upload, step editor, assistant chat |
| `src/cases/` | case study pages and the bundled copy of the recorded benchmark |
| `src/api/`, `src/state/`, `src/data/`, `src/ui/` | server contract and client, stores, formatting, small components |

## Names kept from before the rename

The product was called AutomatedML AI. These keep the old name on purpose, because changing them would break something:

| Name | Why it stays |
| --- | --- |
| Folders `automl-ai-frontend`, `automl-ai-backend` | Vercel and Render are configured with these paths |
| Database `automl_ai` (default of `MONGODB_DB`) | existing sessions would be orphaned |
| Recipe file format `automatedml-recipe` | recipes already exported would stop importing |
| Browser storage keys `automl-*`, IndexedDB `automatedml` | visitors would lose their session and settings |
| Server address `automl-ai.onrender.com` | the live frontend is built against it |

## Recipe and fitted pipeline

A **recipe** is intent: target, positive class, split, ordered steps. It is small, safe to export and stored with the
session. A **fitted pipeline** is what a training run learned from that recipe: fill values, categories, scaler
parameters and the model. It exists only in memory and belongs to one session. Saving a different recipe or target
removes the session's models.

A step may carry `before_split: true`, meaning it runs on the whole table, test rows included. It exists to describe
a mistake: the engine refuses to train or save such a recipe (`LEAKAGE_*`), the screen draws it ahead of the split,
and **Apply the correction** removes the mark and moves balancing last. The field is left out of the JSON when false,
so earlier recipes and their hashes are unchanged.

## Case studies

`experiments/stroke_case_study.py` writes one versioned benchmark file; the backend serves it and the frontend bundles
an identical copy, so the page needs no server to show recorded figures. A test keeps the two the same. The faulty
order is implemented in `case_studies/stroke/experiment.py`, outside the engine, and keeps no model. To add a case
study: a folder with data, recipes and a benchmark, an entry in `case_studies.CATALOG`, and a page under `src/cases/`.

## A training run

1. The recipe is validated against the table; blockers are returned with the step that causes them.
2. Rows without a target are set aside; the rest are split, stratified, with the recipe's seed.
3. Each step is fitted on training rows and applied to both parts in order. Balancing, if present, is last and changes
   training rows only.
4. Each model is fitted, then scored by sending the raw test rows through the same `score` call a new file uses.
5. Models are kept for 45 minutes (limits below); metrics are saved with the session.

## State and lifetime

| Data | Where | Lifetime |
| --- | --- | --- |
| Uploaded file (gzip), recipe, last metrics, token hash | MongoDB | 7 days, extendable; deleted by "clear" |
| Parsed tables | memory, at most 20 sessions or 80 MB | until evicted or restart |
| Fitted models and their test rows | memory, 45 min, 8 per session, 24 and 60 MB overall | until expiry, eviction, change or restart |
| Training jobs | memory | 1 hour; lost on restart |
| Session id and token, job id | browser localStorage | until the session is cleared |

A restart keeps sessions (if the file fitted in one database document) and forgets models and jobs; the app says to
train again.

## Decisions

| Decision | Reason | Cost |
| --- | --- | --- |
| Store the raw file and recompute | The evaluation can never start from an already prepared table | Recompute on restore |
| Models in memory only | No loading of serialised objects, no model storage to secure | Lost on restart |
| Sequential steps, no graph | Covers the supported preparation; easy to check order | No branching |
| Server computes every preview | One implementation of the transformations | A request per preview |
| Single process | Models and jobs are process state | No horizontal scaling |
