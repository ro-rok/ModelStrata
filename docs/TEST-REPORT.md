# Test report

Run on 27 December 2026, macOS arm64, Python 3.11.18, Node 22.23.5, on the code with the case study.
Before it was added the same machine gave 308 backend, 53 frontend and 3 browser tests.

| Suite | Command | Result |
| --- | --- | --- |
| Backend | `python -m pytest` | 333 passed |
| Backend with the add-on off | `ANIEXPLORER_ENABLED=0 python -m pytest --ignore=tests/aniexplorer` | 216 passed, 4 skipped (they call AniExplorer routes) |
| Python lint | `ruff check --select F,E9 app tests scripts` | no problems |
| Frontend units | `npm test` | 63 passed |
| Type check | `npx tsc -b` | no errors |
| Lint | `npm run lint` | no problems |
| Production build | `npm run build` | built; Vite warns that the three.js chunk is over 500 kB |
| Browser flows | `npm run e2e` | 4 passed (Chromium) |
| Recorded benchmark | `python -m experiments.stroke_case_study --check` | the reference run matches |

Before the case study, extra browser checks of this design, at desktop and phone sizes, passed 21 of 21 screen checks at each size and 22
motion checks. Their scripts are in the release archive, not in this repository.

## What is mocked and what is real

| Dependency | In the tests | Verified against the real thing |
| --- | --- | --- |
| MongoDB | mongomock | not since the latest backend changes |
| Groq | replaced by a fake | never called |
| MyAnimeList | replaced by a fake | not called by these tests |
| Render, Vercel | not used | deployed on 27 December 2026; only loading and read-only requests were checked there |
| Models, pandas, scikit-learn | real | yes |

## Coverage

| Behaviour | Where |
| --- | --- |
| Fitting on training rows only; test rows cannot change parameters; no synthetic rows in evaluation | `test_pipeline_core.py` |
| ROC-AUC from scores, positive class, seeds, step order, valid and invalid combinations, scoring never fits or resamples | `test_pipeline_core.py` |
| Each classifier trains and predicts; missing, extra, reordered columns; wrong types; unseen categories; bad and oversized CSV; row identifiers; CSV safety | `test_pipeline_core.py`, `test_prediction_api.py` |
| Model expiry, invalidation, eviction, restart, cross-session refusal, deletion | `test_prediction_api.py` |
| Recipe round trip, bad versions and parameters, target change, removed routes, old sessions, rate limit | `test_recipes_api.py` |
| Assistant privacy and failure | `test_assistant.py` |
| Size, rate and memory limits | `test_resource_limits.py` |
| AniExplorer and the workbench load without each other | `test_isolation.py` |
| Homepage engine against server preparation | `parity/` |
| Homepage figures match a real run | `test_homepage_figures.py` |
| Pipeline order, leakage audit, training-only fitting, untouched holdout, recipe round trip, case study API, no training on reading | `test_case_study.py` |
| AniExplorer API and ranking | `aniexplorer/` |
| API client, store, screens | `automl-ai-frontend/src/test/` |
| Case study page, audit, correction and figures | `src/test/cases.test.tsx`, `e2e/case-study.spec.ts` |
| Upload to prediction, export, delete; invalid pipelines and files; narrow screens and both themes | `automl-ai-frontend/e2e/flows.spec.ts` |

## Not verified

- Behaviour on Render or Vercel, including memory and speed on their hardware.
- Safari, Firefox and real phones. Screen readers. No full accessibility audit was run.
- A real assistant answer.
- The case study's live run on Render.
- A real MongoDB since the latest backend changes.
