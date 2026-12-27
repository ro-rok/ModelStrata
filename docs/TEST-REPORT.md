# Test report

Run on 27 December 2026, macOS arm64, Python 3.11.18, Node 22.23.5, on the code of this release.

| Suite | Command | Result |
| --- | --- | --- |
| Backend | `python -m pytest` | 308 passed |
| Backend with the add-on off | `ANIEXPLORER_ENABLED=0 python -m pytest --ignore=tests/aniexplorer` | 191 passed, 4 skipped (they call AniExplorer routes) |
| Python lint | `ruff check --select F,E9 app tests scripts` | no problems |
| Frontend units | `npm test` | 53 passed |
| Type check | `npx tsc -b` | no errors |
| Lint | `npm run lint` | no problems |
| Production build | `npm run build` | built; Vite warns that the three.js chunk is over 500 kB |
| Browser flows | `npm run e2e` | 3 passed (Chromium) |

Extra browser checks of this design, at desktop and phone sizes, passed 21 of 21 screen checks at each size and 22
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
| AniExplorer API and ranking | `aniexplorer/` |
| API client, store, screens | `automl-ai-frontend/src/test/` |
| Upload to prediction, export, delete; invalid pipelines and files; narrow screens and both themes | `automl-ai-frontend/e2e/flows.spec.ts` |

## Not verified

- Behaviour on Render or Vercel, including memory and speed on their hardware.
- Safari, Firefox and real phones. Screen readers. No full accessibility audit was run.
- A real assistant answer.
- A real MongoDB since the latest backend changes.
