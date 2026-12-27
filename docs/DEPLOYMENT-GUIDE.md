# Deployment guide

The web app is on Vercel (<https://modelstrata.vercel.app/>) and the API on Render
(`https://automl-ai.onrender.com`). Both run the code on `main`.

## Before releasing

1. **A push to `main` is expected to redeploy both.** Treat it as a release.
2. Release the frontend and backend together: the new API does not work with the old frontend, or the reverse.
3. Read [known limitations](KNOWN-LIMITATIONS.md) on memory: a 512 MB instance is not shown to be safe.
4. Open sessions stop working; users upload again.
5. The case study page shows its recorded figures without the API. Opening its pipelines, running the audit and the
   live run need the new API.
6. `.github/workflows/deploy-backend.yml` reads two repository secrets, `RENDER_SERVICE_ID_BACKEND` and
   `RENDER_API_KEY`, that do not exist. Its last run sent empty values and still reported success, so it deploys nothing.
   Check in Render that automatic deploys are on, then either add the secrets or delete the workflow.

## Settings

| Backend variable | Needed | Note |
| --- | --- | --- |
| `MONGODB_URI` | yes | the server will not start without it |
| `MONGODB_DB` | recommended | |
| `FRONTEND_URLS` | yes | allowed origins, comma separated, without a trailing slash |
| `GROQ_API_KEY`, `GROQ_MODEL` | no | assistant |
| `ANIEXPLORER_ENABLED` | no | on unless set to `0` |
| `MAL_CLIENT_ID` | no | AniExplorer only; without it those routes answer 503 |
| `LIVE_RUN_TIMEOUT` | no | seconds for the case study's live run, 75 unless set |
| `MAX_TRAIN_ROWS`, `MAX_SVM_ROWS`, `MAX_MODEL_TOTAL_BYTES`, `MAX_CACHED_DATA_BYTES` | tune | memory |

`FRONTEND_URLS` should hold `https://modelstrata.vercel.app`, and `https://aniexplorer.vercel.app` for AniExplorer.

| Frontend variable (build time) | Value |
| --- | --- |
| `VITE_API_BASE_URL` for ModelStrata | the API address |
| `VITE_API_BASE_URL` for AniExplorer | the API address followed by `/aniexplorer` |

Run **one** backend process (`uvicorn app.main:app --host 0.0.0.0 --port $PORT`, no `--workers`), Python 3.11, installing
`requirements.txt`.

## Try it first

Deploy the branch to a separate preview service with a separate database. There, check: upload; train all eight on
`heart.csv`; predict the held-out rows; memory in the host's metrics while training `scripts/data/neo_v2.csv`; a restart,
after which the app should ask to train again; the assistant, if configured; whether rate limits hit different users
separately.

## Roll back

Revert the merge and redeploy both. The new code writes to `sessions`, `datasets` and `training_results`; records made
by the new version are not readable by the old one and expire on their own.
