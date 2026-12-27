# ModelStrata: backend

FastAPI service for upload, recipes, training, prediction and export. Python 3.11.

```bash
python3.11 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
```

```bash
.venv/bin/python -m scripts.dev_memory --port 8000 --origin http://localhost:5173
```

The command above needs no database (in memory, lost on exit). For a real one, copy `.env.example` to `.env` and run
`.venv/bin/uvicorn app.main:app --reload`. Use a development database, never production.

| Command | What it does |
| --- | --- |
| `.venv/bin/python -m pytest` | Tests, on an in-memory database and a mocked assistant provider |
| `.venv/bin/python -m experiments.stroke_evaluation` | Earlier against corrected evaluation |
| `.venv/bin/python -m experiments.homepage_sample` | Regenerates the figures shown on the homepage |
| `.venv/bin/python -m scripts.measure_resources` | Local time and memory figures |
| `python3 scripts/scan_secrets.py` | Looks for secrets in tracked files and history |

```text
app/
  main.py        app, limits, error handling
  config.py      settings and limits
  sessions.py    session creation and the access check
  store.py       in-memory sessions and fitted models
  ml/            recipe, engine, training, pipeline, inference, inspection
  routes/        one file per API area
  utils/         database, CSV safety, PDF, assistant, logging, rate limit
  addons/        AniExplorer, a separate product (ANIEXPLORER_ENABLED=0 leaves it out)
```

Run one server process: fitted models and training jobs live in that process. See
[API contracts](../docs/API-CONTRACTS.md), [architecture](../docs/ARCHITECTURE.md) and
[deployment](../docs/DEPLOYMENT-GUIDE.md).
