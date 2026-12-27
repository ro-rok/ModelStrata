"""
The two applications share a server and nothing else: each can be served without loading the other.
Every case runs in a fresh process, because what matters is what a process has imported.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from app import config

ROOT = Path(__file__).resolve().parents[1]

PRELUDE = """
import json, sys
import mongomock, pymongo
pymongo.MongoClient = mongomock.MongoClient
from fastapi.testclient import TestClient
from app.main import app
HEAVY = ("sklearn", "xgboost", "lightgbm", "imblearn", "scipy", "reportlab")
def loaded():
    return [name for name in HEAVY if name in sys.modules]
"""


def run(script: str, **settings) -> dict:
    env = dict(os.environ, MONGODB_URI="mongodb://localhost:27017/test", MONGODB_DB="isolation_test",
               GROQ_API_KEY="", MAL_CLIENT_ID="", PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1", **settings)
    done = subprocess.run([sys.executable, "-c", PRELUDE + script], env=env, cwd=ROOT,
                          capture_output=True, text=True, timeout=180)
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


@pytest.mark.skipif(not config.ANIEXPLORER_ENABLED, reason="uses an AniExplorer route")
def test_aniexplorer_requests_load_no_ml_libraries():
    out = run("""
with TestClient(app) as c:
    status = c.get('/aniexplorer/status').json()
print(json.dumps({"ready": status["model"]["ready"], "loaded": loaded()}))
""")
    assert out == {"ready": True, "loaded": []}


def test_workbench_requests_do_not_read_the_recommendation_model():
    out = run("""
from app.addons.aniexplorer import routes
with TestClient(app) as c:
    up = c.post('/upload/file', files={'file': ('t.csv', 'a,y\\n1,0\\n2,1\\n3,0\\n4,1\\n5,0\\n6,1\\n', 'text/csv')})
    state = c.get('/session/state', params={'session_id': up.json()['session_id']},
                  headers={'X-Session-Token': up.json()['session_token']})
print(json.dumps({"upload": up.status_code, "state": state.status_code, "model_read": routes._service is not None}))
""")
    assert out == {"upload": 200, "state": 200, "model_read": False}


def test_the_workbench_runs_without_the_addon():
    out = run("""
with TestClient(app) as c:
    paths = c.get('/openapi.json').json()['paths']
    codes = [c.get('/ping').status_code, c.get('/aniexplorer/status').status_code]
print(json.dumps({"codes": codes, "addon_paths": [p for p in paths if p.startswith('/aniexplorer')],
                  "upload": '/upload/file' in paths,
                  "addon_imported": any(m.startswith('app.addons.aniexplorer') for m in sys.modules)}))
""", ANIEXPLORER_ENABLED="0")
    assert out == {"codes": [200, 404], "addon_paths": [], "upload": True, "addon_imported": False}
