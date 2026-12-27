"""
The whole backend must start with AniExplorer in it, with and without the MyAnimeList client id.
Run in a subprocess so the dummy settings cannot leak into other tests. MongoDB is mocked.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

SCRIPT = """
import mongomock, pymongo
pymongo.MongoClient = mongomock.MongoClient
from fastapi.testclient import TestClient
from app.main import app
with TestClient(app) as c:
    assert c.get('/ping').status_code == 200
    assert c.get('/aniexplorer/').status_code == 200
    assert c.get('/aniexplorer/status').json()['model']['titles'] == 17560
    assert c.get('/aniexplorer/search', params={'q': 'Naruto'}).status_code == 503
    routes = c.get('/openapi.json').json()['paths']
    assert '/aniexplorer/find_similar' in routes and '/upload/file' in routes
print('started')
"""


@pytest.mark.parametrize("extra", [{}, {"MAL_CLIENT_ID": ""}])
def test_backend_starts_without_mal_configuration(extra, tmp_path):
    pytest.importorskip("mongomock")
    env = {k: v for k, v in os.environ.items() if k != "MAL_CLIENT_ID"}
    env.update(MONGODB_URI="mongodb://localhost:27017/test", MONGODB_DB="aniexplorer_test",
               GROQ_API_KEY="dummy-for-startup-test", PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1", **extra)
    env.setdefault("MAL_CLIENT_ID", "")
    done = subprocess.run([sys.executable, "-c", SCRIPT], cwd=tmp_path, env=env,
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
