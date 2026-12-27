"""
Fixtures for the AniExplorer tests. MyAnimeList is mocked here (httpx.MockTransport): nothing in
this test suite touches the network. See live_smoke.py for the separate live check.
"""
import os
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

os.environ["MAL_CLIENT_ID"] = ""  # set before import: a developer's .env must not leak into tests

from app.addons.aniexplorer.engine import RecommendationEngine  # noqa: E402
from app.addons.aniexplorer.mal import MalClient  # noqa: E402
from app.addons.aniexplorer.service import WEIGHTS_PATH, WEIGHTS_SHA256, Service  # noqa: E402
from app.addons.aniexplorer import routes as aniexplorer  # noqa: E402

FAKE_KEY = "test-client-id-not-a-secret"


def unit(vectors):
    vectors = np.asarray(vectors, dtype=np.float64)
    return (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype(np.float32)


def node(anime_id, **changes):
    entry = {
        "id": anime_id, "title": f"Title {anime_id}", "media_type": "tv", "nsfw": "white", "rating": "pg_13",
        "main_picture": {"medium": f"https://example.invalid/{anime_id}.jpg"},
        "genres": [{"id": 1, "name": "Action"}], "popularity": anime_id,
    }
    entry.update(changes)
    return {key: value for key, value in entry.items() if value is not None}


class FakeMal:
    """A stand-in for api.myanimelist.net with switches for failures."""

    def __init__(self, nodes):
        self.nodes = {n["id"]: n for n in nodes}
        self.requests = []
        self.fail = {}  # path fragment -> status code or "timeout"

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path.removeprefix("/v2")
        for fragment, failure in self.fail.items():
            if fragment in str(request.url):
                if failure == "timeout":
                    raise httpx.ReadTimeout("slow", request=request)
                return httpx.Response(failure, json={"error": "x"})
        params = request.url.params
        if path == "/anime/ranking":
            ordered = sorted(self.nodes.values(), key=lambda n: n.get("popularity", 0))
            offset, limit = int(params["offset"]), int(params["limit"])
            return httpx.Response(200, json={"data": [{"node": n} for n in ordered[offset:offset + limit]]})
        if path == "/anime":
            q = params["q"].lower()
            return httpx.Response(200, json={"data": [{"node": n} for n in self.nodes.values()
                                                      if q in n.get("title", "").lower()][:int(params["limit"])]})
        found = self.nodes.get(int(path.rsplit("/", 1)[1]))
        return httpx.Response(200, json=found) if found else httpx.Response(404, json={})

    def client(self, key=FAKE_KEY):
        return MalClient(key, transport=httpx.MockTransport(self.handler), retry_delay=0)


@pytest.fixture
def engine():
    """60 titles with random directions, ids 1..60, reproducible."""
    return RecommendationEngine(list(range(1, 61)), unit(np.random.default_rng(3).normal(size=(60, 8))))


@pytest.fixture
def candidates(engine):
    return engine.candidate_set(range(1, 61))


@pytest.fixture
def fake_mal():
    return FakeMal([node(i) for i in range(1, 61)])


@pytest.fixture
def make_client():
    previous = aniexplorer.get_service()
    opened = []

    def build(engine, mal_client, pages=1):
        service = Service(engine, mal_client, pages=pages)
        aniexplorer.set_service(service)
        app = FastAPI()
        app.include_router(aniexplorer.router, prefix="/aniexplorer")
        client = TestClient(app)
        client.__enter__()
        opened.append(client)
        client.service = service
        return client

    yield build
    for client in opened:
        client.__exit__(None, None, None)
    aniexplorer.set_service(previous)


@pytest.fixture
def client(make_client, engine, fake_mal):
    return make_client(engine, fake_mal.client())


@pytest.fixture(scope="session")
def real_engine():
    if not Path(WEIGHTS_PATH).exists():
        pytest.skip("embedding artifact not present")
    return RecommendationEngine.from_trusted_pickle(WEIGHTS_PATH, WEIGHTS_SHA256)
