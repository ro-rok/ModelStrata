"""Limits that protect a small shared instance."""
import io
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import openpyxl
import pytest
import pandas as pd

from app import config, sessions, store
from app.utils.rate_limiter import RateLimiter, rate_limiter


@pytest.mark.skipif(not config.ANIEXPLORER_ENABLED, reason="uses an AniExplorer route")
def test_refused_callers_cannot_grow_the_rate_limit_table(client, monkeypatch):
    # A small allowance, so that refills during a slow run cannot change the outcome.
    monkeypatch.setattr(config, "RATE_LIMIT_OTHER_PER_IP", 5)
    codes = [client.get("/aniexplorer/", params={"session_id": f"made-up-{i}"}).status_code for i in range(60)]
    assert codes.count(429) >= 30
    assert len(rate_limiter._buckets) <= 1 + codes.count(200)  # the address plus one per allowed request


def test_rate_limit_table_has_a_ceiling(monkeypatch):
    monkeypatch.setattr(RateLimiter, "MAX_BUCKETS", 10)
    limiter = RateLimiter()
    for i in range(50):
        limiter.check_rate_limit(f"caller-{i}", "other", 5, 60)
    assert len(limiter._buckets) == 10


def _chunks(total: int):
    for _ in range(total // 4096 + 1):
        yield b" " * 4096


def test_chunked_body_is_limited_and_carries_cors_headers(client):
    response = client.post("/aniexplorer/discover", content=_chunks(1024 * 1024),
                           headers={"Content-Type": "application/json", "Origin": config.ALLOWED_ORIGINS[0]})
    assert response.status_code == 413
    assert response.headers["access-control-allow-origin"] == config.ALLOWED_ORIGINS[0]


@pytest.mark.skipif(not config.ANIEXPLORER_ENABLED, reason="uses an AniExplorer route")
def test_small_chunked_body_still_reaches_the_route(client):
    response = client.post("/aniexplorer/find_similar", content=iter([b'{"anime_name":"abc",', b'"media_type":"tv"}']),
                           headers={"Content-Type": "application/json"})
    assert response.status_code == 503  # parsed, then refused only because no client id is set


def test_workbook_is_refused_by_unpacked_size(client, monkeypatch):
    book = openpyxl.Workbook()
    book.active.append(["a", "b"])
    for _ in range(200):
        book.active.append(["x" * 100, "y" * 100])
    data = io.BytesIO()
    book.save(data)
    files = {"file": ("big.xlsx", data.getvalue(), "application/octet-stream")}
    assert client.post("/upload/file", files=files).status_code == 200
    monkeypatch.setattr(config, "MAX_XLSX_UNPACKED_BYTES", 2_000)
    response = client.post("/upload/file", files=files)
    assert response.status_code == 413 and response.json()["detail"]["error"] == "FILE_TOO_LARGE"


def test_uploads_are_processed_one_at_a_time(client, monkeypatch):
    running, most = [0], [0]
    lock = threading.Lock()
    create = sessions.create

    def watched(contents, filename):
        with lock:
            running[0] += 1
            most[0] = max(most[0], running[0])
        time.sleep(0.05)
        try:
            return create(contents, filename)
        finally:
            with lock:
                running[0] -= 1

    monkeypatch.setattr(sessions, "create", watched)
    files = {"file": ("a.csv", b"a,y\n1,0\n2,1\n", "text/csv")}
    with ThreadPoolExecutor(5) as pool:
        codes = list(pool.map(lambda _: client.post("/upload/file", files=files).status_code, range(5)))
    assert codes == [200] * 5
    assert most[0] == config.MAX_CONCURRENT_PARSES == 1


def test_table_cache_counts_the_text_it_holds():
    frame = pd.DataFrame({"t": [f"value-{i:032d}" for i in range(2000)]})
    session = store.Session("id", "hash", "t.csv", frame, [], None, 0, None)
    assert session.size > 2000 * 38  # at least the characters, not 8 bytes a row
