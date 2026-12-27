"""
Local benchmarks. Not collected by pytest. These are measurements on one machine, not production latency.

    python -m tests.aniexplorer.benchmark                      offline: matrix, ranking, memory
    python -m tests.aniexplorer.benchmark --live path/to/.env  adds a few real MyAnimeList requests

The live part compares the request path of the original router (read from git, commit BASE) with
the current one. It never prints the client id.
"""
import argparse
import json
import os
import pickle
import platform
import statistics
import subprocess
import sys
import time
import tracemalloc
import types
from pathlib import Path

import numpy as np

from app.addons.aniexplorer import feedback, graph, ranking
from app.addons.aniexplorer.engine import RecommendationEngine, top_indices
from app.addons.aniexplorer.service import WEIGHTS_PATH, WEIGHTS_SHA256

BASE = "bf3eaf7"
CATALOG_SIZE = 2082  # size of the live catalog measured in the smoke test
QUERIES = 200


def summarise(samples_ms):
    ordered = sorted(samples_ms)
    return {"n": len(ordered), "p50_ms": round(statistics.median(ordered), 3),
            "p95_ms": round(ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))], 3),
            "max_ms": round(ordered[-1], 3)}


def timed(function, arguments):
    function(arguments[0])  # warm-up, not counted
    samples = []
    for argument in arguments:
        start = time.perf_counter()
        function(argument)
        samples.append((time.perf_counter() - start) * 1000)
    return summarise(samples)


def peak_bytes(function, argument):
    tracemalloc.start()
    function(argument)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return peak


def offline():
    loads = []
    for _ in range(15):
        start = time.perf_counter()
        engine = RecommendationEngine.from_trusted_pickle(WEIGHTS_PATH, WEIGHTS_SHA256)
        loads.append((time.perf_counter() - start) * 1000)

    weights = pickle.loads(WEIGHTS_PATH.read_bytes())  # the repository artifact, hash checked above
    ids = list(weights.keys())
    rng = np.random.default_rng(0)
    queries = [int(i) for i in rng.choice(ids, QUERIES, replace=False)]
    everything = engine.candidate_set(ids)
    catalog = engine.candidate_set([int(i) for i in rng.choice(ids, CATALOG_SIZE, replace=False)])

    def original(anime_id):  # the ranking lines of the original handler, unchanged
        matrix = np.array(list(weights.values()))
        dists = np.dot(matrix, weights[anime_id])
        return [ids[i] for i in np.argsort(dists)[-11:][::-1]]

    def current(anime_id, candidates=everything):
        scores = candidates.matrix @ engine.vectors([anime_id])[0]
        mask = candidates.mask_excluding([anime_id])
        return candidates.ids[top_indices(scores, candidates.ids, mask, 10)]

    same = sum([original(q)[1:] for q in queries][i] == [int(x) for x in current(q)] for i, q in enumerate(queries))

    groups = [[int(i) for i in rng.choice(catalog.ids, 5, replace=False)] for _ in range(QUERIES)]
    long_history = [int(i) for i in rng.choice(catalog.ids, 300, replace=False)]
    return {
        "machine": {"platform": platform.platform(), "processor": platform.machine(),
                    "python": platform.python_version(), "numpy": np.__version__},
        "matrix_initialisation": {
            "description": "read file, check SHA-256, unpickle, validate (once per process)",
            **summarise(loads), "matrix_bytes": int(engine.matrix.nbytes), "file_bytes": WEIGHTS_PATH.stat().st_size},
        "same_workload_all_17560_titles_top10": {
            "identical_top10_results": f"{same}/{QUERIES}",
            "original": {**timed(original, queries), "peak_alloc_bytes": peak_bytes(original, queries[0])},
            "current": {**timed(current, queries), "peak_alloc_bytes": peak_bytes(current, queries[0])}},
        "current_on_catalog_sized_candidate_set": {
            "candidates": CATALOG_SIZE,
            "note": "not comparable with the original, which ranked every title",
            "similar_top12": timed(lambda q: current(q, catalog), queries),
            "fusion_5_picks": timed(lambda g: ranking.blend(engine, catalog, [(i, 1.0) for i in g], 12), groups),
            "together_2x2": timed(lambda g: ranking.together(engine, catalog, g[:2], g[2:4], 12), groups),
            "neighbours_k6": timed(lambda q: graph.neighbours(engine, catalog, q, 6), queries),
            "deck_empty_history": timed(lambda s: feedback.next_card(engine, catalog, [], [], [], s), list(range(100))),
            "deck_300_entries": timed(lambda s: feedback.next_card(
                engine, catalog, long_history[:100], long_history[100:200], long_history[200:], s), list(range(100)))},
    }


def live(env_path):
    """Total request time for the same title through the original and the current router."""
    from dotenv import dotenv_values

    os.environ["MAL_CLIENT_ID"] = dotenv_values(env_path).get("MAL_CLIENT_ID") or ""
    if not os.environ["MAL_CLIENT_ID"]:
        sys.exit("MAL_CLIENT_ID is not set; live benchmark not run.")
    import httpx
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    sent = []
    send = httpx.AsyncClient.send

    async def counting(client, request, *args, **kwargs):
        sent.append(request.url.host)
        return await send(client, request, *args, **kwargs)

    httpx.AsyncClient.send = counting

    source = subprocess.check_output(["git", "show", f"{BASE}:automl-ai-backend/app/routes/aniexplorer.py"], text=True)
    old = types.ModuleType("original_router")
    old.__file__ = str(Path("app/routes/aniexplorer.py").resolve())
    exec(compile(source, "original_router", "exec"), old.__dict__)  # our own committed file

    from app.addons.aniexplorer import routes as new

    body = {"anime_name": "Steins;Gate", "media_type": "tv"}

    def request(client, method, path, **kwargs):
        before = len(sent)
        start = time.perf_counter()
        response = client.request(method, "/aniexplorer" + path, **kwargs)
        return {"status": response.status_code, "total_ms": round((time.perf_counter() - start) * 1000, 1),
                "mal_requests": len(sent) - before, "server_timing": response.headers.get("server-timing")}

    result = {"kind": "LIVE MyAnimeList, local server process", "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    for label, module in (("original", old), ("current", new)):
        app = FastAPI()
        app.include_router(module.router, prefix="/aniexplorer")
        with TestClient(app) as client:
            runs = {}
            if label == "current":
                start, before = time.perf_counter(), len(sent)
                while client.get("/aniexplorer/status").json()["catalog"]["state"] == "loading":
                    time.sleep(0.25)
                    if time.perf_counter() - start > 90:
                        break
                runs["catalog_build_once"] = {"seconds": round(time.perf_counter() - start, 2), "mal_requests": len(sent) - before}
            runs["find_similar"] = [request(client, "POST", "/find_similar", json=body) for _ in range(3)]
            if label == "current":
                runs["search_uncached_then_cached"] = [request(client, "GET", "/search", params={"q": "Cowboy Bebop"}) for _ in range(2)]
                warm = {}
                calls = {
                    "similar": ("GET", "/similar/9253", {}),
                    "fusion": ("POST", "/fusion", {"json": {"picks": [{"anime_id": 9253, "weight": 1}, {"anime_id": 1, "weight": 1}]}}),
                    "together": ("POST", "/together", {"json": {"first": [9253], "second": [1]}}),
                    "neighbors": ("GET", "/neighbors/9253", {}),
                    "discover": ("POST", "/discover", {"json": {"liked": [9253], "disliked": [1], "skipped": [], "seed": 1}}),
                }
                for name, (method, path, kwargs) in calls.items():
                    rows = [request(client, method, path, **kwargs) for _ in range(25)]
                    warm[name] = {**summarise([r["total_ms"] for r in rows]), "statuses": sorted({r["status"] for r in rows}),
                                  "mal_requests": sum(r["mal_requests"] for r in rows)}
                runs["warm_requests"] = warm
            result[label] = runs
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", metavar="ENV_FILE")
    args = parser.parse_args()
    print(json.dumps(live(args.live) if args.live else offline(), indent=2))
