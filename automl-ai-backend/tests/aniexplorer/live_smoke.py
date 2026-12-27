"""
Bounded, read-only smoke test against the real MyAnimeList API. Not collected by pytest.

    python -m tests.aniexplorer.live_smoke [path/to/.env]

Prints statuses, counts and latencies. It never prints the client id.
"""
import json
import os
import sys
import time

from dotenv import dotenv_values

if len(sys.argv) > 1:
    os.environ["MAL_CLIENT_ID"] = dotenv_values(sys.argv[1]).get("MAL_CLIENT_ID") or ""
if not os.environ.get("MAL_CLIENT_ID"):
    sys.exit("MAL_CLIENT_ID is not set; live smoke test not run.")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.addons.aniexplorer import routes as aniexplorer  # noqa: E402

app = FastAPI()
app.include_router(aniexplorer.router, prefix="/aniexplorer")
report = {"kind": "LIVE MyAnimeList API", "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "steps": []}


def step(name, method, path, **kwargs):
    start = time.perf_counter()
    response = client.request(method, "/aniexplorer" + path, **kwargs)
    ms = round((time.perf_counter() - start) * 1000, 1)
    entry = {"step": name, "status": response.status_code, "ms": ms}
    if "server-timing" in response.headers:
        entry["server_timing"] = response.headers["server-timing"]
    report["steps"].append(entry)
    return entry, response.json()


with TestClient(app) as client:
    started = time.perf_counter()
    while True:
        body = client.get("/aniexplorer/status").json()
        if body["catalog"]["state"] != "loading" or time.perf_counter() - started > 90:
            break
        time.sleep(0.5)
    report["catalog_build_seconds"] = round(time.perf_counter() - started, 2)
    report["catalog"] = body["catalog"]
    report["model"] = body["model"]

    picks = {}
    for query in ["Steins;Gate", "Cowboy Bebop", "Tiger & Bunny", "Fate/Zero", "Re:Zero", "K-On!", "Frieren"]:
        entry, data = step(f"search {query!r}", "GET", "/search", params={"q": query})
        rows = data.get("results", [])
        entry["results"] = len(rows)
        entry["first"] = rows[0]["anime"]["title"] if rows else None
        entry["first_in_model"] = rows[0]["in_model"] if rows else None
        if rows and rows[0]["in_model"]:
            picks[query] = rows[0]["anime"]["id"]

    entry, data = step("legacy find_similar Steins;Gate tv", "POST", "/find_similar",
                       json={"anime_name": "Steins;Gate", "media_type": "tv"})
    if entry["status"] == 200:
        entry["searched"] = data["anime_searched"]["anime_details"]["title"]
        entry["top5"] = [[r["anime_details"]["title"], round(r["similarity"], 4)] for r in data["similar_animes"][:5]]

    a, b = picks.get("Steins;Gate"), picks.get("Cowboy Bebop")
    if a and b:
        entry, data = step("similar (metadata cached)", "GET", f"/similar/{a}")
        entry["results"] = len(data.get("results", []))
        entry, data = step("fusion Steins;Gate + Cowboy Bebop", "POST", "/fusion",
                           json={"picks": [{"anime_id": a, "weight": 1}, {"anime_id": b, "weight": 1}]})
        entry["top5"] = [r["anime"]["title"] for r in data.get("results", [])[:5]]
        for strategy in ("average", "minimum"):
            entry, data = step(f"together {strategy}", "POST", "/together",
                               json={"first": [a], "second": [b], "strategy": strategy})
            entry["profile_similarity"] = round(data.get("profile_similarity", 0), 4)
            entry["top3"] = [r["anime"]["title"] for r in data.get("results", [])[:3]]
        entry, data = step("neighbors", "GET", f"/neighbors/{a}", params={"k": 6})
        entry["titles"] = [r["anime"]["title"] for r in data.get("neighbors", [])]
        entry, data = step("discover, empty history", "POST", "/discover", json={"seed": 7})
        entry["card"] = (data.get("card") or {}).get("anime", {}).get("title")

    entry, data = step("title not in model / unknown id", "GET", "/similar/9999999")
    entry["detail"] = data.get("detail")
    entry, data = step("query too short", "GET", "/search", params={"q": "K"})
    entry["detail"] = data.get("detail")
    entry, data = step("nonsense title", "GET", "/search", params={"q": "zzqxv nothing matches this"})
    entry["results"] = len(data.get("results", []))
    report["mal_requests_made"] = aniexplorer.get_service().mal.calls

print(json.dumps(report, indent=2, ensure_ascii=False))
