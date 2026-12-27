"""HTTP behaviour against a mocked MyAnimeList."""
import asyncio

import pytest

from app.addons.aniexplorer.catalog import Catalog, CatalogUnavailable
from app.addons.aniexplorer.mal import MalClient
from app.addons.aniexplorer.policy import rejection_reason

from .conftest import FAKE_KEY, FakeMal, node

BASE = "/aniexplorer"


def build(engine, make_client, nodes, **kwargs):
    fake = FakeMal(nodes)
    return fake, make_client(engine, fake.client(), **kwargs)


def test_root_and_status(client):
    assert client.get(f"{BASE}/").json() == {"message": "AniExplorer service alive"}
    assert client.head(f"{BASE}/").status_code == 200
    client.get(f"{BASE}/similar/1")
    status = client.get(f"{BASE}/status").json()
    assert status["model"] == {"ready": True, "titles": 60, "dimensions": 8}
    assert status["catalog"]["state"] == "ready" and status["catalog"]["size"] == 60


@pytest.mark.parametrize("query", ["Tiger & Bunny", "Re:Zero?#1", "K-On!! 100%", "Fate/stay night"])
def test_special_characters_reach_mal_unchanged(client, fake_mal, query):
    assert client.get(f"{BASE}/search", params={"q": query}).status_code == 200
    assert fake_mal.requests[-1].url.params["q"] == query


def test_long_and_short_queries(client, fake_mal):
    assert client.get(f"{BASE}/search", params={"q": "x" * 150}).status_code == 200
    assert len(fake_mal.requests[-1].url.params["q"]) == 64
    assert client.get(f"{BASE}/search", params={"q": " a "}).status_code == 422
    assert client.get(f"{BASE}/search", params={"q": "x" * 201}).status_code == 422


def test_key_is_only_sent_as_a_header(client, fake_mal):
    client.get(f"{BASE}/search", params={"q": "Title"})
    request = fake_mal.requests[-1]
    assert request.headers["X-MAL-CLIENT-ID"] == FAKE_KEY and FAKE_KEY not in str(request.url)


def test_search_and_catalog_are_cached(client, fake_mal):
    client.get(f"{BASE}/search", params={"q": "Title 1"})
    client.get(f"{BASE}/search", params={"q": "title 1"})
    assert len(fake_mal.requests) == 1
    client.get(f"{BASE}/similar/1")
    calls = len(fake_mal.requests)
    for anime_id in (2, 3, 4):
        assert client.get(f"{BASE}/similar/{anime_id}").status_code == 200
    assert len(fake_mal.requests) == calls  # no per-title detail calls


def test_only_eligible_titles_are_recommended(engine, make_client):
    nodes = [node(i) for i in range(1, 21)] + [
        node(21, rating="rx"), node(22, rating="r+"), node(23, nsfw="gray"), node(24, rating=None),
        node(25, nsfw=None), node(26, main_picture=None), node(27, genres=[{"name": "Hentai"}]),
        node(999),  # not in the model
    ]
    _, client = build(engine, make_client, nodes)
    body = client.get(f"{BASE}/similar/1", params={"limit": 30}).json()
    assert {r["anime"]["id"] for r in body["results"]} == set(range(2, 21))
    stats = client.get(f"{BASE}/status").json()["catalog"]["stats"]
    assert stats == {"ranked_entries": 28, "not_in_model": 1, "adult": 4, "unclassified": 2,
                     "incomplete_metadata": 1, "pages_requested": 1, "pages_failed": 0}


@pytest.mark.parametrize("entry, reason", [
    (node(1), None), (node(1, rating="r"), None), (node(1, rating=None), "unclassified"),
    (node(1, nsfw="black"), "adult"), (node(1, rating="r+"), "adult"),
])
def test_content_policy(entry, reason):
    assert rejection_reason(entry) == reason


def test_adult_titles_are_hidden_from_search_and_refused_by_id(engine, make_client):
    _, client = build(engine, make_client, [node(1), node(2, title="Title adult", rating="rx")])
    assert [r["anime"]["id"] for r in client.get(f"{BASE}/search", params={"q": "Title"}).json()["results"]] == [1]
    assert client.get(f"{BASE}/anime/2").status_code == 422


def test_title_absent_from_the_model(engine, make_client):
    _, client = build(engine, make_client, [node(1), node(500, title="Brand New Show")])
    found = client.get(f"{BASE}/search", params={"q": "Brand New"}).json()["results"]
    assert found[0]["in_model"] is False
    assert client.get(f"{BASE}/similar/500").status_code == 404
    response = client.post(f"{BASE}/find_similar", json={"anime_name": "Brand New", "media_type": "tv"})
    assert response.status_code == 404 and "500" in response.json()["detail"]


def test_legacy_endpoint_keeps_its_shape(client):
    body = client.post(f"{BASE}/find_similar", json={"anime_name": "Title 17", "media_type": "tv"}).json()
    assert body["anime_searched"]["anime_details"]["id"] == 17
    assert body["anime_searched"]["similarity"] == pytest.approx(1.0, abs=1e-5)
    assert len(body["similar_animes"]) == 10 and body["media_type_matched"] is True
    assert 17 not in [r["anime_details"]["id"] for r in body["similar_animes"]]


def test_legacy_endpoint_reports_a_media_type_fallback(client):
    body = client.post(f"{BASE}/find_similar", json={"anime_name": "Title 17", "media_type": "movie"}).json()
    assert body["media_type_matched"] is False and body["anime_searched"]["anime_details"]["id"] == 17


def test_failed_title_metadata_never_shows_another_anime(engine, make_client):
    fake, client = build(engine, make_client, [node(i) for i in range(1, 30)] + [node(40, popularity=900)])
    client.get(f"{BASE}/similar/1")           # catalog holds everything
    client.service.catalog._snapshot.items.pop(5)
    fake.fail["/anime/5?"] = 500
    response = client.get(f"{BASE}/similar/5")
    assert response.status_code == 502 and "anime" not in response.json()


@pytest.mark.parametrize("failure, status", [("timeout", 502), (500, 502), (429, 503), (403, 502)])
def test_search_failures(client, fake_mal, failure, status):
    fake_mal.fail["/anime?"] = failure
    response = client.get(f"{BASE}/search", params={"q": "Title"})
    assert response.status_code == status
    assert FAKE_KEY not in response.text


def test_catalog_failure_gives_an_explicit_state_not_substitute_results(client, fake_mal):
    fake_mal.fail["ranking"] = 500
    response = client.get(f"{BASE}/similar/1")
    assert response.status_code == 503 and "catalog" in response.json()["detail"]
    assert response.headers["Retry-After"]
    assert client.get(f"{BASE}/status").json()["catalog"]["state"] == "error"


def test_partial_catalog_is_used_and_disclosed(engine, make_client):
    fake = FakeMal([node(i) for i in range(1, 61)])
    real = fake.handler

    def paged(request):
        if request.url.path.endswith("ranking"):
            offset = int(request.url.params["offset"])
            if offset == 0:  # pretend each page holds PAGE_SIZE rows by padding with unknown ids
                rows = [{"node": node(i)} for i in range(1, 41)] + [{"node": node(10_000 + i)} for i in range(460)]
                return __import__("httpx").Response(200, json={"data": rows})
            return __import__("httpx").Response(500)
        return real(request)

    fake.handler = paged
    client = make_client(engine, fake.client(), pages=2)
    client.get(f"{BASE}/similar/1")
    catalog = client.get(f"{BASE}/status").json()["catalog"]
    assert catalog["partial"] is True and catalog["size"] == 40 and catalog["stats"]["pages_failed"] == 1


def test_without_a_client_id(engine, make_client, fake_mal):
    client = make_client(engine, fake_mal.client(key=""))
    assert client.get(f"{BASE}/").status_code == 200
    assert client.get(f"{BASE}/status").json()["catalog"]["state"] == "not_configured"
    assert client.get(f"{BASE}/search", params={"q": "Title"}).status_code == 503
    assert client.get(f"{BASE}/similar/1").status_code == 503
    for name in ("x", "Title"):  # "not configured" wins over "query too short"
        body = {"anime_name": name, "media_type": "tv"}
        assert client.post(f"{BASE}/find_similar", json=body).status_code == 503
    assert fake_mal.requests == []


def test_without_a_model(make_client, fake_mal):
    client = make_client(None, fake_mal.client())
    assert client.get(f"{BASE}/").status_code == 200
    assert client.get(f"{BASE}/status").json()["model"] == {"ready": False}
    assert client.get(f"{BASE}/similar/1").status_code == 503


def test_catalog_expires_and_serves_stale_meanwhile(engine, fake_mal):
    now = [0.0]
    catalog = Catalog(engine, fake_mal.client(), pages=1, ttl=10, max_age=100, error_cooldown=1, clock=lambda: now[0])

    async def scenario():
        first = await catalog.snapshot()
        now[0] = 11
        fake_mal.fail["ranking"] = 500
        assert await catalog.snapshot() is first          # stale is served while the refresh fails
        await catalog._task
        assert await catalog.snapshot() is first
        now[0] = 101                                      # too old to keep showing
        with pytest.raises(CatalogUnavailable):
            await catalog.snapshot()

    asyncio.run(scenario())


def test_slow_catalog_build_reports_loading_and_survives_the_impatient_request(engine, fake_mal):
    async def scenario():
        catalog = Catalog(engine, fake_mal.client(), pages=1)
        gate = asyncio.Event()
        real = catalog.mal.popular

        async def slow(*args, **kwargs):
            await gate.wait()
            return await real(*args, **kwargs)

        catalog.mal.popular = slow
        with pytest.raises(CatalogUnavailable) as error:
            await catalog.snapshot(wait=0.01)
        assert error.value.reason == "loading" and catalog.status()["state"] == "loading"
        gate.set()
        assert len((await catalog.snapshot()).candidates) == 60

    asyncio.run(scenario())


def test_metadata_cache_is_bounded(engine):
    catalog = Catalog(engine, MalClient("x"))
    for i in range(1, 3001):
        catalog.remember(node(i))
    assert len(catalog.extra) == 2000


def test_fusion_together_neighbors_discover_endpoints(client):
    fusion = client.post(f"{BASE}/fusion", json={"picks": [{"anime_id": 1, "weight": 2}, {"anime_id": 2}]})
    assert fusion.status_code == 200 and fusion.json()["results"][0]["anime"]["title"]
    together = client.post(f"{BASE}/together", json={"first": [1], "second": [2], "strategy": "minimum"})
    assert together.status_code == 200 and {"score_a", "score_b"} <= set(together.json()["results"][0])
    neighbors = client.get(f"{BASE}/neighbors/1", params={"k": 4}).json()
    assert neighbors["anime"]["id"] == 1 and len(neighbors["neighbors"]) == 4
    deck = client.post(f"{BASE}/discover", json={"liked": [1], "seed": 3}).json()
    assert deck["card"]["anime"]["id"] != 1
    assert "ranking;dur=" in fusion.headers["Server-Timing"]


@pytest.mark.parametrize("path, body, status", [
    ("fusion", {"picks": [{"anime_id": 1}]}, 422),
    ("fusion", {"picks": [{"anime_id": i} for i in range(1, 7)]}, 422),
    ("fusion", {"picks": [{"anime_id": 1, "weight": -1}, {"anime_id": 2}]}, 422),
    ("fusion", {"picks": [{"anime_id": 1, "weight": 0}, {"anime_id": 2, "weight": 0}]}, 422),
    ("fusion", {"picks": [{"anime_id": 1}, {"anime_id": 1}]}, 422),
    ("fusion", {"picks": [{"anime_id": 1}, {"anime_id": 9999}]}, 404),
    ("fusion", {"picks": [{"anime_id": "1"}, {"anime_id": 2}]}, 422),
    ("fusion", {"picks": [{"anime_id": 1}, {"anime_id": 2}], "limit": 31}, 422),
    ("fusion", {"picks": [{"anime_id": 1}, {"anime_id": 2}], "extra": 1}, 422),
    ("together", {"first": [], "second": [1]}, 422),
    ("together", {"first": [1], "second": [2], "strategy": "x"}, 422),
    ("together", {"first": [1], "second": [2], "influence": 2}, 422),
    ("discover", {"liked": [1], "disliked": [1]}, 422),
    ("discover", {"skipped": list(range(1, 502))}, 422),
    ("discover", {"seed": -1}, 422),
])
def test_invalid_requests(client, path, body, status):
    assert client.post(f"{BASE}/{path}", json=body).status_code == status


def test_nan_weight_is_rejected_over_http(client):
    response = client.post(f"{BASE}/fusion", content='{"picks":[{"anime_id":1,"weight":NaN},{"anime_id":2}]}',
                           headers={"Content-Type": "application/json"})
    assert response.status_code == 422


@pytest.mark.parametrize("path", ["neighbors/9999", "similar/9999"])
def test_unknown_ids(client, path):
    assert client.get(f"{BASE}/{path}").status_code == 404


@pytest.mark.parametrize("path", ["neighbors/1?k=13", "neighbors/0", "similar/1?limit=0", "similar/abc"])
def test_out_of_range_parameters(client, path):
    assert client.get(f"{BASE}/{path}").status_code == 422


def test_popular_lists_the_catalog_in_popularity_order(client):
    body = client.get(f"{BASE}/popular", params={"limit": 5}).json()
    assert [n["id"] for n in body["results"]] == [1, 2, 3, 4, 5] and body["candidates"] == 60
    assert client.get(f"{BASE}/popular", params={"limit": 31}).status_code == 422
