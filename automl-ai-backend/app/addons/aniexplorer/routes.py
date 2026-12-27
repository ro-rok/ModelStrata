"""HTTP layer for AniExplorer. Ranking lives in the other modules of this add-on; this file validates and reports."""
from __future__ import annotations

import logging
import time

from dotenv import load_dotenv
from fastapi import APIRouter, HTTPException, Path, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute

from app.addons.aniexplorer import feedback, graph, ranking
from app.addons.aniexplorer.catalog import CatalogUnavailable, Snapshot
from app.addons.aniexplorer.engine import UnknownAnime
from app.addons.aniexplorer.mal import MAX_QUERY, MIN_QUERY, MalError, trim
from app.addons.aniexplorer.policy import has_enough_metadata, rejection_reason
from app.addons.aniexplorer.schemas import (MAX_RESULTS, DiscoverReq, FindSimilarReq, FusionReq, TogetherReq)
from app.addons.aniexplorer.service import Service, create_service

logger = logging.getLogger(__name__)

load_dotenv()


class _SafeValidationRoute(APIRoute):
    """
    The default 422 body repeats the rejected input, and a NaN or Infinity in it cannot be written
    as JSON, which turns a bad request into a 500. Report where and why, without the value.
    """

    def get_route_handler(self):
        handle = super().get_route_handler()

        async def checked(request: Request):
            try:
                return await handle(request)
            except RequestValidationError as exc:
                raise HTTPException(422, [{"loc": list(e["loc"]), "msg": e["msg"]} for e in exc.errors()]) from None

        return checked


router = APIRouter(route_class=_SafeValidationRoute)
_service: Service | None = None  # the model is read on the first AniExplorer request, not at startup


def set_service(service: Service) -> None:
    """Used by the tests to supply their own model and a mocked MyAnimeList."""
    global _service
    _service = service


def get_service() -> Service:
    global _service
    if _service is None:
        _service = create_service()
    return _service


# ---- errors -----------------------------------------------------------------

_MAL_ERRORS = {
    "not_configured": (503, "Anime search is not configured on this server."),
    "timeout": (502, "MyAnimeList took too long to answer. Try again."),
    "rate_limited": (503, "MyAnimeList is limiting requests. Try again in a minute."),
    "not_found": (404, "MyAnimeList has no entry for this anime."),
    "unavailable": (502, "MyAnimeList could not be reached. Try again."),
}
_CATALOG_ERRORS = {
    "loading": "The anime catalog is still loading. Try again in a few seconds.",
    "not_configured": "Recommendations are not configured on this server.",
    "upstream": "The anime catalog could not be loaded from MyAnimeList. Try again shortly.",
}


def _mal_error(exc: MalError) -> HTTPException:
    status, message = _MAL_ERRORS.get(exc.kind, _MAL_ERRORS["unavailable"])
    return HTTPException(status, message)


def _ready() -> Service:
    service = get_service()
    if service.engine is None:
        raise HTTPException(503, "The recommendation model is not available.")
    return service


async def _snapshot(service: Service) -> Snapshot:
    try:
        return await service.catalog.snapshot()
    except CatalogUnavailable as exc:
        headers = {"Retry-After": str(exc.retry_after)} if exc.retry_after else None
        raise HTTPException(503, _CATALOG_ERRORS[exc.reason], headers=headers) from None


def _require_known(service: Service, *ids: int) -> None:
    for anime_id in ids:
        if anime_id not in service.engine:
            raise HTTPException(404, f"Anime {anime_id} is not in the recommendation model.")


class _Timer:
    """Server-Timing header, so ranking and metadata costs can be read separately."""

    def __init__(self, response: Response):
        self.response, self.parts, self.last = response, [], time.perf_counter()

    def mark(self, name: str) -> None:
        now = time.perf_counter()
        self.parts.append(f"{name};dur={(now - self.last) * 1000:.2f}")
        self.last = now
        self.response.headers["Server-Timing"] = ", ".join(self.parts)


async def _title(service: Service, anime_id: int) -> dict:
    """The requested title's own metadata, if it may be shown."""
    try:
        node = await service.catalog.details(anime_id)
    except MalError as exc:
        raise _mal_error(exc) from None
    if rejection_reason(node):
        raise HTTPException(422, "This title is not available in AniExplorer.")
    return node


async def _search(service: Service, query: str) -> list[dict]:
    query = " ".join(query.split())[:MAX_QUERY]
    if len(query) < MIN_QUERY:
        raise HTTPException(422, f"Type at least {MIN_QUERY} characters.")
    cached = service.searches.get(query.lower())
    if cached is not None:
        return cached
    try:
        nodes = await service.mal.search(query)
    except MalError as exc:
        raise _mal_error(exc) from None
    safe = [trim(n) for n in nodes if isinstance(n.get("id"), int) and not rejection_reason(n)
            and has_enough_metadata(n)]
    for node in safe:
        service.catalog.remember(node)
    service.searches.put(query.lower(), safe)
    return safe


# ---- routes -----------------------------------------------------------------

@router.get("/")
@router.head("/")
async def hello():
    return {"message": "AniExplorer service alive"}


@router.get("/status")
async def status():
    """What the service can do right now. Also starts loading the catalog."""
    service = get_service()
    if service.engine is None:
        return {"model": {"ready": False}, "catalog": {"state": "error", "size": 0}}
    service.catalog.warm()
    return {
        "model": {"ready": True, "titles": len(service.engine), "dimensions": service.engine.dims},
        "catalog": service.catalog.status(),
    }


@router.get("/popular")
async def popular(limit: int = Query(12, ge=1, le=MAX_RESULTS)):
    """The most popular titles in the recommendable catalog, as starting points."""
    service = _ready()
    snapshot = await _snapshot(service)
    return {"results": [snapshot.items[int(i)] for i in snapshot.candidates.ids[:limit]],
            "candidates": len(snapshot.candidates)}


@router.get("/search")
async def search(q: str = Query(min_length=1, max_length=200)):
    service = _ready()
    nodes = await _search(service, q)
    return {"results": [{"anime": n, "in_model": n["id"] in service.engine} for n in nodes]}


@router.get("/anime/{anime_id}")
async def anime(anime_id: int = Path(gt=0, le=10_000_000)):
    service = _ready()
    node = await _title(service, anime_id)
    return {"anime": node, "in_model": anime_id in service.engine}


@router.get("/similar/{anime_id}")
async def similar(response: Response, anime_id: int = Path(gt=0, le=10_000_000),
                  limit: int = Query(12, ge=1, le=MAX_RESULTS)):
    service = _ready()
    _require_known(service, anime_id)
    timer = _Timer(response)
    snapshot = await _snapshot(service)
    node = await _title(service, anime_id)
    timer.mark("metadata")
    found = graph.neighbours(service.engine, snapshot.candidates, anime_id, limit)
    timer.mark("ranking")
    return {
        "anime": node,
        "results": [{"anime": snapshot.items[r["anime_id"]], "similarity": r["similarity"]} for r in found],
        "candidates": len(snapshot.candidates),
    }


@router.post("/find_similar")
async def find_similar(req: FindSimilarReq, response: Response):
    """The original endpoint: search by name, then recommend from the catalog."""
    service = _ready()
    if not service.mal.configured:  # say so before judging the input: nothing could answer it
        raise _mal_error(MalError("not_configured"))
    timer = _Timer(response)
    matches = await _search(service, req.anime_name)
    if not matches:
        raise HTTPException(404, "Anime not found")
    wanted = req.media_type.lower()
    same_type = next((n for n in matches if n.get("media_type", "").lower() == wanted), None)
    chosen = same_type or matches[0]
    _require_known(service, chosen["id"])
    snapshot = await _snapshot(service)
    timer.mark("metadata")
    found = graph.neighbours(service.engine, snapshot.candidates, chosen["id"], 10)
    timer.mark("ranking")
    vector = service.engine.vectors([chosen["id"]])[0]
    return {
        "anime_searched": {"anime_details": chosen, "similarity": float(vector @ vector)},
        "similar_animes": [
            {"anime_details": snapshot.items[r["anime_id"]], "similarity": r["similarity"]} for r in found
        ],
        "media_type_matched": same_type is not None,
    }


@router.post("/fusion")
async def fusion(req: FusionReq, response: Response):
    service = _ready()
    _require_known(service, *(p.anime_id for p in req.picks))
    timer = _Timer(response)
    snapshot = await _snapshot(service)
    timer.mark("metadata")
    try:
        results = ranking.blend(service.engine, snapshot.candidates,
                                [(p.anime_id, p.weight) for p in req.picks], req.limit)
    except ranking.InvalidPreference as exc:
        raise HTTPException(422, str(exc)) from None
    timer.mark("ranking")
    for result in results:
        result["anime"] = snapshot.items[result["anime_id"]]
    return {"results": results, "candidates": len(snapshot.candidates)}


@router.post("/together")
async def together(req: TogetherReq, response: Response):
    service = _ready()
    _require_known(service, *req.first, *req.second)
    timer = _Timer(response)
    snapshot = await _snapshot(service)
    timer.mark("metadata")
    try:
        body = ranking.together(service.engine, snapshot.candidates, req.first, req.second, req.limit,
                                req.strategy, req.influence)
    except ranking.InvalidPreference as exc:
        raise HTTPException(422, str(exc)) from None
    timer.mark("ranking")
    for result in body["results"]:
        result["anime"] = snapshot.items[result["anime_id"]]
    body["candidates"] = len(snapshot.candidates)
    return body


@router.get("/neighbors/{anime_id}")
async def neighbors(response: Response, anime_id: int = Path(gt=0, le=10_000_000),
                    k: int = Query(6, ge=1, le=12)):
    service = _ready()
    _require_known(service, anime_id)
    timer = _Timer(response)
    snapshot = await _snapshot(service)
    node = await _title(service, anime_id)
    timer.mark("metadata")
    found = graph.neighbours(service.engine, snapshot.candidates, anime_id, k)
    timer.mark("ranking")
    return {
        "anime": node,
        "neighbors": [{"anime": snapshot.items[r["anime_id"]], "similarity": r["similarity"]} for r in found],
    }


@router.post("/discover")
async def discover(req: DiscoverReq, response: Response):
    service = _ready()
    timer = _Timer(response)
    snapshot = await _snapshot(service)
    timer.mark("metadata")
    try:
        body = feedback.next_card(service.engine, snapshot.candidates, req.liked, req.disliked,
                                  req.skipped, req.seed)
    except (feedback.InvalidHistory, UnknownAnime) as exc:
        raise HTTPException(422, str(exc)) from None
    timer.mark("ranking")
    if body["card"]:
        body["card"]["anime"] = snapshot.items[body["card"]["anime_id"]]
    return body
