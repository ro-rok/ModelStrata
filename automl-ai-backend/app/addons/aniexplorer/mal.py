"""A small read-only MyAnimeList API client. The client id is only ever sent as a request header."""
from __future__ import annotations

import asyncio
import logging

import httpx

logger = logging.getLogger(__name__)

BASE_URL = "https://api.myanimelist.net/v2"
FIELDS = ("id,title,main_picture,alternative_titles,mean,rank,popularity,media_type,genres,"
          "rating,nsfw,num_episodes,start_season,status,synopsis")
KEPT_KEYS = tuple(FIELDS.split(","))
SYNOPSIS_LIMIT = 700
MIN_QUERY, MAX_QUERY = 3, 64  # MyAnimeList rejects shorter and longer search terms


class MalError(Exception):
    """kind: not_configured, timeout, rate_limited, not_found or unavailable."""

    def __init__(self, kind: str, status: int | None = None):
        super().__init__(kind)
        self.kind = kind
        self.status = status


def trim(node: dict) -> dict:
    """Keep only the fields the product uses, so cached metadata stays small."""
    kept = {key: node[key] for key in KEPT_KEYS if node.get(key) is not None}
    synopsis = kept.get("synopsis")
    if isinstance(synopsis, str) and len(synopsis) > SYNOPSIS_LIMIT:
        kept["synopsis"] = synopsis[:SYNOPSIS_LIMIT].rstrip() + "..."
    return kept


class MalClient:
    def __init__(self, client_id: str, timeout: float = 8.0, transport: httpx.AsyncBaseTransport | None = None,
                 retry_delay: float = 0.6):
        self._client_id = client_id
        self._timeout = timeout
        self._transport = transport
        self._retry_delay = retry_delay
        self.calls = 0

    @property
    def configured(self) -> bool:
        return bool(self._client_id)

    async def _get(self, path: str, params: dict) -> dict:
        if not self.configured:
            raise MalError("not_configured")
        last: MalError | None = None
        for attempt in (0, 1):
            if attempt:
                await asyncio.sleep(self._retry_delay)
            self.calls += 1
            try:
                async with httpx.AsyncClient(timeout=self._timeout, transport=self._transport) as client:
                    response = await client.get(
                        BASE_URL + path, params=params, headers={"X-MAL-CLIENT-ID": self._client_id})
            except httpx.TimeoutException:
                last = MalError("timeout")
                continue
            except httpx.HTTPError as exc:
                logger.warning("MAL request failed: %s", type(exc).__name__)
                last = MalError("unavailable")
                continue
            status = response.status_code
            if status == 200:
                try:
                    body = response.json()
                except ValueError:
                    last = MalError("unavailable", status)
                    continue
                if not isinstance(body, dict):
                    raise MalError("unavailable", status)
                return body
            logger.warning("MAL returned status %s for %s", status, path)
            if status == 404:
                raise MalError("not_found", status)
            if status == 429:
                last = MalError("rate_limited", status)
            elif status >= 500:
                last = MalError("unavailable", status)
            else:
                raise MalError("unavailable", status)  # retrying a rejected request cannot help
        raise last  # type: ignore[misc]

    async def search(self, query: str, limit: int = 12) -> list[dict]:
        body = await self._get("/anime", {"q": query[:MAX_QUERY], "limit": limit, "fields": FIELDS})
        return [item["node"] for item in body.get("data", []) if isinstance(item.get("node"), dict)]

    async def popular(self, offset: int, limit: int = 500) -> list[dict]:
        body = await self._get("/anime/ranking", {
            "ranking_type": "bypopularity", "limit": limit, "offset": offset, "fields": FIELDS})
        return [item["node"] for item in body.get("data", []) if isinstance(item.get("node"), dict)]

    async def details(self, anime_id: int) -> dict:
        return await self._get(f"/anime/{int(anime_id)}", {"fields": FIELDS})
