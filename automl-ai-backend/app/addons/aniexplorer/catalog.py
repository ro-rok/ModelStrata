"""
The recommendable catalog: popular, non-adult titles that the model knows, with their metadata.
Held in memory only and refreshed; nothing from MyAnimeList is written to disk.
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable

from .engine import CandidateSet, RecommendationEngine
from .mal import MalClient, MalError, trim
from .policy import has_enough_metadata, rejection_reason

logger = logging.getLogger(__name__)

PAGE_SIZE = 500


class CatalogUnavailable(Exception):
    """reason: loading, not_configured or upstream."""

    def __init__(self, reason: str, retry_after: int = 5):
        super().__init__(reason)
        self.reason = reason
        self.retry_after = retry_after


class TTLCache:
    """Small least-recently-used cache with expiry."""

    def __init__(self, max_items: int, ttl: float, clock: Callable[[], float] = time.monotonic):
        self.max_items, self.ttl, self._clock = max_items, ttl, clock
        self._items: OrderedDict = OrderedDict()

    def get(self, key):
        entry = self._items.get(key)
        if entry is None:
            return None
        stored_at, value = entry
        if self._clock() - stored_at > self.ttl:
            del self._items[key]
            return None
        self._items.move_to_end(key)
        return value

    def put(self, key, value) -> None:
        self._items[key] = (self._clock(), value)
        self._items.move_to_end(key)
        while len(self._items) > self.max_items:
            self._items.popitem(last=False)

    def __len__(self) -> int:
        return len(self._items)


@dataclass(frozen=True)
class Snapshot:
    items: dict  # anime_id -> trimmed MyAnimeList entry
    candidates: CandidateSet  # in popularity order
    stats: dict
    built_at: float
    partial: bool
    version: int


class Catalog:
    def __init__(self, engine: RecommendationEngine, mal: MalClient, pages: int = 6,
                 ttl: float = 12 * 3600, max_age: float = 24 * 3600, partial_ttl: float = 300,
                 error_cooldown: float = 30, clock: Callable[[], float] = time.monotonic):
        self.engine, self.mal = engine, mal
        self.pages = max(1, min(int(pages), 10))
        self.ttl, self.max_age, self.partial_ttl = ttl, max_age, partial_ttl
        self.error_cooldown = error_cooldown
        self._clock = clock
        self._snapshot: Snapshot | None = None
        self._task: asyncio.Task | None = None
        self._failed_at: float | None = None
        self._version = 0
        # Titles outside the catalog that someone searched for or opened.
        self.extra = TTLCache(max_items=2000, ttl=ttl, clock=clock)

    # ---- state -----------------------------------------------------------

    @property
    def building(self) -> bool:
        return self._task is not None and not self._task.done()

    def _current(self) -> Snapshot | None:
        snapshot = self._snapshot
        if snapshot and self._clock() - snapshot.built_at > self.max_age:
            self._snapshot = snapshot = None  # too old to keep showing
        return snapshot

    def _wants_build(self) -> bool:
        if self.building or not self.mal.configured:
            return False
        if self._failed_at is not None and self._clock() - self._failed_at < self.error_cooldown:
            return False
        snapshot = self._current()
        if snapshot is None:
            return True
        return self._clock() - snapshot.built_at > (self.partial_ttl if snapshot.partial else self.ttl)

    def warm(self) -> None:
        """Start a build in the background if one is due. Needs a running event loop."""
        if self._wants_build():
            self._task = asyncio.get_running_loop().create_task(self._build())

    async def snapshot(self, wait: float = 20.0) -> Snapshot:
        self.warm()
        current = self._current()
        if current:
            return current  # possibly stale while a refresh runs
        if not self.mal.configured:
            raise CatalogUnavailable("not_configured", retry_after=0)
        if self.building:
            try:
                # Shielded: a request that gives up must not cancel the build for everyone else.
                await asyncio.wait_for(asyncio.shield(self._task), timeout=wait)
            except asyncio.TimeoutError:
                raise CatalogUnavailable("loading", retry_after=3) from None
        current = self._current()
        if current:
            return current
        raise CatalogUnavailable("upstream", retry_after=int(self.error_cooldown))

    def status(self) -> dict:
        snapshot = self._current()
        if snapshot:
            state = "ready"
        elif not self.mal.configured:
            state = "not_configured"
        elif self.building:
            state = "loading"
        elif self._failed_at is not None:
            state = "error"
        else:
            state = "empty"
        info = {"state": state, "size": 0, "model_titles": len(self.engine), "partial": False}
        if snapshot:
            info.update(size=len(snapshot.candidates), partial=snapshot.partial,
                        coverage_of_model=round(len(snapshot.candidates) / len(self.engine), 4),
                        age_seconds=int(self._clock() - snapshot.built_at), stats=snapshot.stats,
                        version=snapshot.version)
        return info

    # ---- building --------------------------------------------------------

    async def _build(self) -> None:
        items: dict[int, dict] = {}
        stats = {"ranked_entries": 0, "not_in_model": 0, "adult": 0, "unclassified": 0,
                 "incomplete_metadata": 0, "pages_requested": self.pages, "pages_failed": 0}
        try:
            for page in range(self.pages):  # one at a time: kind to the API, and only a few calls
                try:
                    nodes = await self.mal.popular(offset=page * PAGE_SIZE, limit=PAGE_SIZE)
                except MalError as exc:
                    stats["pages_failed"] += 1
                    logger.warning("Catalog page %s failed: %s", page, exc.kind)
                    if page == 0 or exc.kind == "rate_limited":
                        break
                    continue
                for node in nodes:
                    anime_id = node.get("id")
                    if not isinstance(anime_id, int) or anime_id in items:
                        continue
                    stats["ranked_entries"] += 1
                    if anime_id not in self.engine:
                        stats["not_in_model"] += 1
                    elif reason := rejection_reason(node):
                        stats[reason] += 1
                    elif not has_enough_metadata(node):
                        stats["incomplete_metadata"] += 1
                    else:
                        items[anime_id] = trim(node)
                if len(nodes) < PAGE_SIZE:
                    break
            if not items:
                self._failed_at = self._clock()
                return
            previous = self._current()
            partial = stats["pages_failed"] > 0
            if partial and previous and len(previous.candidates) > len(items):
                self._failed_at = self._clock()  # keep the fuller catalog we already have
                return
            self._version += 1
            self._snapshot = Snapshot(items, self.engine.candidate_set(items), stats, self._clock(),
                                      partial, self._version)
            self._failed_at = None
        except Exception:  # a broken response must not leave the catalog stuck
            logger.exception("Catalog build failed")
            self._failed_at = self._clock()

    # ---- single titles ---------------------------------------------------

    def remember(self, node: dict) -> None:
        if isinstance(node.get("id"), int):
            self.extra.put(node["id"], trim(node))

    def cached(self, anime_id: int) -> dict | None:
        snapshot = self._current()
        if snapshot and anime_id in snapshot.items:
            return snapshot.items[anime_id]
        return self.extra.get(anime_id)

    async def details(self, anime_id: int) -> dict:
        """Metadata for exactly this title, or an error. Never a different one."""
        found = self.cached(anime_id)
        if found:
            return found
        node = await self.mal.details(anime_id)
        if node.get("id") != anime_id:
            raise MalError("unavailable")
        self.remember(node)
        return trim(node)
