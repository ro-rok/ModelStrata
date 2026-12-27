"""Wires the model, the catalog and the MyAnimeList client together, once per process."""
from __future__ import annotations

import logging
import os
from pathlib import Path

from .catalog import Catalog, TTLCache
from .engine import ModelError, RecommendationEngine
from .mal import MalClient

logger = logging.getLogger(__name__)

WEIGHTS_PATH = Path(__file__).resolve().parent / "id_weights.pkl"
WEIGHTS_SHA256 = "65c2e9dc4e45d753059f98d663d93eee362e66252fd592a45dc558b78f3598e3"


def _pages() -> int:
    try:
        return int(os.getenv("ANIEXPLORER_CATALOG_PAGES", "6"))
    except ValueError:
        return 6


class Service:
    def __init__(self, engine: RecommendationEngine | None, mal: MalClient, pages: int = 6):
        self.engine = engine
        self.mal = mal
        self.catalog = Catalog(engine, mal, pages=pages) if engine is not None else None
        self.searches = TTLCache(max_items=200, ttl=600)


def create_service() -> Service:
    """A broken or missing artifact disables AniExplorer only; the rest of the backend starts."""
    try:
        engine = RecommendationEngine.from_trusted_pickle(WEIGHTS_PATH, WEIGHTS_SHA256)
    except (ModelError, Exception) as exc:  # noqa: B014 - deliberate: never stop the application
        logger.error("AniExplorer model could not be loaded: %s", type(exc).__name__)
        engine = None
    return Service(engine, MalClient(os.getenv("MAL_CLIENT_ID", "").strip()), pages=_pages())
