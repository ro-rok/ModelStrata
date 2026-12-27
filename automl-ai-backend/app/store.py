"""
Bounded memory for uploaded tables and fitted models. Everything here is lost when the process stops;
tables come back from the database on the next request, models have to be trained again.
"""
import pickle
import secrets
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime
from functools import cached_property
from typing import Any

import pandas as pd

from app import config
from app.ml.pipeline import FittedPipeline
from app.ml.recipe import Recipe


@dataclass
class Session:
    session_id: str
    token_hash: str
    filename: str
    df: pd.DataFrame                  # the file as uploaded. Never modified.
    schema: list[dict]
    recipe: Recipe
    revision: int
    expires_at: datetime
    recoverable: bool = True
    last_prediction: dict | None = None     # counts only, for the assistant
    lock: threading.RLock = field(default_factory=threading.RLock)

    @cached_property
    def size(self) -> int:
        # deep=True counts the text itself, not just the references to it. The table never changes.
        return int(self.df.memory_usage(deep=True).sum())


class SessionCache:
    def __init__(self):
        self._items: OrderedDict[str, Session] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, session_id: str) -> Session | None:
        with self._lock:
            session = self._items.get(session_id)
            if session:
                self._items.move_to_end(session_id)
            return session

    def put(self, session: Session) -> None:
        with self._lock:
            self._items[session.session_id] = session
            self._items.move_to_end(session.session_id)
            while len(self._items) > 1 and (
                len(self._items) > config.MAX_CACHED_SESSIONS
                or sum(s.size for s in self._items.values()) > config.MAX_CACHED_DATA_BYTES
            ):
                self._items.popitem(last=False)

    def drop(self, session_id: str) -> None:
        with self._lock:
            self._items.pop(session_id, None)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()


@dataclass
class StoredModel:
    model_id: str
    session_id: str
    pipeline: FittedPipeline
    result: dict
    holdout: pd.DataFrame
    created: float
    expires: float
    size: int


class ModelGone(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message


REASONS = {
    "expired": ("MODEL_EXPIRED", "This model has expired. Train again to make predictions."),
    "invalidated": ("MODEL_INVALIDATED", "The recipe or target changed after this model was trained. Train again."),
    "replaced": ("MODEL_REPLACED", "A newer training run replaced this model."),
    "evicted": ("MODEL_EVICTED", "The server needed the memory and removed this model. Train again."),
    "deleted": ("MODEL_DELETED", "This model was removed."),
}


class ModelStore:
    def __init__(self, clock=time.time):
        self.clock = clock
        self._items: OrderedDict[str, StoredModel] = OrderedDict()
        self._gone: OrderedDict[str, tuple[str, str]] = OrderedDict()
        self._lock = threading.RLock()

    def _remove(self, model_id: str, reason: str) -> None:
        item = self._items.pop(model_id, None)
        if item:
            self._gone[model_id] = (item.session_id, reason)
            while len(self._gone) > 500:
                self._gone.popitem(last=False)

    def _expire(self) -> None:
        now = self.clock()
        for model_id, item in list(self._items.items()):
            if item.expires <= now:
                self._remove(model_id, "expired")

    def replace(self, session_id: str, trained: list[tuple[FittedPipeline, dict]], holdout: pd.DataFrame) -> dict:
        """
        Keep the models of a new run in place of this session's earlier ones.
        Returns model type -> stored model, or a sentence saying why it was not kept.
        """
        out: dict[str, Any] = {}
        with self._lock:
            self._expire()
            for model_id, item in list(self._items.items()):
                if item.session_id == session_id:
                    self._remove(model_id, "replaced")
            holdout_size = int(holdout.memory_usage(deep=True).sum())
            for pipeline, result in trained[: config.MAX_MODELS_PER_SESSION]:
                size = len(pickle.dumps(pipeline, protocol=pickle.HIGHEST_PROTOCOL)) + holdout_size
                holdout_size = 0  # the run's models share one hold-out table
                if size > config.MAX_MODEL_BYTES:
                    out[pipeline.model_type] = "This model is too large to keep on this server for predictions."
                    continue
                while self._items and (
                    len(self._items) >= config.MAX_MODELS
                    or sum(i.size for i in self._items.values()) + size > config.MAX_MODEL_TOTAL_BYTES
                ):
                    self._remove(next(iter(self._items)), "evicted")
                now = self.clock()
                item = StoredModel(secrets.token_hex(12), session_id, pipeline, result, holdout, now,
                                   now + config.MODEL_TTL_SECONDS, size)
                self._items[item.model_id] = item
                out[pipeline.model_type] = item
        return out

    def get(self, session_id: str, model_id: str) -> StoredModel:
        with self._lock:
            self._expire()
            item = self._items.get(model_id)
            if item and item.session_id == session_id:
                return item
            gone = self._gone.get(model_id)
            if gone and gone[0] == session_id:
                raise ModelGone(*REASONS[gone[1]])
        raise ModelGone("MODEL_NOT_FOUND",
                        "The server does not have this model. It may have restarted or gone to sleep. Train again.")

    def list(self, session_id: str) -> list[StoredModel]:
        with self._lock:
            self._expire()
            return [i for i in self._items.values() if i.session_id == session_id]

    def invalidate(self, session_id: str, current_hash: str | None = None, reason: str = "invalidated") -> int:
        """Remove this session's models that were not fitted with the current recipe."""
        with self._lock:
            stale = [m for m, i in self._items.items()
                     if i.session_id == session_id and i.pipeline.recipe_hash != current_hash]
            for model_id in stale:
                self._remove(model_id, reason)
            return len(stale)

    def delete(self, session_id: str, model_id: str) -> None:
        with self._lock:
            self.get(session_id, model_id)
            self._remove(model_id, "deleted")

    def forget_session(self, session_id: str) -> None:
        with self._lock:
            for model_id, item in list(self._items.items()):
                if item.session_id == session_id:
                    del self._items[model_id]
            for model_id, (owner, _) in list(self._gone.items()):
                if owner == session_id:
                    del self._gone[model_id]

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self._gone.clear()


sessions = SessionCache()
models = ModelStore()
