"""The embedding matrix: validation, loading and deterministic ranking. Pure numpy."""
from __future__ import annotations

import hashlib
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

SCORE_DECIMALS = 6
NORM_TOLERANCE = 1e-3


class ModelError(RuntimeError):
    """The embedding artifact is missing or does not have the expected form."""


class UnknownAnime(KeyError):
    def __init__(self, anime_id: int):
        super().__init__(anime_id)
        self.anime_id = anime_id


@dataclass(frozen=True)
class CandidateSet:
    """A fixed subset of the model that may be recommended, with its rows kept ready."""

    ids: np.ndarray  # int64, shape (n,)
    matrix: np.ndarray  # float32, shape (n, dims)

    def __len__(self) -> int:
        return int(self.ids.shape[0])

    def mask_excluding(self, exclude: Iterable[int]) -> np.ndarray:
        excluded = np.fromiter((int(i) for i in exclude), dtype=np.int64)
        return ~np.isin(self.ids, excluded)


class RecommendationEngine:
    def __init__(self, ids: Sequence[int], vectors: np.ndarray):
        matrix = np.asarray(vectors, dtype=np.float32)
        ids = list(ids)
        if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
            raise ModelError("Embeddings must be a non-empty two-dimensional array.")
        if len(ids) != matrix.shape[0]:
            raise ModelError("Number of ids does not match number of vectors.")
        if any(not isinstance(i, (int, np.integer)) or isinstance(i, bool) or i <= 0 for i in ids):
            raise ModelError("Anime ids must be positive integers.")
        if len(set(ids)) != len(ids):
            raise ModelError("Anime ids must be unique.")
        if not np.isfinite(matrix).all():
            raise ModelError("Embeddings contain non-finite values.")
        norms = np.linalg.norm(matrix, axis=1)
        if np.abs(norms - 1.0).max() > NORM_TOLERANCE:
            raise ModelError("Embeddings are not unit length, so dot products would not be cosine similarity.")
        matrix = matrix.copy()
        matrix.setflags(write=False)
        self.matrix = matrix
        self.ids = np.asarray(ids, dtype=np.int64)
        self._row = {int(anime_id): row for row, anime_id in enumerate(ids)}

    @classmethod
    def from_trusted_pickle(cls, path: Path, expected_sha256: str | None = None) -> "RecommendationEngine":
        """
        Load ``{anime_id: vector}``. Unpickling runs code, so this is only for the artifact shipped
        with the repository; its hash is checked first. Never call it on an uploaded file.
        """
        try:
            raw = Path(path).read_bytes()
        except OSError as exc:
            raise ModelError("Embedding artifact is not available.") from exc
        if expected_sha256 and hashlib.sha256(raw).hexdigest() != expected_sha256:
            raise ModelError("Embedding artifact does not match the verified hash.")
        weights = pickle.loads(raw)
        if not isinstance(weights, dict) or not weights:
            raise ModelError("Embedding artifact must be a mapping of anime id to vector.")
        return cls(list(weights.keys()), np.stack(list(weights.values())))

    def __len__(self) -> int:
        return int(self.matrix.shape[0])

    def __contains__(self, anime_id: int) -> bool:
        return anime_id in self._row

    @property
    def dims(self) -> int:
        return int(self.matrix.shape[1])

    def vectors(self, anime_ids: Sequence[int]) -> np.ndarray:
        try:
            rows = [self._row[i] for i in anime_ids]
        except KeyError as exc:
            raise UnknownAnime(int(exc.args[0])) from None
        return self.matrix[rows] if rows else np.empty((0, self.dims), dtype=np.float32)

    def candidate_set(self, anime_ids: Iterable[int]) -> CandidateSet:
        """Keep the ids the model knows, once each, in the order given."""
        kept = list(dict.fromkeys(i for i in anime_ids if i in self._row))
        return CandidateSet(np.asarray(kept, dtype=np.int64), self.vectors(kept))


def top_indices(scores: np.ndarray, ids: np.ndarray, mask: np.ndarray, limit: int,
                secondary: np.ndarray | None = None) -> np.ndarray:
    """
    Positions of the best ``limit`` allowed entries: highest score first (compared to
    SCORE_DECIMALS), then highest ``secondary`` if given, then lowest anime id.
    """
    allowed = np.flatnonzero(mask)
    keys = [ids[allowed]]
    if secondary is not None:
        keys.append(-np.round(secondary[allowed], SCORE_DECIMALS))
    keys.append(-np.round(scores[allowed], SCORE_DECIMALS))  # lexsort: last key is the primary one
    return allowed[np.lexsort(keys)][:limit]
