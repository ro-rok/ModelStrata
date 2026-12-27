"""Single title, weighted blend and two-person ranking over a candidate set."""
from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np

from .engine import CandidateSet, RecommendationEngine, top_indices

# Below this cosine two profiles are described as far apart. A fixed heuristic, not a tuned value.
FAR_APART_SIMILARITY = 0.2
STRATEGIES = ("average", "minimum")


class InvalidPreference(ValueError):
    pass


def normalise_weights(weights: Sequence[float]) -> np.ndarray:
    values = np.asarray(weights, dtype=np.float64)
    if values.size == 0 or not np.isfinite(values).all() or (values < 0).any():
        raise InvalidPreference("Weights must be finite numbers of zero or more.")
    total = float(values.sum())
    if total <= 0 or not math.isfinite(total):
        raise InvalidPreference("At least one weight must be above zero.")
    return values / total


def _require_distinct(ids: Sequence[int]) -> None:
    if len(set(ids)) != len(ids):
        raise InvalidPreference("The same anime was selected twice.")


def blend(engine: RecommendationEngine, candidates: CandidateSet, picks: Sequence[tuple[int, float]],
          limit: int, exclude: Iterable[int] = ()) -> list[dict]:
    """
    score(x) = sum_i w_i * cos(v_i, x), with the weights normalised to sum to one.
    Each term is returned, so the parts add up to the score. A term is negative when the
    candidate points away from that pick.
    """
    if not picks:
        raise InvalidPreference("Select at least one anime.")
    ids = [int(anime_id) for anime_id, _ in picks]
    _require_distinct(ids)
    weights = normalise_weights([w for _, w in picks])

    # Work in id order so that the order of the picks cannot change any bit of the result.
    order = sorted(range(len(ids)), key=ids.__getitem__)
    vectors = engine.vectors([ids[i] for i in order])
    similarity = (candidates.matrix @ vectors.T).astype(np.float64)  # (candidates, picks)
    parts = similarity * weights[order]
    scores = parts.sum(axis=1)

    mask = candidates.mask_excluding([*ids, *exclude])
    column = {original: col for col, original in enumerate(order)}
    results = []
    for row in top_indices(scores, candidates.ids, mask, limit):
        results.append({
            "anime_id": int(candidates.ids[row]),
            "score": float(scores[row]),
            "contributions": [
                {
                    "anime_id": ids[i],
                    "weight": float(weights[i]),
                    "similarity": float(similarity[row, column[i]]),
                    "contribution": float(parts[row, column[i]]),
                }
                for i in range(len(ids))
            ],
        })
    return results


def profile(engine: RecommendationEngine, ids: Sequence[int]) -> np.ndarray:
    """
    One person's taste: the mean of their picks, rescaled to unit length. Without the rescaling a
    person with varied picks would have a shorter vector, so all their scores would be lower and
    they would dominate the minimum strategy.
    """
    if not ids:
        raise InvalidPreference("Each person needs at least one anime.")
    _require_distinct(ids)
    mean = engine.vectors(sorted(ids)).astype(np.float64).mean(axis=0)
    length = float(np.linalg.norm(mean))
    if length < 1e-6:
        raise InvalidPreference("These picks cancel each other out. Change one of them.")
    return mean / length


def together(engine: RecommendationEngine, candidates: CandidateSet, first: Sequence[int],
             second: Sequence[int], limit: int, strategy: str = "average", influence: float = 0.5,
             exclude: Iterable[int] = ()) -> dict:
    """
    average: influence * a + (1 - influence) * b
    minimum: min(a, b), ties broken by the mean; influence has no meaning here and is ignored.
    """
    if strategy not in STRATEGIES:
        raise InvalidPreference("Unknown strategy.")
    if not (math.isfinite(influence) and 0.0 <= influence <= 1.0):
        raise InvalidPreference("Influence must be between 0 and 1.")
    a_profile, b_profile = profile(engine, list(first)), profile(engine, list(second))
    matrix = candidates.matrix.astype(np.float64)
    a, b = matrix @ a_profile, matrix @ b_profile
    mean = (a + b) / 2
    scores = influence * a + (1 - influence) * b if strategy == "average" else np.minimum(a, b)
    mask = candidates.mask_excluding([*first, *second, *exclude])
    rows = top_indices(scores, candidates.ids, mask, limit, secondary=mean)
    between = float(a_profile @ b_profile)
    return {
        "strategy": strategy,
        "influence": influence if strategy == "average" else None,
        "profile_similarity": between,
        "far_apart": between < FAR_APART_SIMILARITY,
        "results": [
            {
                "anime_id": int(candidates.ids[row]),
                "score": float(scores[row]),
                "score_a": float(a[row]),
                "score_b": float(b[row]),
            }
            for row in rows
        ],
    }
