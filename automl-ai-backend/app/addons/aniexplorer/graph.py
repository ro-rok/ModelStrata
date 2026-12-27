"""Nearest neighbours for the similarity graph. The graph itself is held by the browser."""
from __future__ import annotations

from .engine import CandidateSet, RecommendationEngine, top_indices


def neighbours(engine: RecommendationEngine, candidates: CandidateSet, anime_id: int, k: int) -> list[dict]:
    """The k recommendable titles closest to ``anime_id``, never including itself."""
    centre = engine.vectors([anime_id])[0]
    scores = (candidates.matrix @ centre).astype("float64")
    mask = candidates.mask_excluding([anime_id])
    return [
        {"anime_id": int(candidates.ids[row]), "similarity": float(scores[row])}
        for row in top_indices(scores, candidates.ids, mask, k)
    ]
