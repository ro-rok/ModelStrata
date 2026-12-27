"""
Swipe deck policy. Stateless: the browser sends its history, the server picks the next card.
The model is never changed; only the ranking for this one request depends on the feedback.

The parameters below were chosen by hand. None of them has been tuned or evaluated on users.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .engine import CandidateSet, RecommendationEngine, top_indices

DISLIKE_PENALTY = 0.5  # beta: score = liked_similarity - beta * max(0, closest_disliked_similarity)
EXPLORE_EVERY = 4  # every 4th card looks away from what has been seen (25 %)
STARTER_POOL = 300  # most popular candidates the opening cards are spread over
STARTER_SIZE = 40
EXPLORE_POOL = 800
EXPLORE_CHOICES = 20
MAX_HISTORY = 500


class InvalidHistory(ValueError):
    pass


def starter_deck(candidates: CandidateSet, seed: int, size: int = STARTER_SIZE,
                 pool: int = STARTER_POOL) -> list[int]:
    """
    Positions of well-known titles spread apart from each other (farthest-point sampling over the
    most popular ``pool``), so the opening cards are not all one style. Candidates must be in
    popularity order. The same catalog and seed give the same deck.
    """
    n = min(pool, len(candidates))
    if n == 0:
        return []
    matrix = candidates.matrix[:n]
    rng = np.random.default_rng(seed)
    chosen = [int(rng.integers(min(n, 50)))]
    closest = matrix @ matrix[chosen[0]]
    while len(chosen) < min(size, n):
        closest[chosen] = np.inf
        best = int(np.argmin(closest))  # first index wins ties: the more popular title
        chosen.append(best)
        closest = np.maximum(closest, matrix @ matrix[best])
    return chosen


def next_card(engine: RecommendationEngine, candidates: CandidateSet, liked: Sequence[int],
              disliked: Sequence[int], skipped: Sequence[int], seed: int) -> dict:
    everything = [*liked, *disliked, *skipped]
    if len(set(everything)) != len(everything):
        raise InvalidHistory("An anime appears more than once in the history.")
    if len(everything) > MAX_HISTORY:
        raise InvalidHistory(f"History is limited to {MAX_HISTORY} titles. Reset to continue.")
    if seed < 0:
        raise InvalidHistory("Seed must be zero or more.")

    known_liked = sorted(i for i in liked if i in engine)
    known_disliked = sorted(i for i in disliked if i in engine)
    known_seen = sorted(i for i in everything if i in engine)
    mask = candidates.mask_excluding(everything)
    remaining = int(mask.sum())
    ignored = len(everything) - len(known_seen)
    if remaining == 0:
        return {"card": None, "exhausted": True, "remaining": 0, "ignored_ids": ignored}

    n = len(candidates)
    if known_disliked:
        nearest_dislike = (candidates.matrix @ engine.vectors(known_disliked).T).max(axis=1)
        penalty = DISLIKE_PENALTY * np.maximum(nearest_dislike.astype(np.float64), 0.0)
    else:
        penalty = np.zeros(n)

    card_number = len(everything) + 1
    liked_similarity = None
    if known_liked:
        vectors = engine.vectors(known_liked).astype(np.float64)
        mean = vectors.mean(axis=0)
        length = np.linalg.norm(mean)
        if length > 1e-6:
            liked_similarity = candidates.matrix @ (mean / length)

    row = None
    kind = "preference"
    if known_seen and card_number % EXPLORE_EVERY == 0:
        pool_mask = mask.copy()
        pool_mask[EXPLORE_POOL:] = False
        if pool_mask.any():
            seen_similarity = (candidates.matrix @ engine.vectors(known_seen).T).max(axis=1)
            novel = top_indices(-seen_similarity.astype(np.float64), candidates.ids, pool_mask, EXPLORE_CHOICES)
            row = int(np.random.default_rng([seed, card_number]).choice(novel))
            kind = "explore"
    if row is None and liked_similarity is not None:
        row = int(top_indices(liked_similarity - penalty, candidates.ids, mask, 1)[0])
    if row is None:
        deck = [p for p in starter_deck(candidates, seed) if mask[p]]
        kind = "starter"
        if deck:
            # Earlier in the deck is better; resemblance to a dislike pushes a card back.
            row = max(range(len(deck)), key=lambda i: (round(1 - i / STARTER_SIZE - float(penalty[deck[i]]), 6), -i))
            row = deck[row]
        else:
            # The opening deck is used up without a single like: continue by popularity.
            popularity = 1 - np.arange(n) / n
            row = int(top_indices(popularity - penalty, candidates.ids, mask, 1)[0])
            kind = "popular"

    closest_liked = None
    if known_liked:
        similarity = engine.vectors(known_liked) @ candidates.matrix[row]
        best = int(np.argmax(similarity))
        closest_liked = {"anime_id": known_liked[best], "similarity": float(similarity[best])}

    return {
        "card": {
            "anime_id": int(candidates.ids[row]),
            "reason": kind,
            "preference_similarity": None if liked_similarity is None else float(liked_similarity[row]),
            "dislike_penalty": float(penalty[row]),
            "closest_liked": closest_liked,
        },
        "exhausted": False,
        "remaining": remaining,
        "ignored_ids": ignored,
    }
