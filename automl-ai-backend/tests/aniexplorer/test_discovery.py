"""Anime Universe neighbours and the swipe deck policy. Graph state lives in the browser and is
tested in the frontend (graphModel.test.js)."""
import numpy as np
import pytest

from app.addons.aniexplorer import feedback, graph
from app.addons.aniexplorer.engine import RecommendationEngine

from .conftest import unit


def card(engine, candidates, liked=(), disliked=(), skipped=(), seed=5):
    return feedback.next_card(engine, candidates, list(liked), list(disliked), list(skipped), seed)


def play(engine, candidates, actions, seed=5):
    history = {"liked": [], "disliked": [], "skipped": []}
    shown = []
    for action in actions:
        out = card(engine, candidates, seed=seed, **history)
        if not out["card"]:
            break
        shown.append(out["card"]["anime_id"])
        history[action].append(out["card"]["anime_id"])
    return shown, history


def test_neighbours_are_the_true_nearest(engine, candidates):
    centre = engine.vectors([7])[0]
    expected = sorted((i for i in range(1, 61) if i != 7), key=lambda i: (-round(float(engine.vectors([i])[0] @ centre), 6), i))
    assert [r["anime_id"] for r in graph.neighbours(engine, candidates, 7, 6)] == expected[:6]


def test_like_moves_the_profile(engine, candidates):
    out = card(engine, candidates, liked=[10])
    best = graph.neighbours(engine, candidates, 10, 1)[0]["anime_id"]
    assert out["card"]["anime_id"] == best and out["card"]["reason"] == "preference"
    assert out["card"]["closest_liked"]["anime_id"] == 10


def test_skip_is_not_negative_evidence(engine, candidates):
    """Skipping a title only removes it: the ranking of everything else is unchanged."""
    first = card(engine, candidates, liked=[10])["card"]["anime_id"]
    after = card(engine, candidates, liked=[10], skipped=[first])
    assert after["card"]["dislike_penalty"] == 0
    assert after["card"]["anime_id"] == graph.neighbours(engine, candidates, 10, 2)[1]["anime_id"]


def test_dislike_excludes_the_title_and_penalises_its_neighbours():
    # 2 is nearest to the liked title 1 but sits next to the disliked title 4.
    engine = RecommendationEngine([1, 2, 3, 4], unit([[1, 0, 0], [0.8, 0.6, 0], [0.75, -0.66, 0], [0.3, 0.95, 0]]))
    cands = engine.candidate_set([1, 2, 3, 4])
    assert card(engine, cands, liked=[1])["card"]["anime_id"] == 2
    out = card(engine, cands, liked=[1], disliked=[4])
    assert out["card"]["anime_id"] == 3
    x = engine.vectors([2])[0] @ engine.vectors([4])[0]
    assert feedback.DISLIKE_PENALTY * x > 0


def test_no_title_is_shown_twice_and_deck_exhausts(engine, candidates):
    actions = ["liked", "disliked", "skipped"] * 40
    shown, history = play(engine, candidates, actions)
    assert len(shown) == len(set(shown)) == 60
    end = card(engine, candidates, **history)
    assert end["exhausted"] and end["card"] is None and end["remaining"] == 0


@pytest.mark.parametrize("action", ["skipped", "disliked"])
def test_sessions_without_a_single_like_still_work(engine, candidates, action):
    shown, _ = play(engine, candidates, [action] * 60)
    assert len(set(shown)) == 60


def test_same_seed_and_actions_replay_the_same_session(engine, candidates):
    actions = ["liked", "skipped", "disliked", "liked"] * 6
    assert play(engine, candidates, actions, seed=9)[0] == play(engine, candidates, actions, seed=9)[0]
    assert play(engine, candidates, actions, seed=1)[0] != play(engine, candidates, actions, seed=9)[0]


def test_every_fourth_card_explores(engine, candidates):
    history = []
    kinds = []
    for _ in range(12):
        out = card(engine, candidates, liked=history)
        kinds.append(out["card"]["reason"])
        history.append(out["card"]["anime_id"])
    assert kinds == ["starter", "preference", "preference", "explore"] + ["preference", "preference", "preference", "explore"] * 2


def test_starter_deck_is_spread_out_and_bounded(engine, candidates):
    deck = feedback.starter_deck(candidates, seed=2, size=10)
    assert len(deck) == len(set(deck)) == 10
    assert deck == feedback.starter_deck(candidates, seed=2, size=10)

    def closest_pair(rows):
        matrix = candidates.matrix[list(rows)]
        sims = matrix @ matrix.T
        np.fill_diagonal(sims, -1)
        return sims.max()

    assert closest_pair(deck) < closest_pair(range(10))


@pytest.mark.parametrize("history", [
    {"liked": [1], "disliked": [1]},
    {"skipped": [2, 2]},
    {"skipped": list(range(1000, 1501))},
])
def test_invalid_history_is_rejected(engine, candidates, history):
    with pytest.raises(feedback.InvalidHistory):
        card(engine, candidates, **history)


def test_stale_ids_from_an_old_session_are_ignored(engine, candidates):
    out = card(engine, candidates, liked=[9999], disliked=[8888])
    assert out["ignored_ids"] == 2 and out["card"]["preference_similarity"] is None
