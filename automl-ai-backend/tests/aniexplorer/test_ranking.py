"""Anime Fusion and Watch Together."""
import numpy as np
import pytest

from app.addons.aniexplorer import ranking
from app.addons.aniexplorer.engine import RecommendationEngine

from .conftest import unit

PICKS = [(1, 3.0), (2, 1.0), (3, 0.5)]


def ids(results):
    return [r["anime_id"] for r in results]


# ---- fusion ------------------------------------------------------------------

def test_contributions_add_up_to_the_score(engine, candidates):
    for result in ranking.blend(engine, candidates, PICKS, limit=30):
        parts = result["contributions"]
        assert sum(p["contribution"] for p in parts) == pytest.approx(result["score"], abs=1e-12)
        for p in parts:
            assert p["contribution"] == pytest.approx(p["weight"] * p["similarity"], abs=1e-12)
        assert sum(p["weight"] for p in parts) == pytest.approx(1.0)


def test_score_equals_weighted_cosine_computed_by_hand(engine, candidates):
    top = ranking.blend(engine, candidates, [(1, 2.0), (2, 2.0)], limit=1)[0]
    x = engine.vectors([top["anime_id"]])[0].astype(float)
    a, b = engine.vectors([1, 2]).astype(float)
    assert top["score"] == pytest.approx(0.5 * a @ x + 0.5 * b @ x, abs=1e-6)


def test_negative_contributions_are_kept():
    engine = RecommendationEngine([1, 2, 3], unit([[1, 0], [0, 1], [-1, 1]]))
    result = ranking.blend(engine, engine.candidate_set([1, 2, 3]), [(1, 1), (2, 1)], limit=1)[0]
    parts = {p["anime_id"]: p["contribution"] for p in result["contributions"]}
    assert parts[1] < 0 < parts[2]
    assert sum(parts.values()) == pytest.approx(result["score"])


def test_scaling_the_weights_changes_nothing(engine, candidates):
    assert ranking.blend(engine, candidates, [(1, 2), (2, 2)], 10) == ranking.blend(engine, candidates, [(1, 1), (2, 1)], 10)


def test_order_of_picks_changes_nothing(engine, candidates):
    forward = ranking.blend(engine, candidates, PICKS, 20)
    backward = ranking.blend(engine, candidates, PICKS[::-1], 20)
    assert [(r["anime_id"], r["score"]) for r in forward] == [(r["anime_id"], r["score"]) for r in backward]
    assert [p["anime_id"] for p in backward[0]["contributions"]] == [3, 2, 1]


def test_zero_weight_pick_has_no_influence_but_is_still_excluded(engine, candidates):
    with_zero = ranking.blend(engine, candidates, [(1, 1), (2, 0)], 58)
    alone = [r for r in ranking.blend(engine, candidates, [(1, 1)], 59) if r["anime_id"] != 2]
    assert ids(with_zero) == ids(alone)


@pytest.mark.parametrize("weights", [[0, 0], [-1, 2], [float("nan"), 1], [float("inf"), 1], []])
def test_bad_weights_are_rejected(weights):
    with pytest.raises(ranking.InvalidPreference):
        ranking.normalise_weights(weights)


def test_duplicate_pick_is_rejected(engine, candidates):
    with pytest.raises(ranking.InvalidPreference, match="twice"):
        ranking.blend(engine, candidates, [(1, 1), (1, 1)], 5)


def test_moving_weight_changes_the_ranking_towards_that_pick():
    engine = RecommendationEngine([1, 2, 3, 4], unit([[1, 0], [0, 1], [1, 0.2], [0.2, 1]]))
    cands = engine.candidate_set([1, 2, 3, 4])
    assert ids(ranking.blend(engine, cands, [(1, 9), (2, 1)], 2)) == [3, 4]
    assert ids(ranking.blend(engine, cands, [(1, 1), (2, 9)], 2)) == [4, 3]


# ---- watch together ----------------------------------------------------------

def together(engine, candidates, a, b, **kwargs):
    return ranking.together(engine, candidates, a, b, kwargs.pop("limit", 20), **kwargs)


@pytest.mark.parametrize("strategy", ["average", "minimum"])
def test_swapping_people_swaps_only_their_scores(engine, candidates, strategy):
    one = together(engine, candidates, [1, 2], [3], strategy=strategy, influence=0.7)
    two = together(engine, candidates, [3], [1, 2], strategy=strategy, influence=0.3)
    assert ids(one["results"]) == ids(two["results"])
    for x, y in zip(one["results"], two["results"]):
        assert (x["score_a"], x["score_b"]) == pytest.approx((y["score_b"], y["score_a"]))
        assert x["score"] == pytest.approx(y["score"])


def test_average_uses_the_influence(engine, candidates):
    for r in together(engine, candidates, [1], [2], influence=0.8)["results"]:
        assert r["score"] == pytest.approx(0.8 * r["score_a"] + 0.2 * r["score_b"])


def test_minimum_is_the_lower_score_and_ignores_influence(engine, candidates):
    results = together(engine, candidates, [1], [2], strategy="minimum", influence=0.9)
    assert results["influence"] is None
    assert results == together(engine, candidates, [1], [2], strategy="minimum", influence=0.1)
    scores = [r["score"] for r in results["results"]]
    assert scores == sorted(scores, reverse=True)
    for r in results["results"]:
        assert r["score"] == min(r["score_a"], r["score_b"])


def test_minimum_strategy_protects_the_weaker_side():
    # 3 is perfect for A only; 4 is moderately good for both.
    engine = RecommendationEngine([1, 2, 3, 4], unit([[1, 0], [0, 1], [1, 0.05], [0.6, 0.55]]))
    cands = engine.candidate_set([3, 4])
    assert ids(together(engine, cands, [1], [2], influence=0.9)["results"])[0] == 3
    assert ids(together(engine, cands, [1], [2], strategy="minimum")["results"])[0] == 4


def test_identical_profiles_match_fusion_of_the_same_picks(engine, candidates):
    for strategy in ranking.STRATEGIES:
        out = together(engine, candidates, [1], [1], strategy=strategy)
        assert out["profile_similarity"] == pytest.approx(1.0, abs=1e-6) and not out["far_apart"]
        assert ids(out["results"]) == ids(ranking.blend(engine, candidates, [(1, 1)], 20))


def test_opposite_profiles_are_reported_honestly():
    engine = RecommendationEngine([1, 2, 3], unit([[1, 0], [-1, 0.02], [0, 1]]))
    out = together(engine, engine.candidate_set([1, 2, 3]), [1], [2], strategy="minimum")
    assert out["far_apart"] and out["profile_similarity"] < -0.9
    assert min(out["results"][0]["score_a"], out["results"][0]["score_b"]) < 0.1


def test_both_peoples_picks_are_excluded(engine, candidates):
    out = together(engine, candidates, [1, 2], [2, 3], limit=30)
    assert not {1, 2, 3} & set(ids(out["results"]))


def test_profile_is_unit_length_so_varied_taste_does_not_dominate(engine):
    assert np.linalg.norm(ranking.profile(engine, [1, 2, 3, 4, 5])) == pytest.approx(1.0)


@pytest.mark.parametrize("a, b", [([], [1]), ([1], []), ([1, 1], [2])])
def test_invalid_profiles(engine, candidates, a, b):
    with pytest.raises(ranking.InvalidPreference):
        together(engine, candidates, a, b)


def test_picks_that_cancel_out_are_rejected():
    engine = RecommendationEngine([1, 2, 3], unit([[1, 0], [-1, 0], [0, 1]]))
    with pytest.raises(ranking.InvalidPreference, match="cancel"):
        ranking.profile(engine, [1, 2])


def test_unknown_strategy_and_influence(engine, candidates):
    for kwargs in ({"strategy": "x"}, {"influence": 1.5}, {"influence": float("nan")}):
        with pytest.raises(ranking.InvalidPreference):
            together(engine, candidates, [1], [2], **kwargs)


def test_group_ranking_is_deterministic(engine, candidates):
    assert together(engine, candidates, [1], [2]) == together(engine, candidates, [1], [2])
