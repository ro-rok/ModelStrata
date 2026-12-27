import pickle

import numpy as np
import pytest

from app.addons.aniexplorer import graph, ranking
from app.addons.aniexplorer.engine import ModelError, RecommendationEngine, UnknownAnime, top_indices
from app.addons.aniexplorer.service import WEIGHTS_PATH

from .conftest import unit


def test_real_artifact_has_the_documented_shape(real_engine):
    assert (len(real_engine), real_engine.dims) == (17560, 128)
    assert real_engine.matrix.dtype == np.float32
    assert np.isfinite(real_engine.matrix).all()
    assert len(np.unique(real_engine.ids)) == 17560
    assert np.abs(np.linalg.norm(real_engine.matrix, axis=1) - 1).max() < 1e-5


def test_ranking_matches_the_original_implementation_on_the_real_artifact(real_engine):
    """The replaced code: np.argsort(matrix @ vec)[-11:][::-1], the first entry being the query."""
    with open(WEIGHTS_PATH, "rb") as handle:
        weights = pickle.load(handle)
    ids = list(weights)
    matrix = np.array(list(weights.values()))
    everything = real_engine.candidate_set(ids)
    for row in np.random.default_rng(1).choice(len(ids), 100, replace=False):
        old = [ids[i] for i in np.argsort(matrix @ weights[ids[row]])[-11:][::-1]][1:]
        new = [r["anime_id"] for r in graph.neighbours(real_engine, everything, ids[row], 10)]
        assert new == old


@pytest.mark.parametrize("ids, vectors", [
    ([1, 1], [[1, 0], [0, 1]]),                 # duplicate id
    ([1, 2], [[1, 0], [np.nan, 1]]),            # not finite
    ([1, 2], [[1, 0], [3, 4]]),                 # not unit length
    ([1], [[1, 0], [0, 1]]),                    # count mismatch
    ([0, 2], [[1, 0], [0, 1]]),                 # not a positive id
    ([1, 2], [1, 0]),                           # not a matrix
])
def test_invalid_model_data_is_rejected(ids, vectors):
    with pytest.raises(ModelError):
        RecommendationEngine(ids, np.asarray(vectors, dtype=np.float32))


def test_artifact_hash_is_checked_before_unpickling(tmp_path):
    path = tmp_path / "weights.pkl"
    path.write_bytes(pickle.dumps({1: np.array([1.0, 0.0], dtype=np.float32)}))
    with pytest.raises(ModelError, match="verified hash"):
        RecommendationEngine.from_trusted_pickle(path, "0" * 64)
    with pytest.raises(ModelError):
        RecommendationEngine.from_trusted_pickle(tmp_path / "missing.pkl")
    assert len(RecommendationEngine.from_trusted_pickle(path)) == 1


def test_similarity_is_cosine(engine, candidates):
    for result in graph.neighbours(engine, candidates, 5, 10):
        a, b = engine.vectors([5])[0].astype(float), engine.vectors([result["anime_id"]])[0].astype(float)
        assert result["similarity"] == pytest.approx(a @ b / np.linalg.norm(a) / np.linalg.norm(b), abs=1e-6)


def test_ties_break_on_lowest_id_and_order_is_repeatable():
    ids = [30, 10, 20, 40]
    engine = RecommendationEngine(ids, unit([[1, 0], [1, 0], [1, 0], [0, 1]]))
    cands = engine.candidate_set(ids)
    scores = np.array([0.5, 0.5, 0.5 + 1e-9, 0.9])  # equal after rounding
    assert list(cands.ids[top_indices(scores, cands.ids, np.ones(4, bool), 4)]) == [40, 10, 20, 30]
    assert graph.neighbours(engine, cands, 40, 3) == graph.neighbours(engine, cands, 40, 3)


def test_candidate_set_drops_unknown_and_repeated_ids(engine):
    assert list(engine.candidate_set([3, 999, 3, 4]).ids) == [3, 4]


def test_unknown_title(engine, candidates):
    with pytest.raises(UnknownAnime) as error:
        graph.neighbours(engine, candidates, 999, 3)
    assert error.value.anime_id == 999


def test_exclusions_and_limit(engine, candidates):
    results = ranking.blend(engine, candidates, [(1, 1.0)], limit=5, exclude=[2, 3])
    assert len(results) == 5
    assert not {1, 2, 3} & {r["anime_id"] for r in results}
    assert len(ranking.blend(engine, candidates, [(1, 1.0)], limit=1000)) == 59


def test_matrix_is_built_once_and_read_only(engine, candidates):
    matrix = engine.matrix
    ranking.blend(engine, candidates, [(1, 1.0), (2, 1.0)], limit=3)
    assert engine.matrix is matrix
    with pytest.raises(ValueError):
        engine.matrix[0, 0] = 5
