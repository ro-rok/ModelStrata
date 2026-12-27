"""Fitting boundaries, order, splitting, balancing and scoring (no database involved)."""
from unittest import mock

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from app.ml import engine, training
from app.ml.errors import PipelineError
from app.ml.models import SPECS
from app.ml.recipe import parse_recipe
from app.ml.training import prepare, read_target, split_rows, train
from tests.conftest import ALL_MODELS, BALANCE, STEPS, make_table


def recipe(steps=STEPS, target="churn", **extra):
    return parse_recipe({"target": target, "steps": steps, **extra})


def parts(r, df):
    return split_rows(read_target(df, r), r)


# 1. learned preparation uses the training rows only
def test_fitted_values_come_from_training_rows_only():
    df, r = make_table(), recipe()
    train_ids, _ = parts(r, df)
    prepared = prepare(df, r)
    median = df.loc[train_ids, "spend"].median()
    assert prepared.fitted[1].state["spend"] == median
    filled = df.loc[train_ids, ["age", "spend"]].fillna({"spend": median})
    scaler = prepared.fitted[4].state["scaler"]
    np.testing.assert_allclose(scaler.mean_, filled.mean().to_numpy())
    assert not np.allclose(scaler.mean_, df[["age", "spend"]].fillna(df["spend"].median()).mean().to_numpy())


# 2. changing test rows changes nothing that was learned
@pytest.mark.parametrize("steps", [STEPS, STEPS + [BALANCE], [
    {"id": "a", "op": "impute", "method": "mean", "columns": ["spend"]},
    {"id": "b", "op": "skew", "method": "yeojohnson", "columns": ["spend"]},
    {"id": "c", "op": "skew", "method": "boxcox", "columns": ["age"]},
    {"id": "d", "op": "encode", "method": "label", "columns": ["city", "member"]},
    {"id": "e", "op": "scale", "method": "robust", "columns": ["age", "spend", "customer_id"]},
]])
def test_test_rows_cannot_change_what_is_learned(steps):
    df, r = make_table(), recipe(steps)
    _, test_ids = parts(r, df)
    changed = df.copy()
    changed.loc[test_ids, "age"] = changed.loc[test_ids, "age"] * 1000
    changed.loc[test_ids, "spend"] = 1e9
    changed.loc[test_ids, "city"] = "atlantis"

    first, second = train(df, r, ["logistic", "random_forest"]), train(changed, r, ["logistic", "random_forest"])
    probe = make_table(40, seed=99).drop(columns=["churn"])
    for key in first.pipelines:
        np.testing.assert_array_equal(first.pipelines[key].score(probe).scores,
                                      second.pipelines[key].score(probe).scores)
    assert [f.state.keys() for f in prepare(df, r).fitted] == [f.state.keys() for f in prepare(changed, r).fitted]


# 3. no made-up or repeated rows reach evaluation
@pytest.mark.parametrize("method", ["smote", "random_oversample", "random_undersample"])
def test_balancing_changes_training_rows_only(method):
    df = make_table()
    r = recipe(STEPS + [{"id": "s6", "op": "resample", "method": method}])
    _, test_ids = parts(r, df)
    run = train(df, r, ["logistic"])
    ev = run.evaluation
    assert sorted(run.holdout.index) == sorted(test_ids) and ev["test_rows"] == len(test_ids)
    pd.testing.assert_frame_equal(run.holdout, df.loc[sorted(test_ids)])
    assert ev["test_positive"] == int(df.loc[test_ids, "churn"].sum())
    assert abs(ev["test_positive"] / ev["test_rows"] - df["churn"].mean()) < 0.02
    assert run.results[0]["test_rows"] == len(test_ids)
    if method == "smote":
        assert ev["synthetic_rows"] > 0 and ev["train_rows_used"] == ev["train_rows"] + ev["synthetic_rows"]
        assert ev["train_positive_used"] * 2 == ev["train_rows_used"]
    elif method == "random_oversample":
        assert ev["duplicated_rows"] > 0 and ev["synthetic_rows"] == 0
    else:
        assert ev["undersampled_rows"] > 0 and ev["train_rows_used"] < ev["train_rows"]
    resampled = prepare(df, r).resampled
    assert not set(resampled.origin) & set(test_ids)


# 4. ROC-AUC and average precision come from scores, oriented towards the positive class
@pytest.mark.parametrize("key", ALL_MODELS)
def test_ranking_metrics_use_the_models_scores(key):
    df, r = make_table(), recipe()
    run = train(df, r, [key])
    pipeline, result = run.pipelines[key], run.results[0]
    scored = pipeline.score(run.holdout.drop(columns=["churn"]))
    truth = run.holdout.loc[scored.rows, "churn"].to_numpy()
    assert result["metrics"]["roc_auc"] == round(roc_auc_score(truth, scored.scores), 4)
    assert result["metrics"]["average_precision"] == round(average_precision_score(truth, scored.scores), 4)
    assert result["metrics"]["roc_auc"] > 0.5  # a score pointing the wrong way would be below one half
    assert result["score_type"] == ("decision" if key == "svm" else "probability")
    if key != "svm":
        assert ((scored.scores >= 0) & (scored.scores <= 1)).all()
    if key in ("logistic", "naive_bayes"):
        hard = round(roc_auc_score(truth, scored.predicted), 4)
        assert result["metrics"]["roc_auc"] != hard


# 5. which value counts as positive
@pytest.mark.parametrize("values,explicit,expected", [
    ((0, 1), None, "1"), ((False, True), None, "True"), (("No", "Yes"), None, "Yes"),
    (("ham", "spam"), None, "spam"), (("spam", "ham"), None, "ham"), ((0, 1), "0", "0"),
])
def test_positive_class(values, explicit, expected):
    common, rare = values
    df = pd.DataFrame({"x": range(40), "y": [common] * 30 + [rare] * 10})
    target = read_target(df, recipe([], target="y", positive_class=explicit))
    assert target.positive == expected


def test_positive_class_orients_every_metric():
    df = make_table()
    one = train(df, recipe(), ["logistic"]).results[0]
    zero = train(df, recipe(positive_class="0"), ["logistic"]).results[0]
    assert zero["metrics"]["roc_auc"] == one["metrics"]["roc_auc"]
    assert zero["metrics"]["recall"] > one["metrics"]["recall"]  # "0" is the common class
    assert zero["test_positive"] == one["test_rows"] - one["test_positive"]


@pytest.mark.parametrize("column,code", [
    ("city", "TARGET_NOT_BINARY"), ("age", "TARGET_NOT_BINARY"), ("nope", "NO_TARGET"),
])
def test_unsupported_targets_are_refused(column, code):
    with pytest.raises(PipelineError) as caught:
        train(make_table(), recipe([], target=column), ["logistic"])
    assert caught.value.code == code


def test_identifier_can_be_left_out():
    run = train(make_table(), recipe(), ["logistic"])
    assert "customer_id" not in run.pipelines["logistic"].features
    assert "customer_id" not in [c for c, _ in run.pipelines["logistic"].inputs]


# 6. the same recipe and seed give the same result
@pytest.mark.parametrize("key", ALL_MODELS)
def test_same_seed_same_scores(key):
    df, r = make_table(), recipe(STEPS + [BALANCE])
    a, b = train(df, r, [key]), train(df, r, [key])
    assert a.results[0]["metrics"] == b.results[0]["metrics"]
    probe = make_table(50, seed=3).drop(columns=["churn"])
    np.testing.assert_array_equal(a.pipelines[key].score(probe).scores, b.pipelines[key].score(probe).scores)


def test_another_seed_gives_another_split():
    df = make_table()
    a = parts(recipe(split={"seed": 1}), df)[1]
    b = parts(recipe(split={"seed": 2}), df)[1]
    assert sorted(a) != sorted(b)


# 7. steps run in the order given
def test_order_of_steps_is_respected():
    df = make_table()
    impute = {"id": "i", "op": "impute", "method": "median", "columns": ["spend"]}
    log = {"id": "l", "op": "skew", "method": "log", "columns": ["spend"]}
    scale = {"id": "c", "op": "scale", "method": "standard", "columns": ["spend"]}
    a = prepare(df, recipe([impute, log, scale])).train["spend"]
    b = prepare(df, recipe([impute, scale, log])).train["spend"]
    assert abs(a.mean()) < 1e-9 and not np.allclose(a, b)


def test_preview_stops_at_the_requested_step():
    df = make_table()
    prepared = prepare(df, recipe(), upto=1)
    assert "customer_id" not in prepared.train and prepared.train["spend"].isna().any()


# 8 and 9. which combinations work
@pytest.mark.parametrize("method", ["onehot", "ordinal", "label", "binary"])
@pytest.mark.parametrize("scale", ["standard", "minmax", "robust", "maxabs"])
def test_valid_combinations_train(method, scale):
    steps = [
        {"id": "a", "op": "drop_missing_rows", "columns": ["spend"]},
        {"id": "b", "op": "encode", "method": method, "columns": ["city", "member"]},
        {"id": "c", "op": "scale", "method": scale, "columns": ["age", "spend"]},
    ]
    result = train(make_table(), recipe(steps), ["logistic"]).results[0]
    assert "metrics" in result, result.get("error")


@pytest.mark.parametrize("steps,code", [
    ([BALANCE, {"id": "x", "op": "scale", "method": "standard", "columns": ["age"]}], "STEP_ORDER"),
    ([{"id": "x", "op": "scale", "method": "standard", "columns": ["churn"]}], "STEP_TARGET"),
    ([{"id": "x", "op": "scale", "method": "standard", "columns": ["city"]}], "NOT_NUMERIC"),
    ([{"id": "x", "op": "impute", "method": "mean", "columns": ["city"]}], "NOT_NUMERIC"),
    ([{"id": "x", "op": "drop_columns", "columns": ["age"]},
      {"id": "y", "op": "scale", "method": "standard", "columns": ["age"]}], "UNKNOWN_COLUMN"),
    ([{"id": "x", "op": "encode", "method": "onehot", "columns": ["customer_id"]}], "TOO_MANY_CATEGORIES"),
    ([{"id": "x", "op": "impute", "method": "constant", "value": "abc", "columns": ["spend"]}], "BAD_VALUE"),
    ([{"id": "s6", "op": "resample", "method": "smote"}], "NOT_NUMERIC"),
])
def test_invalid_combinations_are_explained(steps, code):
    with pytest.raises(PipelineError) as caught:
        prepare(make_table(), recipe(steps))
    assert caught.value.code == code and caught.value.message


@pytest.mark.parametrize("direction", ["forward", "backward"])
def test_order_dependent_fill_previews_but_does_not_train(direction):
    steps = [{"id": "f", "op": "fill_direction", "method": direction, "columns": ["spend"]}]
    prepared = prepare(make_table(), recipe(steps))
    assert prepared.mode == "all_rows" and prepared.blockers
    with pytest.raises(PipelineError, match="row order"):
        train(make_table(), recipe(steps), ["logistic"])


def test_one_model_failing_does_not_lose_the_others():
    steps = [{"id": "a", "op": "drop_columns", "columns": ["city", "member"]}]  # spend keeps its gaps
    run = train(make_table(), recipe(steps), ["logistic", "xgboost"])
    failed, worked = run.results
    assert "missing values" in failed["error"] and "metrics" in worked
    assert list(run.pipelines) == ["xgboost"]


def test_dropped_test_rows_are_reported_not_scored():
    steps = STEPS[:1] + [{"id": "d", "op": "drop_missing_rows", "columns": ["spend"]}] + STEPS[2:4]
    df = make_table()
    run = train(df, recipe(steps), ["logistic"])
    missing = int(run.holdout["spend"].isna().sum())
    assert missing and run.results[0]["test_rows_unscored"] == missing
    assert run.results[0]["test_rows"] == len(run.holdout) - missing


# 12 (core). scoring the held-out rows again gives the reported numbers
def test_every_model_reproduces_its_evaluation_from_raw_rows():
    df = make_table()
    run = train(df, recipe(STEPS + [BALANCE]), ALL_MODELS)
    assert set(run.pipelines) == set(SPECS)
    for result in run.results:
        scored = run.pipelines[result["model_type"]].score(run.holdout.drop(columns=["churn"]))
        truth = run.holdout.loc[scored.rows, "churn"].to_numpy()
        assert result["metrics"]["accuracy"] == round(float((scored.predicted == truth).mean()), 4)
        assert result["metrics"]["roc_auc"] == round(roc_auc_score(truth, scored.scores), 4)


# 10 and 11. prediction fits and resamples nothing
def test_scoring_never_fits_or_resamples():
    run = train(make_table(), recipe(STEPS + [BALANCE]), ALL_MODELS)
    probe = make_table(25, seed=5).drop(columns=["churn"])
    boom = mock.Mock(side_effect=AssertionError("fitting during prediction"))
    with mock.patch.object(engine, "fit_step", boom), mock.patch.object(training, "_resample", boom):
        for pipeline in run.pipelines.values():
            targets = [pipeline.estimator] + [f.state["scaler"] for f in pipeline.steps if "scaler" in f.state]
            with mock.patch.multiple(type(pipeline.estimator), fit=boom):
                for target in targets[1:]:
                    target.fit = target.partial_fit = boom
                scored = pipeline.score(probe)
                for target in targets[1:]:
                    del target.fit, target.partial_fit
            assert len(scored.rows) == len(probe)
    boom.assert_not_called()


@pytest.mark.parametrize("key", ALL_MODELS)
def test_missing_values_are_refused_unless_the_model_reads_them(key):
    steps = [{"id": "a", "op": "drop_columns", "columns": ["city", "member"]}]  # spend keeps its gaps
    result = train(make_table(), recipe(steps), [key]).results[0]
    if SPECS[key].allows_missing:
        assert "metrics" in result
    else:
        assert "missing values" in result["error"]


def test_row_limits_refuse_only_what_they_cover(monkeypatch):
    monkeypatch.setattr(training, "MAX_SVM_ROWS", 10)
    svm, logistic = train(make_table(), recipe(), ["svm", "logistic"]).results
    assert "limited to 10 training rows" in svm["error"] and "metrics" in logistic
    monkeypatch.setattr(training, "MAX_TRAIN_ROWS", 10)
    assert "over the limit of 10" in train(make_table(), recipe(), ["logistic"]).results[0]["error"]
    with pytest.raises(PipelineError) as caught:
        prepare(make_table(), recipe(STEPS + [BALANCE]))
    assert caught.value.code == "TOO_LARGE"
