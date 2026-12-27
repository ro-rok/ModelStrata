"""The stroke case study: what the two orders do, what the audit finds, and what the API and the record hold."""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app import case_studies, config, sessions, store
from app.case_studies.stroke import experiment
from app.ml.audit import audit, findings
from app.ml.errors import PipelineError
from app.ml.recipe import parse_document, parse_recipe, recipe_hash
from app.ml.training import prepare, read_target, split_rows, train
from experiments import stroke_case_study as benchmark
from tests.conftest import STEPS, Api, make_table

SLUG = "stroke-leakage"
ROOT = Path(__file__).resolve().parents[2]
SAMPLE = ROOT / "automl-ai-frontend" / "public" / "sample" / "stroke.csv"
RECORD = json.loads((case_studies.folder(SLUG) / "benchmark.v1.json").read_text())


@pytest.fixture(scope="module")
def stroke():
    return experiment.load_data()


def document(name):
    return case_studies.recipe_document(SLUG, name)


def ordinary_order(steps):
    """The correction the app applies: nothing before the split, balancing last."""
    moved = [{k: v for k, v in s.items() if k != "before_split"} for s in steps]
    return [s for s in moved if s["op"] != "resample"] + [s for s in moved if s["op"] == "resample"]


# --- order and the audit ---------------------------------------------------------------------------------------

def test_corrected_recipe_splits_first_and_balances_last():
    recipe = experiment.recipe("corrected", 42)
    assert not any(s.before_split for s in recipe.steps)
    assert recipe.steps[-1].op == "resample"
    assert audit(recipe)["passed"]


def test_the_audit_names_the_leaking_steps():
    found = audit(experiment.recipe("incorrect", 42))
    assert not found["passed"]
    assert [(f["step_id"], f["code"], f["severity"]) for f in found["findings"]] == [
        ("fill-bmi", "LEAKAGE_FIT_BEFORE_SPLIT", "moderate"),
        ("encode", "LEAKAGE_FIT_BEFORE_SPLIT", "moderate"),
        ("balance", "LEAKAGE_BALANCE_BEFORE_SPLIT", "critical"),
    ]
    assert "cannot see" in found["scope"]


def test_correcting_the_order_gives_the_corrected_recipe():
    assert ordinary_order(document("incorrect")["steps"]) == document("corrected")["steps"]


@pytest.mark.parametrize("method", ["smote", "random_oversample", "random_undersample"])
def test_any_balancing_before_the_split_is_critical(method):
    recipe = parse_recipe({"target": "y", "steps": [
        {"id": "b", "op": "resample", "method": method, "before_split": True}]})
    assert [f["severity"] for f in findings(recipe)] == ["critical"]


def test_steps_that_learn_nothing_are_not_called_leakage():
    recipe = parse_recipe({"target": "y", "steps": [
        {"id": "d", "op": "drop_columns", "columns": ["a"], "before_split": True},
        {"id": "c", "op": "impute", "method": "constant", "value": 0, "columns": ["b"], "before_split": True},
        {"id": "e", "op": "encode", "method": "binary", "columns": ["m"], "before_split": True}]})
    assert audit(recipe)["passed"]


def test_recipes_without_the_flag_are_written_as_before():
    recipe = parse_recipe({"target": "churn", "steps": STEPS})
    assert not any("before_split" in s for s in recipe.model_dump(mode="json")["steps"])


def test_a_leaking_recipe_is_never_prepared_or_trained(stroke):
    leaking = experiment.recipe("incorrect", 42)
    for run in (lambda: prepare(stroke, leaking), lambda: train(stroke, leaking, ["logistic"])):
        with pytest.raises(PipelineError) as raised:
            run()
        assert raised.value.code == "LEAKAGE_BALANCE_BEFORE_SPLIT" and raised.value.step_id == "balance"


# --- the corrected pipeline learns from training rows only -----------------------------------------------------

def test_everything_fitted_comes_from_the_training_rows(stroke):
    recipe = experiment.recipe("corrected", 42)
    train_ids, test_ids = split_rows(read_target(stroke, recipe), recipe)
    done = prepare(stroke, recipe)
    fitted = {f.step.id: f.state for f in done.fitted}
    train_rows = stroke.loc[sorted(train_ids)]
    assert fitted["fill-bmi"]["bmi"] == pytest.approx(train_rows["bmi"].median())
    np.testing.assert_allclose(fitted["scale"]["scaler"].mean_[0], train_rows["age"].mean())

    # Change every test row beyond recognition: nothing that was learned may move.
    changed = stroke.copy()
    changed.loc[test_ids, ["age", "avg_glucose_level", "bmi"]] = 10_000.0
    changed.loc[test_ids, "work_type"] = "never-seen"
    again = prepare(changed, recipe)
    state = {f.step.id: f.state for f in again.fitted}
    assert state["fill-bmi"] == fitted["fill-bmi"] and state["encode"] == fitted["encode"]
    np.testing.assert_array_equal(state["scale"]["scaler"].mean_, fitted["scale"]["scaler"].mean_)
    pd.testing.assert_frame_equal(again.resampled.x, done.resampled.x)


def test_balancing_touches_training_rows_only_and_the_holdout_is_the_file(stroke):
    recipe = experiment.recipe("corrected", 42)
    _, test_ids = split_rows(read_target(stroke, recipe), recipe)
    run = train(stroke, recipe, ["logistic"])
    pd.testing.assert_frame_equal(run.holdout, stroke.loc[sorted(test_ids)])
    ev = run.evaluation
    assert ev["synthetic_rows"] > 0 and ev["test_rows"] == len(test_ids)
    assert ev["test_positive"] == int(stroke.loc[test_ids, "stroke"].sum())
    done = prepare(stroke, recipe)
    assert len(done.test) == len(test_ids)
    assert not {row for row in done.resampled.origin if row is not None} & set(test_ids)


# --- the faulty order, run on purpose and kept apart -----------------------------------------------------------

def test_the_faulty_order_tests_on_synthetic_rows(stroke):
    reported, composition = experiment.contaminated(stroke, 42, ["logistic"])
    test = composition["test"]
    assert test["synthetic"] == test["synthetic_positive"] > 0.9 * test["positive"]
    assert abs(test["positive"] - test["negative"]) <= 1
    assert set(reported) == {"logistic"}


def test_the_like_for_like_run_never_sees_the_test_rows(stroke, monkeypatch):
    seen = []
    real = experiment._faulty_order
    monkeypatch.setattr(experiment, "_faulty_order", lambda df, plan: seen.append(set(df.index)) or real(df, plan))
    experiment.untouched(stroke, 3, ["logistic"])
    recipe = experiment.recipe("corrected", 3)
    _, test_ids = split_rows(read_target(stroke, recipe), recipe)
    assert seen and not seen[0] & set(test_ids)


# --- the record ------------------------------------------------------------------------------------------------

def test_the_server_copy_of_the_data_is_the_sample_and_matches_the_record(stroke):
    raw = (case_studies.folder(SLUG) / "stroke.csv").read_bytes()
    assert raw == SAMPLE.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == RECORD["data"]["sha256"]
    pd.testing.assert_frame_equal(stroke, sessions.parse_file(raw, "stroke.csv"))


def test_the_web_app_carries_the_same_record_and_recipes():
    web = json.loads((ROOT / "automl-ai-frontend" / "src" / "cases" / "stroke.v1.json").read_text())
    assert web == RECORD
    for name in case_studies.PIPELINES:
        assert RECORD["pipelines"][name]["recipe"] == document(name)
        assert RECORD["pipelines"][name]["audit"] == audit(parse_document(document(name)).recipe())


def test_the_recorded_reference_run_can_be_reproduced(stroke):
    keys = ["logistic", "random_forest"]
    fresh = benchmark.one_seed(stroke, RECORD["config"]["reference_seed"], keys)
    for key in keys:
        for order in benchmark.ORDERS:
            saved = RECORD["results"][key][order]["reference"]
            assert benchmark.differences(saved, fresh["models"][key][order]) == []
    assert benchmark.differences(RECORD["composition"], fresh["composition"]) == []


def test_the_record_shows_the_illusion():
    forest = RECORD["results"]["random_forest"]
    assert forest["contaminated"]["mean"]["roc_auc"] > 0.98
    assert 0.74 < forest["corrected"]["mean"]["roc_auc"] < 0.84
    assert len(RECORD["results"]) == 8 and len(RECORD["config"]["seeds"]) >= 5


# --- the API ---------------------------------------------------------------------------------------------------

def test_catalog_and_record(client):
    listed = client.get("/case-studies").json()["case_studies"]
    assert [c["slug"] for c in listed] == [SLUG] and listed[0]["benchmark_version"] == RECORD["benchmark_version"]
    assert client.get(f"/case-studies/{SLUG}").json() == RECORD
    assert client.get("/case-studies/nothing").status_code == 404


def test_recipe_files_are_served_and_the_faulty_one_is_labelled(client):
    for name in case_studies.PIPELINES:
        response = client.get(f"/case-studies/{SLUG}/recipes/{name}")
        assert response.json() == document(name)
        assert ("educational-only" in response.headers["content-disposition"]) == (name == "incorrect")
    assert client.get(f"/case-studies/{SLUG}/recipes/other").status_code == 404


def test_audit_endpoint(client):
    recipe = parse_document(document("incorrect")).recipe().model_dump(mode="json")
    found = client.post("/case-studies/audit", json={"recipe": recipe}).json()
    assert not found["passed"] and found["findings"][-1]["step_id"] == "balance"
    assert client.post("/case-studies/audit", json={"recipe": {"steps": [{"op": "magic"}]}}).status_code == 422


def test_live_run_is_labelled_bounded_and_keeps_nothing(client):
    response = client.post(f"/case-studies/{SLUG}/live", json={"seed": 42})
    assert response.status_code == 200, response.text
    run = response.json()
    assert run["source"] == "live" and run["model"] == "random_forest"
    assert run["contaminated"]["metrics"]["roc_auc"] > 0.98 > 0.85 > run["corrected"]["metrics"]["roc_auc"]
    assert run["test"]["contaminated"]["synthetic"] > 0 and run["test"]["corrected"]["synthetic"] == 0
    assert not store.sessions._items and not store.models._items
    assert client.post(f"/case-studies/{SLUG}/live", json={"seed": -1}).status_code == 422
    assert client.post(f"/case-studies/{SLUG}/live", json={"seed": 1, "models": ["svm"]}).status_code == 422


def test_reading_and_auditing_load_no_training_libraries():
    code = ("import os, sys, mongomock, pymongo; pymongo.MongoClient = mongomock.MongoClient;"
            "os.environ['MONGODB_URI'] = 'mongodb://localhost:27017/test';"
            "from fastapi.testclient import TestClient; from app.main import app; c = TestClient(app);"
            f"assert c.get('/case-studies/{SLUG}').status_code == 200;"
            "assert c.post('/case-studies/audit', json={'recipe': {}}).status_code == 200;"
            "print([m for m in ('sklearn', 'xgboost', 'lightgbm', 'imblearn') if m in sys.modules])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT / "automl-ai-backend")
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().splitlines()[-1] == "[]"


# --- import and export in a session ----------------------------------------------------------------------------

def test_the_corrected_recipe_imports_trains_and_exports_unchanged(client, stroke):
    api = Api(client, stroke, name="stroke.csv")
    imported = api.post("/recipe/import", json={"document": document("corrected")})
    assert imported.status_code == 200, imported.text
    assert imported.json()["report"]["leakage"] == []
    assert imported.json()["hash"] == recipe_hash(parse_document(document("corrected")).recipe())
    done = api.train(["random_forest"])
    assert done["status"] == "completed"
    saved = RECORD["results"]["random_forest"]["corrected"]["reference"]["metrics"]
    assert done["results"][0]["metrics"]["roc_auc"] == pytest.approx(saved["roc_auc"], abs=0.0015)
    exported = api.get("/recipe/export", models=",".join(document("corrected")["models"])).json()
    assert exported == document("corrected")


def test_the_faulty_recipe_can_be_checked_but_not_saved(client, stroke):
    api = Api(client, stroke, name="stroke.csv")
    before = api.get("/recipe").json()["recipe"]
    recipe = parse_document(document("incorrect")).recipe().model_dump(mode="json")

    checked = api.post("/recipe/validate", json={"recipe": recipe}).json()
    assert not checked["ok"] and not checked["trainable"]
    assert [f["step_id"] for f in checked["leakage"]] == ["fill-bmi", "encode", "balance"]
    for response in (api.put("/recipe", json={"recipe": recipe}),
                     api.post("/recipe/import", json={"document": document("incorrect")})):
        assert response.status_code == 422
        assert response.json()["detail"]["error"] == "LEAKAGE_BALANCE_BEFORE_SPLIT"
    assert api.get("/recipe").json()["recipe"] == before


def test_live_run_has_its_own_time_limit(client, monkeypatch):
    def slow(seed):
        time.sleep(0.4)
        return {"seed": seed}

    monkeypatch.setattr(experiment, "live", slow)
    monkeypatch.setattr(config, "REQUEST_TIMEOUT_DEFAULT", 0.05)
    assert client.post("/case-studies/stroke-leakage/live", json={}).status_code == 200

    monkeypatch.setattr(config, "LIVE_RUN_TIMEOUT", 0.05)
    refused = client.post("/case-studies/stroke-leakage/live", json={})
    assert refused.status_code == 504 and refused.json()["detail"]["error"] == "REQUEST_TIMEOUT"


def test_a_leak_is_reported_on_any_table(client):
    api = Api(client, make_table())
    steps = [dict(STEPS[1], before_split=True)]
    response = api.put("/recipe", json={"recipe": {"target": "churn", "steps": steps}})
    assert response.json()["detail"]["error"] == "LEAKAGE_FIT_BEFORE_SPLIT"
