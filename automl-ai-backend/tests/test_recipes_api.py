"""Recipe saving, inspection, export and import, plus the other endpoints the app relies on."""
import json

import pytest

from app import config, store
from tests.conftest import BALANCE, STEPS, Api, csv_bytes, make_table


def test_upload_reports_the_table(api):
    info = api.info
    assert info["row_count"] == 300 and info["column_count"] == 6 and info["suggested_target"] == "churn"
    spend = next(c for c in info["schema"] if c["column"] == "spend")
    assert spend["inferred_type"] == "numerical" and spend["null_count"] > 0


def test_xlsx_upload(client, tmp_path):
    path = tmp_path / "t.xlsx"
    make_table(30).to_excel(path, index=False)
    response = client.post("/upload/file", files={"file": ("t.xlsx", path.read_bytes(), "application/octet-stream")})
    assert response.status_code == 200 and response.json()["row_count"] == 30


# 21
def test_recipe_round_trip(api, client):
    api.set_recipe(STEPS + [BALANCE], positive_class="1", split={"test_size": 0.25, "seed": 5})
    first = api.train(["logistic", "xgboost"])
    exported = api.get("/recipe/export", models="logistic,xgboost").json()
    assert exported["format"] == "automatedml-recipe" and exported["models"] == ["logistic", "xgboost"]

    other = Api(client, make_table())
    imported = other.post("/recipe/import", json={"document": exported})
    assert imported.status_code == 200, imported.text
    assert imported.json()["recipe"] == api.get("/recipe").json()["recipe"]
    assert imported.json()["hash"] == api.get("/recipe").json()["hash"]
    second = other.train(exported["models"])
    assert [r["metrics"] for r in second["results"]] == [r["metrics"] for r in first["results"]]
    assert other.get("/recipe/export", models="logistic,xgboost").json() == exported


def test_export_holds_no_data_and_no_learned_values(client):
    table = make_table()
    table["city"] = table["city"].map({"north": "secretville", "south": "hidden-town", "east": "x"})
    api = Api(client, table, name="private-customers.csv")
    api.set_recipe(STEPS + [BALANCE])
    api.train(["logistic"])
    text = api.get("/recipe/export").text
    for forbidden in ("secretville", "hidden-town", "private-customers", api.id, api.info["session_token"],
                      str(table["age"].iloc[0]), str(table["spend"].median())):
        assert forbidden not in text
    document = json.loads(text)
    assert set(document) == {"format", "recipe_version", "target", "positive_class", "split", "steps",
                             "required_columns", "models"}
    assert all(set(c) == {"name", "kind"} for c in document["required_columns"])


# 22
@pytest.mark.parametrize("mutate,code", [
    (lambda d: d.update(recipe_version=2), "UNSUPPORTED_RECIPE_VERSION"),
    (lambda d: d.update(format="something-else"), "INVALID_RECIPE"),
    (lambda d: d.update(extra="field"), "INVALID_RECIPE"),
    (lambda d: d["steps"].append({"id": "z", "op": "run_python", "code": "1"}), "INVALID_RECIPE"),
    (lambda d: d["steps"][1].update(method="magic"), "INVALID_RECIPE"),
    (lambda d: d["steps"][1].update(value=3), "INVALID_RECIPE"),
    (lambda d: d["split"].update(test_size=0.9), "INVALID_RECIPE"),
    (lambda d: d["split"].update(seed=-1), "INVALID_RECIPE"),
    (lambda d: d.update(models=["neural_net"]), "INVALID_RECIPE"),
    (lambda d: d["steps"][1].update(id="s1"), "INVALID_RECIPE"),
    (lambda d: d["required_columns"].append({"name": "income", "kind": "numeric"}), "INCOMPATIBLE_DATASET"),
    (lambda d: d["required_columns"][0].update(kind="text"), "INCOMPATIBLE_DATASET"),
    (lambda d: d.update(target="income"), "INCOMPATIBLE_DATASET"),
])
def test_bad_recipe_files_are_refused(api, mutate, code):
    api.set_recipe(STEPS)
    document = api.get("/recipe/export").json()
    api.set_recipe([])
    mutate(document)
    response = api.post("/recipe/import", json={"document": document})
    assert response.status_code == 422, response.text
    assert response.json()["detail"]["error"] == code
    assert api.get("/recipe").json()["recipe"]["steps"] == []  # the saved recipe is untouched


def test_stale_revision_and_invalid_save(api):
    first = api.set_recipe(STEPS)
    body = {"recipe": {"target": "churn", "steps": []}, "expected_revision": first["revision"] - 1}
    assert api.put("/recipe", json=body).status_code == 409
    broken = {"recipe": {"target": "churn", "steps": [STEPS[4] | {"columns": ["city"]}]}}
    response = api.put("/recipe", json=broken)
    assert response.status_code == 422 and response.json()["detail"]["step_id"] == "s5"
    assert api.get("/recipe").json()["recipe"]["steps"] == api.get("/recipe").json()["recipe"]["steps"]
    assert len(api.get("/recipe").json()["recipe"]["steps"]) == 5


def test_removing_a_step_reports_what_breaks(api):
    api.set_recipe(STEPS)
    without_encoding = [s for s in STEPS if s["id"] != "s3"]
    report = api.post("/recipe/validate", json={"recipe": {"target": "churn", "steps": without_encoding}}).json()
    assert report["ok"] and not report["trainable"] and "city" in report["blockers"][0]["message"]
    without_impute = [s for s in STEPS if s["id"] != "s2"] + [BALANCE]
    report = api.post("/recipe/validate", json={"recipe": {"target": "churn", "steps": without_impute}}).json()
    assert not report["ok"] and report["errors"][0]["step_id"] == "s6"  # balancing now meets a gap
    assert api.get("/recipe").json()["recipe"]["steps"] == api.get("/recipe").json()["recipe"]["steps"]


def test_inspection_shows_each_step(api):
    api.set_recipe(STEPS + [BALANCE])

    def look(index, **extra):
        response = api.post("/recipe/inspect", json={"step_index": index, "limit": 5, **extra})
        assert response.status_code == 200, response.text
        body = response.json()
        return body, {p["name"]: p for p in body["partitions"]}

    dropped, parts = look(0)
    assert dropped["columns_removed"] == ["customer_id"] and parts["train"]["rows_after"] == 240
    filled, parts = look(1)
    assert parts["train"]["missing_before"] > 0 == parts["train"]["missing_after"]
    assert parts["test"]["missing_after"] == 0 and filled["changed_cells"]["spend"] == filled["sample_total"]
    assert all(r["before"]["spend"] is None and r["after"]["spend"] is not None for r in filled["sample"])
    encoded, _ = look(2)
    assert encoded["columns_added"] == ["city_east", "city_north", "city_south"]
    balanced, parts = look(5, limit=100)
    assert parts["train"]["classes_after"]["positive"] == parts["train"]["classes_after"]["negative"]
    assert parts["test"]["rows_before"] == parts["test"]["rows_after"] == 60
    assert balanced["synthetic_rows"] > 0 and {r["status"] for r in balanced["sample"]} == {"synthetic"}
    assert all(r["row"] is None and r["before"] is None for r in balanced["sample"])
    assert api.post("/recipe/inspect", json={"step_index": 30}).status_code == 422


def test_step_order_error(api):
    response = api.put("/recipe", json={"recipe": {"target": "churn", "steps": [BALANCE, STEPS[0]]}})
    assert response.status_code == 422 and response.json()["detail"]["error"] == "STEP_ORDER"


def test_order_dependent_fill_is_refused_for_training(api):
    api.set_recipe([{"id": "f", "op": "fill_direction", "method": "forward", "columns": ["spend"]}])
    response = api.post("/train", json={"models": ["logistic"]})
    assert response.status_code == 422 and "row order" in response.json()["detail"]["message"]
    assert api.get("/recipe/data.csv").status_code == 200


# 25. a changed target leaves nothing of the old one behind
def test_correct_after_changing_the_target(api):
    api.set_recipe(STEPS + [BALANCE])
    api.train(["logistic"])
    old_model = api.model_id("logistic")
    api.set_recipe([], target="churn")
    assert api.put("/session/target", json={"target_column": "member"}).status_code == 200
    assert api.get("/session/state").json()["dataset"]["target_column"] == "member"
    api.set_recipe([STEPS[0], STEPS[1], STEPS[2], BALANCE], target="member")
    status = api.train(["logistic"])
    assert status["status"] == "completed", status
    ev = status["evaluation"]
    assert ev["target"] == "member" and ev["positive_class"] == "yes"
    assert ev["test_positive"] > 0 and ev["test_rows"] == 60
    inputs = [c["name"] for c in api.get("/predict/models").json()["models"][0]["inputs"]]
    assert "churn" in inputs and "member" not in inputs
    assert api.predict(old_model, csv_bytes(make_table(5))).status_code == 410


@pytest.mark.parametrize("target", ["city", "age"])
def test_unsupported_target_is_explained(api, target):
    assert api.put("/session/target", json={"target_column": target}).status_code == 200
    response = api.post("/train", json={"models": ["logistic"]})
    assert response.status_code == 422 and response.json()["detail"]["error"] == "TARGET_NOT_BINARY"


@pytest.mark.parametrize("body,status", [
    ({"models": []}, 422), ({"models": ["nope"]}, 422), ({"models": ["logistic"], "test_size": 0.9}, 422),
    ({"models": ["logistic"], "hyperparameters": {"C": 3}}, 422),
    ({"models": [{"type": "logistic", "hyperparameters": {"C": 3}}]}, 422),
])
def test_training_requests_are_checked(api, body, status):
    api.set_recipe(STEPS)
    assert api.post("/train", json=body).status_code == status


def test_a_run_with_no_trained_model_fails_and_keeps_earlier_ones(api):
    api.set_recipe([STEPS[0], STEPS[2], STEPS[3]])  # spend keeps its gaps
    assert api.train(["xgboost"])["status"] == "completed"
    kept = api.model_id("xgboost")
    status = api.train(["logistic"])
    assert status["status"] == "failed" and "missing values" in status["error"]["message"]
    assert api.model_id("xgboost") == kept


# 26. other endpoints keep working
def test_summary_rows_state_and_catalog(api):
    summary = api.get("/eda/summary").json()
    assert summary["row_count"] == 300 and "age" in summary["numerical_summary"]
    assert summary["missing_values"]["spend"]["count"] > 0 and summary["correlation_columns"]
    page = api.get("/data/rows", offset=10, limit=5).json()
    assert [r["row"] for r in page["rows"]] == [10, 11, 12, 13, 14]
    assert api.get("/data/rows", limit=5000).status_code == 422
    assert api.post("/session/extend", json={"days": 2}).status_code == 200
    models = api.client.get("/train/models").json()["models"]
    assert [m["key"] for m in models][0] == "logistic" and len(models) == 8
    assert api.client.get("/ping").json() == {"status": "ok"}
    assert api.client.get("/health").json()["status"] == "healthy"


def test_pdf_report(api):
    api.set_recipe(STEPS + [BALANCE])
    api.train(["logistic", "svm"])
    response = api.post("/export/pdf", json={})
    assert response.status_code == 200 and response.content.startswith(b"%PDF")


@pytest.mark.parametrize("path", ["/export/notebook", "/user/history", "/clean/reset", "/transform/apply",
                                  "/pipeline/data", "/graph/correlation"])
def test_removed_routes_are_gone(client, path):
    assert client.post(path).status_code == 404 and client.get(path).status_code == 404


def test_client_cannot_write_session_state(api):
    assert api.put("/session/state", json={}).status_code == 405


@pytest.mark.skipif(not config.ANIEXPLORER_ENABLED, reason="uses an AniExplorer route")
def test_anime_search_is_optional(client):
    assert client.get("/aniexplorer/").status_code == 200
    response = client.post("/aniexplorer/find_similar", json={"anime_name": "x", "media_type": "anime"})
    assert response.status_code == 503


def test_session_missing_raw_file_asks_for_reupload(api):
    from app.utils import mongodb_client as db

    store.sessions.clear()
    db._datasets.delete_many({"session_id": api.id})
    response = api.get("/session/state")
    assert response.status_code == 409 and response.json()["detail"]["error"] == "RAW_DATA_UNAVAILABLE"


def test_session_from_an_earlier_version_cannot_be_opened(client):
    from app.utils import mongodb_client as db

    db._sessions.insert_one({"session_id": "old", "expires_at": db.new_expiry(), "state": {}})
    response = client.get("/session/state", params={"session_id": "old"}, headers={"X-Session-Token": "x"})
    assert response.status_code == 404


def test_rate_limit(client, monkeypatch):
    # A small allowance, so that refills during a slow run cannot change the outcome.
    monkeypatch.setattr(config, "RATE_LIMIT_OTHER_PER_SESSION", 5)
    codes = [client.get("/train/models", params={"session_id": "s"}).status_code for _ in range(40)]
    assert 429 in codes


def test_large_json_body_refused(api):
    response = api.post("/recipe/import", json={"document": {"format": "x" * 400_000}})
    assert response.status_code == 413
