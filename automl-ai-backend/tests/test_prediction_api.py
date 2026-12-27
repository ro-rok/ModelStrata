"""Prediction Studio through the API: file validation, scoring, identifiers, export and model lifetime."""
import csv
import io
from unittest import mock

import pytest
from sklearn.metrics import roc_auc_score

from app import config, store
from app.ml import engine, training
from tests.conftest import ALL_MODELS, BALANCE, STEPS, Api, csv_bytes, make_table


@pytest.fixture
def trained(api):
    api.set_recipe(STEPS + [BALANCE])
    status = api.train(ALL_MODELS)
    assert status["status"] == "completed", status
    assert all("metrics" in r for r in status["results"]), status["results"]
    api.results = {r["model_type"]: r for r in status["results"]}
    return api


def new_rows(n=20, seed=11):
    return make_table(n, seed=seed).drop(columns=["churn"])


# 13. every classifier trains and predicts
@pytest.mark.parametrize("key", ALL_MODELS)
def test_each_classifier_predicts(trained, key):
    body = trained.predict(trained.model_id(key), csv_bytes(new_rows())).json()
    assert body["summary"] == {**body["summary"], "rows": 20, "scored": 20, "not_scored": 0}
    assert body["score_type"] == ("decision" if key == "svm" else "probability")
    assert {r["label"] for r in body["rows"]} <= {"0", "1"}


# 12. the held-out rows, downloaded and uploaded again, give the reported scores
@pytest.mark.parametrize("key", ALL_MODELS)
def test_holdout_roundtrip_reproduces_the_scores(trained, key):
    model_id = trained.model_id(key)
    download = trained.get(f"/predict/{model_id}/holdout.csv")
    assert download.status_code == 200
    truth = {i + 1: int(r["churn"]) for i, r in enumerate(csv.DictReader(io.StringIO(download.text)))}
    body = trained.predict(model_id, download.content).json()
    scored = [r for r in body["rows"] if r["status"] == "scored"]
    y = [truth[r["row"]] for r in scored]
    metrics = trained.results[key]["metrics"]
    assert len(scored) == trained.results[key]["test_rows"]
    assert round(roc_auc_score(y, [r["score"] for r in scored]), 4) == metrics["roc_auc"]
    assert round(sum(int(r["positive"]) == t for r, t in zip(scored, y)) / len(y), 4) == metrics["accuracy"]


# 10 and 11. a prediction request fits and resamples nothing
def test_prediction_request_never_fits(trained):
    boom = mock.Mock(side_effect=AssertionError("fitted during prediction"))
    with mock.patch.object(engine, "fit_step", boom), mock.patch.object(training, "fit_step", boom), \
            mock.patch.object(training, "_resample", boom):
        for key in ALL_MODELS:
            pipeline = store.models.get(trained.id, trained.model_id(key)).pipeline
            with mock.patch.object(type(pipeline.estimator), "fit", boom):
                body = trained.predict(trained.model_id(key), csv_bytes(new_rows(13))).json()
            assert body["summary"]["rows"] == len(body["rows"]) == 13
    boom.assert_not_called()


# 14
def test_missing_required_column_is_refused(trained):
    response = trained.predict(trained.model_id("logistic"), csv_bytes(new_rows().drop(columns=["age"])))
    assert response.status_code == 422
    assert response.json()["detail"]["error"] == "MISSING_COLUMNS" and "age" in response.json()["detail"]["message"]


# 15 and 16
def test_extra_and_reordered_columns(trained):
    model = trained.model_id("random_forest")
    plain = trained.predict(model, csv_bytes(new_rows())).json()
    table = new_rows().assign(notes="hello")
    shuffled = trained.predict(model, csv_bytes(table[table.columns[::-1]])).json()
    assert [r["score"] for r in plain["rows"]] == [r["score"] for r in shuffled["rows"]]
    assert set(shuffled["summary"]["ignored_columns"]) == {"notes", "customer_id"}


def test_dropped_column_is_not_required(trained):
    body = trained.predict(trained.model_id("logistic"), csv_bytes(new_rows().drop(columns=["customer_id"]))).json()
    assert body["summary"]["scored"] == 20 and body["id_columns"] == []


# 17
def test_wrong_types(trained):
    model = trained.model_id("logistic")
    table = new_rows().astype({"age": object})
    table.loc[2, "age"] = "old"
    body = trained.predict(model, csv_bytes(table)).json()
    bad = body["rows"][2]
    assert bad["status"] == "not_scored" and "age" in bad["reason"] and body["summary"]["scored"] == 19
    table["age"] = "old"
    response = trained.predict(model, csv_bytes(table))
    assert response.status_code == 422 and response.json()["detail"]["error"] == "WRONG_TYPE"


# 18
def test_unseen_category_is_scored_with_a_note(trained):
    table = new_rows()
    table.loc[0, "city"] = "west"
    body = trained.predict(trained.model_id("logistic"), csv_bytes(table)).json()
    first = body["rows"][0]
    assert first["status"] == "scored" and any("not seen" in n for n in first["notes"])
    assert body["summary"]["rows_with_notes"] == 1


# 19
@pytest.mark.parametrize("contents,name,status,code", [
    (b"", "a.csv", 422, "EMPTY_FILE"),
    (b"age,spend,city,member\n", "a.csv", 422, "EMPTY_FILE"),
    (b"\x00\x01\x02", "a.csv", 422, "INVALID_CSV"),
    (b"age,age\n1,2\n", "a.csv", 422, "DUPLICATE_COLUMNS"),
    (b'age,spend\n"1,2\n', "a.csv", 422, None),
    (b"age\n1\n", "a.pkl", 415, "INVALID_FILE_FORMAT"),
])
def test_bad_prediction_files(trained, contents, name, status, code):
    response = trained.predict(trained.model_id("logistic"), contents, name=name)
    assert response.status_code == status, response.text
    if code:
        assert response.json()["detail"]["error"] == code


def test_prediction_size_limits(trained, monkeypatch):
    model = trained.model_id("logistic")
    monkeypatch.setattr("app.ml.inference.MAX_PREDICT_ROWS", 5)
    response = trained.predict(model, csv_bytes(new_rows(6)))
    assert response.status_code == 413 and response.json()["detail"]["error"] == "TOO_MANY_ROWS"
    response = trained.predict(model, b"a\n" + b"1\n" * (config.MAX_PREDICT_BYTES // 2 + 40_000))
    assert response.status_code == 413


@pytest.mark.parametrize("contents,name,status", [
    (b"", "a.csv", 422), (b"a,b\n", "a.csv", 422), (b"a,b\n1,2", "a.exe", 415),
    (b"\x00\x00", "a.csv", 422), (b"not a zip", "a.xlsx", 422),
])
def test_bad_uploads(client, contents, name, status):
    response = client.post("/upload/file", files={"file": (name, contents, "text/csv")})
    assert response.status_code == status, response.text


def test_oversized_upload(client, monkeypatch):
    monkeypatch.setattr(config, "MAX_UPLOAD_BYTES", 1000)
    response = client.post("/upload/file", files={"file": ("a.csv", b"a\n" + b"1\n" * 2000, "text/csv")})
    assert response.status_code == 413
    response = client.post("/upload/file", files={"file": ("a.csv", b"a\n" + b"1\n" * 100_000, "text/csv")})
    assert response.status_code == 413  # refused from the declared length, before reading


# 20. identifiers stay with their rows, scored or not
def test_row_identifiers_are_kept(trained):
    table = new_rows(8).astype({"age": object})
    table.loc[3, "age"] = "?"
    body = trained.predict(trained.model_id("logistic"), csv_bytes(table)).json()
    assert body["id_columns"] == ["customer_id"]
    assert [r["ids"][0] for r in body["rows"]] == [str(v) for v in table["customer_id"]]
    assert [r["row"] for r in body["rows"]] == list(range(1, 9))
    exported = list(csv.DictReader(io.StringIO(body["csv"])))
    assert [e["customer_id"] for e in exported] == [str(v) for v in table["customer_id"]]
    assert exported[3]["status"] == "not_scored" and exported[3]["score_for_1"] == "" and exported[3]["reason"]


# 27. a downloaded file cannot run formulas
def test_csv_export_neutralises_formulas(trained):
    table = new_rows(3).astype({"customer_id": object})
    table["customer_id"] = ['=HYPERLINK("http://x")', "@cmd", "-3.5"]
    table["=evil"] = "1"
    body = trained.predict(trained.model_id("logistic"), csv_bytes(table), id_column="=evil").json()
    assert next(csv.reader(io.StringIO(body["csv"])))[1] == "'=evil"
    body = trained.predict(trained.model_id("logistic"), csv_bytes(table)).json()
    exported = [e["customer_id"] for e in csv.DictReader(io.StringIO(body["csv"]))]
    assert exported == ['\'=HYPERLINK("http://x")', "'@cmd", "-3.5"]


def test_prepared_table_export_is_formula_safe(client):
    table = make_table(60)
    table.loc[0, "city"] = "=1+1"
    api = Api(client, table)
    api.set_recipe([{"id": "s1", "op": "drop_columns", "columns": ["customer_id"]}])
    text = api.get("/recipe/data.csv").text
    assert "'=1+1" in text and ",=1+1" not in text
    rows = list(csv.DictReader(io.StringIO(text)))
    assert len(rows) == 60 and {r["split"] for r in rows} == {"train", "test"}


# 23. models expire and are invalidated
def test_model_expires(trained, monkeypatch):
    model = trained.model_id("logistic")
    later = store.models.clock() + config.MODEL_TTL_SECONDS + 1
    monkeypatch.setattr(store.models, "clock", lambda: later)
    response = trained.predict(model, csv_bytes(new_rows()))
    assert response.status_code == 410 and response.json()["detail"]["error"] == "MODEL_EXPIRED"
    assert trained.get("/predict/models").json()["models"] == []


@pytest.mark.parametrize("change", ["recipe", "target"])
def test_changes_invalidate_models(trained, change):
    model = trained.model_id("logistic")
    if change == "recipe":
        assert trained.set_recipe(STEPS)["models_removed"] == len(ALL_MODELS)
    else:
        trained.set_recipe([], target="churn")
        status = trained.put("/session/target", json={"target_column": "member"})
        assert status.status_code == 200, status.text
    response = trained.predict(model, csv_bytes(new_rows()))
    assert response.status_code == 410 and response.json()["detail"]["error"] == "MODEL_INVALIDATED"
    assert trained.get("/train/results").json()["stale"] is True


def test_saving_the_same_recipe_keeps_models(trained):
    assert trained.set_recipe(STEPS + [BALANCE])["models_removed"] == 0
    assert len(trained.get("/predict/models").json()["models"]) == len(ALL_MODELS)


def test_new_run_replaces_and_delete_removes(trained):
    old = trained.model_id("logistic")
    trained.train(["logistic"])
    assert trained.predict(old, csv_bytes(new_rows())).json()["detail"]["error"] == "MODEL_REPLACED"
    new = trained.model_id("logistic")
    assert trained.delete(f"/predict/{new}").status_code == 200
    assert trained.predict(new, csv_bytes(new_rows())).json()["detail"]["error"] == "MODEL_DELETED"


def test_memory_limit_evicts_oldest(trained, monkeypatch):
    first = [m["model_id"] for m in trained.get("/predict/models").json()["models"]]
    monkeypatch.setattr(config, "MAX_MODELS", len(ALL_MODELS))
    other = Api(trained.client, make_table(seed=8))
    other.set_recipe(STEPS)
    other.train(["logistic"])
    assert trained.predict(first[0], csv_bytes(new_rows())).json()["detail"]["error"] == "MODEL_EVICTED"


def test_restart_forgets_models_but_keeps_the_session(trained):
    model = trained.model_id("logistic")
    store.sessions.clear()
    store.models.clear()
    state = trained.get("/session/state")
    assert state.status_code == 200 and state.json()["dataset"]["row_count"] == 300
    assert state.json()["recipe"]["steps"][-1]["op"] == "resample"
    response = trained.predict(model, csv_bytes(new_rows()))
    assert response.status_code == 404 and "Train again" in response.json()["detail"]["message"]
    results = trained.get("/train/results").json()
    assert not any(r["available_for_prediction"] for r in results["results"])


def test_prediction_and_training_concurrency_limits(trained, monkeypatch):
    from app import sessions

    monkeypatch.setattr(sessions._compute, "acquire", lambda timeout=None: False)
    response = trained.predict(trained.model_id("logistic"), csv_bytes(new_rows()))
    assert response.status_code == 429


# 24. one session cannot reach another's anything
def test_cross_session_access_is_refused(trained):
    other = Api(trained.client, make_table(seed=8))
    model = trained.model_id("logistic")
    job = trained.post("/train", json={"models": ["logistic"]}).json()["job_id"]
    assert other.predict(model, csv_bytes(new_rows())).status_code == 404
    assert other.get(f"/predict/{model}/holdout.csv").status_code == 404
    assert other.delete(f"/predict/{model}").status_code == 404
    assert other.get(f"/train/jobs/{job}").status_code == 404
    client = trained.client
    for headers in ({}, other.headers, {"X-Session-Token": "guess"}):
        for method, path in [("get", "/session/state"), ("get", "/eda/summary"), ("get", "/data/rows"),
                             ("get", "/recipe"), ("get", "/recipe/export"), ("get", "/recipe/data.csv"),
                             ("get", "/train/results"), ("get", "/predict/models"), ("get", "/groq/context"),
                             ("post", "/session/clear"), ("post", "/session/extend"), ("post", "/export/pdf")]:
            response = client.request(method, path, params={"session_id": trained.id}, headers=headers,
                                      json={} if method == "post" else None)
            assert response.status_code == 404, (path, response.status_code)
    assert trained.get("/session/state").status_code == 200


def test_clear_removes_everything(trained):
    from app.utils import mongodb_client as db

    assert trained.post("/session/clear").json()["success"]
    assert trained.get("/session/state").status_code == 404
    for collection in (db._sessions, db._datasets, db._results, db._legacy_jobs):
        assert collection.count_documents({"session_id": trained.id}) == 0
    assert not store.models.list(trained.id) and store.sessions.get(trained.id) is None
