"""
Test setup. By default the database is mongomock, an in-process imitation: results obtained this way are
mock-based. Set TEST_MONGODB_URI to run the same tests against a disposable local MongoDB server.
"""
import io
import os

import numpy as np
import pandas as pd
import pytest

REAL_MONGO = os.getenv("TEST_MONGODB_URI", "")
# Set before the app is imported, so that a developer's .env file cannot point tests at anything real.
os.environ["MONGODB_URI"] = REAL_MONGO or "mongodb://localhost:27017/test"
os.environ["MONGODB_DB"] = "automl_test"
os.environ["GROQ_API_KEY"] = ""
os.environ["MAL_CLIENT_ID"] = ""

if REAL_MONGO and not REAL_MONGO.startswith(("mongodb://localhost", "mongodb://127.0.0.1")):
    raise RuntimeError("TEST_MONGODB_URI must point at a local server.")
if not REAL_MONGO:
    import mongomock
    import pymongo

    pymongo.MongoClient = mongomock.MongoClient

from fastapi.testclient import TestClient  # noqa: E402

from app import store  # noqa: E402
from app.main import app  # noqa: E402
from app.utils.rate_limiter import rate_limiter  # noqa: E402


def pytest_report_header(config):
    return "database: " + ("local MongoDB server" if REAL_MONGO else "mongomock (mock-based)")


@pytest.fixture(autouse=True)
def clean_state():
    store.sessions.clear()
    store.models.clear()
    rate_limiter._buckets.clear()
    yield


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def make_table(rows: int = 300, seed: int = 7, positives: float = 0.2) -> pd.DataFrame:
    """A small binary problem with numbers, categories, gaps and an identifier."""
    rng = np.random.default_rng(seed)
    age = rng.normal(50, 12, rows).round(1)
    spend = rng.lognormal(3, 0.6, rows).round(2)
    city = rng.choice(["north", "south", "east"], rows)
    member = rng.choice(["yes", "no"], rows)
    signal = 0.08 * (age - 50) + 0.03 * spend + (member == "yes") * 0.8 + rng.normal(0, 1, rows)
    churn = (signal > np.quantile(signal, 1 - positives)).astype(int)
    spend[rng.random(rows) < 0.12] = np.nan
    return pd.DataFrame({"customer_id": np.arange(1000, 1000 + rows), "age": age, "spend": spend,
                         "city": city, "member": member, "churn": churn})


STEPS = [
    {"id": "s1", "op": "drop_columns", "columns": ["customer_id"]},
    {"id": "s2", "op": "impute", "method": "median", "columns": ["spend"]},
    {"id": "s3", "op": "encode", "method": "onehot", "columns": ["city"]},
    {"id": "s4", "op": "encode", "method": "binary", "columns": ["member"]},
    {"id": "s5", "op": "scale", "method": "standard", "columns": ["age", "spend"]},
]
BALANCE = {"id": "s6", "op": "resample", "method": "smote"}
ALL_MODELS = ["logistic", "random_forest", "decision_tree", "knn", "svm", "xgboost", "lightgbm", "naive_bayes"]


def csv_bytes(df: pd.DataFrame) -> bytes:
    buffer = io.StringIO()
    df.to_csv(buffer, index=False)
    return buffer.getvalue().encode()


class Api:
    """One uploaded session, with the calls tests make most."""

    def __init__(self, client, table: pd.DataFrame, name: str = "data.csv"):
        self.client = client
        response = client.post("/upload/file", files={"file": (name, csv_bytes(table), "text/csv")})
        assert response.status_code == 200, response.text
        self.info = response.json()
        self.id = self.info["session_id"]
        self.headers = {"X-Session-Token": self.info["session_token"]}

    def get(self, path, **params):
        return self.client.get(path, params={"session_id": self.id, **params}, headers=self.headers)

    def post(self, path, params=None, **kwargs):
        return self.client.post(path, params={"session_id": self.id, **(params or {})}, headers=self.headers, **kwargs)

    def put(self, path, **kwargs):
        return self.client.put(path, params={"session_id": self.id}, headers=self.headers, **kwargs)

    def delete(self, path):
        return self.client.delete(path, params={"session_id": self.id}, headers=self.headers)

    def set_recipe(self, steps, target="churn", **extra):
        response = self.put("/recipe", json={"recipe": {"target": target, "steps": steps, **extra}})
        assert response.status_code == 200, response.text
        return response.json()

    def train(self, models, **extra):
        response = self.post("/train", json={"models": models, **extra})
        assert response.status_code == 200, response.text
        job = response.json()["job_id"]
        for _ in range(600):
            status = self.get(f"/train/jobs/{job}").json()
            if status["status"] in ("completed", "failed"):
                return status
            import time
            time.sleep(0.05)
        raise AssertionError("training did not finish")

    def predict(self, model_id, contents: bytes, name="new.csv", **params):
        return self.post(f"/predict/{model_id}", params=params, files={"file": (name, contents, "text/csv")})

    def model_id(self, model_type):
        return next(m["model_id"] for m in self.get("/predict/models").json()["models"]
                    if m["model_type"] == model_type)


@pytest.fixture
def api(client):
    return Api(client, make_table())
