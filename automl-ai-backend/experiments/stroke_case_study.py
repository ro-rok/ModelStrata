"""
Records the benchmark behind the stroke case study.

    python -m experiments.stroke_case_study            # ten seeds, eight classifiers, a few minutes
    python -m experiments.stroke_case_study --check    # re-run the reference seed and compare with the record

Writes `app/case_studies/stroke/benchmark.v1.json`, the same file again for the web app, and every seed's figures
to `docs/case-studies/stroke/runs.json`. Raise BENCHMARK_VERSION when recorded figures are meant to change.
"""
import argparse
import hashlib
import json
import platform
import sys
import time
import warnings
from datetime import date
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from app import case_studies
from app.case_studies.stroke import experiment
from app.ml.audit import audit
from app.ml.libraries import load
from app.ml.models import SPECS

BENCHMARK_VERSION = "1.0.0"
SEEDS = list(range(10))
REFERENCE_SEED = 42
BACKEND = Path(__file__).resolve().parents[1]
RECORD = case_studies.folder(experiment.SLUG) / "benchmark.v1.json"
WEB_COPY = BACKEND.parent / "automl-ai-frontend" / "src" / "cases" / "stroke.v1.json"
RUNS = BACKEND.parent / "docs" / "case-studies" / "stroke" / "runs.json"
ORDERS = ("contaminated", "untouched", "corrected")

# The figures the notebook printed (Brain_Stroke_Prediction_Final.ipynb, commit a3b9118). AUC to two places.
NOTEBOOK = {
    "decision_tree": {"accuracy": 0.9306, "roc_auc": 0.93, "precision": 0.92, "recall": 0.95},
    "logistic": {"accuracy": 0.8596, "roc_auc": 0.93, "precision": 0.85, "recall": 0.87},
    "svm": {"accuracy": 0.8792, "roc_auc": 0.95, "precision": 0.87, "recall": 0.90},
    "naive_bayes": {"accuracy": 0.6632, "roc_auc": 0.89, "precision": 0.60, "recall": 0.97},
    "random_forest": {"accuracy": 0.9542, "roc_auc": 0.99, "precision": 0.95, "recall": 0.96},
    "knn": {"accuracy": 0.9229, "roc_auc": 0.94, "precision": 0.90, "recall": 0.95},
    "lightgbm": {"accuracy": 0.9542, "roc_auc": 0.99},
    "xgboost": {"accuracy": 0.9542, "roc_auc": 0.99, "precision": 0.95, "recall": 0.96},
}


def notebook_again(df: pd.DataFrame) -> dict:
    """The notebook's own preparation and model settings, written out again for a current library stack."""
    d = df.copy()
    d["bmi"] = d["bmi"].fillna(d["bmi"].median())
    d = d.drop(["id"], axis=1)
    d["gender"] = d["gender"].replace("Other", "Male")
    d["smoking_status"] = d["smoking_status"].replace("Unknown", d["smoking_status"].mode()[0])
    d = pd.get_dummies(d, columns=["hypertension", "heart_disease", "gender", "ever_married", "work_type",
                                   "Residence_type", "smoking_status"], drop_first=True)
    lib = load()
    x, y = lib.SMOTE(sampling_strategy="minority", random_state=42).fit_resample(d.drop("stroke", axis=1), d["stroke"])
    x_train, x_test, y_train, y_test = lib.train_test_split(x, y, test_size=0.2, random_state=42)
    scaler = lib.StandardScaler()
    train_std, test_std = scaler.fit_transform(x_train), scaler.transform(x_test)

    models = {
        "decision_tree": lib.DecisionTreeClassifier(random_state=42),
        "logistic": lib.LogisticRegression(solver="lbfgs", random_state=42),
        "svm": lib.SVC(kernel="rbf", probability=True, random_state=42),
        "naive_bayes": lib.GaussianNB(),
        "random_forest": lib.RandomForestClassifier(n_estimators=100, criterion="entropy", random_state=42),
        "knn": lib.KNeighborsClassifier(n_neighbors=2),
        "lightgbm": lib.LGBMClassifier(n_estimators=100, random_state=42, verbosity=-1),
        "xgboost": lib.XGBClassifier(objective="binary:logistic", random_state=42),
    }
    out = {}
    for key, model in models.items():
        a, b = (x_train, x_test) if key == "knn" else (train_std, test_std)  # the notebook did not scale for KNN
        model.fit(a, y_train)
        metrics, confusion = experiment.score_metrics(
            np.asarray(y_test), model.predict_proba(b)[:, 1], model.predict(b))
        out[key] = {"metrics": metrics, "confusion_matrix": confusion}
    return out


def one_seed(df: pd.DataFrame, seed: int, keys: list[str]) -> dict:
    reported, faulty = experiment.contaminated(df, seed, keys)
    same_rows = experiment.untouched(df, seed, keys)
    honest, fair = experiment.corrected(df, seed, keys)
    return {"seed": seed, "composition": {"contaminated": faulty, "corrected": fair},
            "models": {k: {"contaminated": reported[k], "untouched": same_rows[k], "corrected": honest[k]}
                       for k in keys}}


def summarise(runs: list[dict], key: str, order: str) -> dict:
    names = runs[0]["models"][key][order]["metrics"]
    values = {m: [r["models"][key][order]["metrics"][m] for r in runs] for m in names}
    return {"mean": {m: round(float(np.mean(v)), 4) for m, v in values.items()},
            "std": {m: round(float(np.std(v, ddof=1)), 4) for m, v in values.items()}}


def environment() -> dict:
    packages = ["scikit-learn", "imbalanced-learn", "xgboost", "lightgbm", "numpy", "pandas", "scipy"]
    return {"python": platform.python_version(), "system": platform.system(), "machine": platform.machine(),
            **{p: version(p) for p in packages}}


def data_facts(df: pd.DataFrame) -> dict:
    raw = (case_studies.folder(experiment.SLUG) / "stroke.csv").read_bytes()
    return {
        "file": "stroke.csv", "sha256": hashlib.sha256(raw).hexdigest(), "rows": len(df),
        "columns": len(df.columns), "positive": int(df["stroke"].sum()),
        "negative": int((df["stroke"] == 0).sum()), "missing_bmi": int(df["bmi"].isna().sum()),
        "name": "Stroke Prediction Dataset", "author": "fedesoriano",
        "url": "https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset",
        "licence": "Data files © Original Authors", "terms": "Use only for educational purposes. Credit the author.",
        "origin": "Confidential Source (the publisher does not name it)",
    }


def record(seeds: list[int], keys: list[str]) -> tuple[dict, list]:
    df = experiment.load_data()
    runs = []
    for seed in [REFERENCE_SEED, *seeds]:
        began = time.time()
        runs.append(one_seed(df, seed, keys))
        print(f"seed {seed}: {time.time() - began:.0f}s", flush=True)
    reference, runs_for_spread = runs[0], runs[1:]

    results = {key: {"name": SPECS[key].name,
                     **{order: {**summarise(runs_for_spread, key, order),
                                "reference": reference["models"][key][order]} for order in ORDERS}}
               for key in keys}
    again = notebook_again(df)
    pipelines = {
        name: {"recipe": case_studies.recipe_document(experiment.SLUG, name),
               "audit": audit(experiment.recipe(name, REFERENCE_SEED))}
        for name in case_studies.PIPELINES}
    return {
        "benchmark_version": BENCHMARK_VERSION,
        "recorded_on": date.today().isoformat(),
        "command": "python -m experiments.stroke_case_study",
        "environment": environment(),
        "data": data_facts(df),
        "config": {"seeds": seeds, "reference_seed": REFERENCE_SEED, "test_size": 0.2,
                   "positive_prevalence": round(float(df["stroke"].mean()), 4)},
        "pipelines": pipelines,
        "composition": reference["composition"],
        "results": results,
        "notebook": {
            "repository": "https://github.com/ro-rok/Brain-Stroke-Prediction", "commit": "a3b9118",
            "printed": {k: NOTEBOOK[k] for k in keys},
            "rerun": {k: again[k] for k in keys},
        },
    }, runs


def differences(old, new, path="") -> list[str]:
    """Figures that moved by more than a rounding step."""
    if isinstance(old, dict):
        return [d for k in old for d in differences(old[k], new.get(k), f"{path}.{k}")]
    if isinstance(old, list):
        if not isinstance(new, list) or len(new) != len(old):
            return [path]
        return [d for i, (a, b) in enumerate(zip(old, new)) for d in differences(a, b, f"{path}[{i}]")]
    if isinstance(old, float):
        return [] if isinstance(new, (int, float)) and abs(old - new) <= 0.0015 else [f"{path}: {old} -> {new}"]
    return [] if old == new else [f"{path}: {old} -> {new}"]


def check() -> int:
    """Re-run the reference seed and compare it with what is recorded."""
    saved = json.loads(RECORD.read_text())
    keys = list(saved["results"])
    fresh = one_seed(experiment.load_data(), REFERENCE_SEED, keys)
    found = []
    for key in keys:
        for order in ORDERS:
            found += differences(saved["results"][key][order]["reference"], fresh["models"][key][order],
                                 f"{key}.{order}")
    found += differences(saved["composition"], fresh["composition"], "composition")
    print("\n".join(found) if found else "The reference run matches the record.")
    return 1 if found else 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    if args.check:
        return check()

    started = time.time()
    result, runs = record(SEEDS, list(SPECS))
    result["runtime_seconds"] = round(time.time() - started)
    text = json.dumps(result, indent=1, ensure_ascii=False) + "\n"
    for path in (RECORD, WEB_COPY):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    RUNS.parent.mkdir(parents=True, exist_ok=True)
    RUNS.write_text(json.dumps(runs, separators=(",", ":")) + "\n")
    print(f"recorded in {result['runtime_seconds']}s -> {RECORD}")
    for key, r in result["results"].items():
        print(f"{r['name']:24s}", "  ".join(
            f"{o} {r[o]['mean']['roc_auc']:.3f}±{r[o]['std']['roc_auc']:.3f}" for o in ORDERS))
    return 0


if __name__ == "__main__":
    sys.exit(main())
