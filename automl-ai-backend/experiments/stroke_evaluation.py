"""
How much the earlier evaluation workflow overstated results on the public stroke sample.

    python -m experiments.stroke_evaluation            # ten seeds, all eight classifiers
    python -m experiments.stroke_evaluation --seeds 2  # a quick check

Workflows, with the same preparation steps and the same model settings:

  earlier    preparation fitted on every row, SMOTE on every row, then the split; ROC-AUC from yes/no answers
  corrected  split first; preparation and SMOTE fitted on the training rows; ROC-AUC from model scores

Each is run on 80% of the rows. The other 20% ("unseen") are set aside first, hold only real rows and are
used by neither, so each reported score can be set against the same model's score on the same new rows.
The earlier code's notebook is not available, so no figure from it is used or checked here.
"""
import argparse
import hashlib
import json
import platform
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from imblearn.over_sampling import SMOTE
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

from app.ml.engine import apply_step, fit_step
from app.ml.models import DECISION, SPECS
from app.ml.pipeline import matrix
from app.ml.recipe import parse_recipe
from app.ml.training import train

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "automl-ai-frontend" / "public" / "sample" / "stroke.csv"
OUT = ROOT / "docs" / "evidence" / "stroke"
TARGET = "stroke"
TEXT = ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]
STEPS = [
    {"id": "drop-id", "op": "drop_columns", "columns": ["id"]},
    {"id": "fill-bmi", "op": "impute", "method": "median", "columns": ["bmi"]},
    {"id": "encode", "op": "encode", "method": "onehot", "columns": TEXT},
    {"id": "scale", "op": "scale", "method": "standard", "columns": ["age", "avg_glucose_level", "bmi"]},
    {"id": "balance", "op": "resample", "method": "smote"},
]


def measures(truth: np.ndarray, scores: np.ndarray, predicted: np.ndarray) -> dict:
    return {
        "roc_auc_from_scores": roc_auc_score(truth, scores),
        "roc_auc_from_labels": roc_auc_score(truth, predicted),
        "average_precision": average_precision_score(truth, scores),
        "recall": recall_score(truth, predicted, zero_division=0),
        "precision": precision_score(truth, predicted, zero_division=0),
        "f1": f1_score(truth, predicted, zero_division=0),
        "accuracy": accuracy_score(truth, predicted),
        "balanced_accuracy": balanced_accuracy_score(truth, predicted),
    }


def rounded(values: dict) -> dict:
    return {k: round(float(v), 4) for k, v in values.items()}


def earlier(work: pd.DataFrame, unseen: pd.DataFrame, seed: int, keys: list[str]) -> tuple[dict, dict]:
    """The order the earlier code used: learn from every row, balance every row, then split."""
    table, fitted = work, []
    for step in parse_recipe({"target": TARGET, "steps": STEPS[:-1]}).steps:
        item, _ = fit_step(step, table)
        table = apply_step(item, table).df
        fitted.append(item)
    features = [c for c in table.columns if c != TARGET]
    x, y = SMOTE(random_state=seed).fit_resample(matrix(table, features), table[TARGET].to_numpy())
    synthetic = np.arange(len(x)) >= len(table)
    train_index, test_index = train_test_split(np.arange(len(x)), test_size=0.2, random_state=seed, stratify=y)
    new = unseen
    for item in fitted:
        new = apply_step(item, new).df
    x_new, y_new = matrix(new, features), new[TARGET].to_numpy()

    composition = {
        "rows_before_balancing": len(table), "rows_after_balancing": len(x),
        "train_rows": len(train_index), "test_rows": len(test_index),
        "test_positive": int(y[test_index].sum()),
        "synthetic_rows_in_test": int(synthetic[test_index].sum()),
        "positive_test_rows_that_are_synthetic": round(float(synthetic[test_index][y[test_index] == 1].mean()), 4),
    }
    out = {}
    for key in keys:
        model = SPECS[key].build(seed).fit(x[train_index], y[train_index])

        def scored(rows, truth):
            scores = model.decision_function(rows) if SPECS[key].score_type == DECISION else model.predict_proba(rows)[:, 1]
            return rounded(measures(truth, scores, model.predict(rows)))

        out[key] = {"reported": scored(x[test_index], y[test_index]), "unseen": scored(x_new, y_new)}
    return composition, out


def corrected(work: pd.DataFrame, unseen: pd.DataFrame, seed: int, keys: list[str]) -> tuple[dict, dict]:
    """Exactly what the app does."""
    recipe = parse_recipe({"target": TARGET, "positive_class": "1", "split": {"test_size": 0.2, "seed": seed},
                           "steps": STEPS})
    run = train(work, recipe, keys)
    ev = run.evaluation
    composition = {k: ev[k] for k in ("train_rows", "train_rows_used", "synthetic_rows", "test_rows",
                                      "test_positive", "test_rows_unscored")}
    composition["synthetic_rows_in_test"] = 0
    assert not set(run.holdout.index) - set(work.index) and not set(run.holdout.index) & set(unseen.index)

    out = {}
    for key, pipeline in run.pipelines.items():
        def scored(frame):
            result = pipeline.score(frame.drop(columns=[TARGET]))
            truth = frame.loc[result.rows, TARGET].to_numpy()
            return rounded(measures(truth, result.scores, result.predicted))

        out[key] = {"reported": scored(run.holdout), "unseen": scored(unseen)}
    failed = [r for r in run.results if "error" in r]
    assert not failed, failed
    return composition, out


def spread(runs: list[dict], workflow: str, key: str, population: str, measure: str) -> dict:
    values = [r[workflow]["models"][key][population][measure] for r in runs]
    return {"mean": round(float(np.mean(values)), 4), "std": round(float(np.std(values, ddof=1)), 4)
            if len(values) > 1 else 0.0, "min": min(values), "max": max(values)}


def table(summary: dict, keys: list[str], measure: str) -> list[str]:
    lines = ["| Model | Earlier: reported | Earlier: on unseen rows | Corrected: reported | Corrected: on unseen rows |",
             "|---|---|---|---|---|"]
    for key in keys:
        cells = [summary[key][w][p][measure] for w in ("earlier", "corrected") for p in ("reported", "unseen")]
        lines.append(f"| {SPECS[key].name} | " + " | ".join(f"{c['mean']:.3f} ± {c['std']:.3f}" for c in cells) + " |")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--models", nargs="*", default=list(SPECS))
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    warnings.filterwarnings("ignore", message=".*did not converge.*")

    started = time.time()
    df = pd.read_csv(DATA)  # reads a CSV exactly as an upload does
    runs = []
    for seed in range(args.seeds):
        began = time.time()
        work_ids, unseen_ids = train_test_split(df.index.to_numpy(), test_size=0.2, random_state=1000 + seed,
                                                stratify=df[TARGET])
        work, unseen = df.loc[sorted(work_ids)], df.loc[sorted(unseen_ids)]
        record = {"seed": seed, "work_rows": len(work), "unseen_rows": len(unseen),
                  "unseen_positive": int(unseen[TARGET].sum())}
        for name, workflow in (("earlier", earlier), ("corrected", corrected)):
            composition, models = workflow(work, unseen, seed, args.models)
            record[name] = {"composition": composition, "models": models}
        record["seconds"] = round(time.time() - began, 1)
        runs.append(record)
        print(f"seed {seed}: {record['seconds']}s", flush=True)

    names = list(runs[0]["earlier"]["models"][args.models[0]]["reported"])
    summary = {k: {w: {p: {m: spread(runs, w, k, p, m) for m in names} for p in ("reported", "unseen")}
                   for w in ("earlier", "corrected")} for k in args.models}
    result = {
        "data": {"file": DATA.name, "sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(), "rows": len(df),
                 "positive": int(df[TARGET].sum()), "missing_bmi": int(df["bmi"].isna().sum())},
        "config": {"steps": STEPS, "seeds": list(range(args.seeds)), "unseen_share": 0.2, "test_share": 0.2,
                   "unseen_split_seed": "1000 + seed"},
        "environment": {"python": platform.python_version(), "machine": platform.machine(),
                        "scikit_learn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__},
        "runtime_seconds": round(time.time() - started, 1),
        "summary": summary,
        "runs": runs,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(result, indent=1) + "\n")

    first = runs[0]
    lines = [
        "# Stroke sample: earlier and corrected evaluation", "",
        "Written by `python -m experiments.stroke_evaluation`. Every number is in `results.json`.", "",
        f"{len(df):,} rows, {int(df[TARGET].sum())} positive. {args.seeds} seeds; mean ± standard deviation over seeds.",
        f"Runtime {result['runtime_seconds']:.0f} s on one machine ({platform.machine()}).", "",
        f"Seed 0: {first['work_rows']:,} rows given to each workflow, {first['unseen_rows']:,} unseen "
        f"({first['unseen_positive']} positive).",
        f"Earlier test set: {first['earlier']['composition']['test_rows']:,} rows, "
        f"{first['earlier']['composition']['test_positive']:,} positive, of which "
        f"{first['earlier']['composition']['synthetic_rows_in_test']:,} rows are synthetic.",
        f"Corrected test set: {first['corrected']['composition']['test_rows']:,} rows, "
        f"{first['corrected']['composition']['test_positive']} positive, none synthetic.", "",
    ]
    for measure, title in (("roc_auc_from_labels", "ROC-AUC from yes/no answers (what the earlier app showed)"),
                           ("roc_auc_from_scores", "ROC-AUC from model scores"),
                           ("average_precision", "Average precision"), ("recall", "Recall"),
                           ("precision", "Precision")):
        lines += [f"## {title}", "", *table(summary, args.models, measure), ""]
    (args.out / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
