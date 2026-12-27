"""
The one scored result the homepage shows, produced by the app's own engine from the homepage's synthetic table.

    python -m experiments.homepage_sample          # rewrite automl-ai-frontend/src/site/run.json
"""
import json
from pathlib import Path

import pandas as pd

from app.ml.recipe import parse_recipe
from app.ml.training import train

SITE = Path(__file__).resolve().parents[2] / "automl-ai-frontend" / "src" / "site"
STEPS = [
    {"id": "fill-numbers", "op": "impute", "method": "mean", "columns": ["age", "income"]},
    {"id": "fill-text", "op": "impute", "method": "mode", "columns": ["city", "segment"]},
    {"id": "encode", "op": "encode", "method": "onehot", "columns": ["city", "segment"]},
    {"id": "scale", "op": "scale", "method": "standard", "columns": ["age", "income", "score"]},
]


def result() -> dict:
    raw = json.loads((SITE / "sample.json").read_text())
    df = pd.DataFrame(raw["rows"], columns=raw["columns"])
    recipe = parse_recipe({"target": "target", "positive_class": "1", "split": {"test_size": 0.2, "seed": 42},
                           "steps": STEPS})
    run = train(df, recipe, ["logistic"])
    entry = run.results[0]
    scored = run.pipelines["logistic"].score(run.holdout.drop(columns=["target"]))
    right = int((scored.predicted == run.holdout.loc[scored.rows, "target"].to_numpy()).sum())
    return {"model": entry["model_name"], "heldOut": entry["test_rows"], "right": right, "seed": 42,
            "rocAuc": entry["metrics"]["roc_auc"],
            "positiveShare": round(float(df["target"].mean()), 4)}


if __name__ == "__main__":
    (SITE / "run.json").write_text(json.dumps(result(), indent=1) + "\n")
    print(result())
