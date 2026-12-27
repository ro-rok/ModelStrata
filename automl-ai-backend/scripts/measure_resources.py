"""
Time and memory for training and prediction, one fresh process per scenario so peaks do not mix.
These are figures for the machine that runs them, not for any hosting plan.

    python -m scripts.measure_resources [--out ../docs/evidence/resources.json]
"""
import argparse
import json
import pickle
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

SAMPLES = Path(__file__).resolve().parents[2] / "automl-ai-frontend" / "public" / "sample"
SCENARIOS = ["idle", "stroke", "neo", "wide_at_limit", "svm_at_limit"]


def peak_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / (1024 * 1024 if sys.platform == "darwin" else 1024), 1)


def build(name: str):
    import numpy as np
    import pandas as pd
    from app import config
    from app.ml.models import SPECS

    if name == "stroke":
        df = pd.read_csv(SAMPLES / "stroke.csv")
        steps = [{"id": "a", "op": "drop_columns", "columns": ["id"]},
                 {"id": "b", "op": "impute", "method": "median", "columns": ["bmi"]},
                 {"id": "c", "op": "encode", "method": "onehot",
                  "columns": ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]},
                 {"id": "d", "op": "resample", "method": "smote"}]
        return df, "stroke", steps, list(SPECS)
    if name == "neo":
        df = pd.read_csv(Path(__file__).resolve().parent / "data" / "neo_v2.csv")
        steps = [{"id": "a", "op": "drop_columns", "columns": ["id", "name", "orbiting_body"]},
                 {"id": "b", "op": "encode", "method": "label", "columns": ["sentry_object"]}]
        return df, "hazardous", steps, list(SPECS)
    # As many training rows as the server accepts (80% of the table).
    rows, columns = {"wide_at_limit": (int(config.MAX_TRAIN_ROWS / 0.8), 47),
                     "svm_at_limit": (int(config.MAX_SVM_ROWS / 0.8), 100)}[name]
    rng = np.random.default_rng(0)
    values = rng.normal(size=(rows, columns))
    df = pd.DataFrame(values, columns=[f"x{i}" for i in range(columns)])
    df["y"] = (values[:, :3].sum(axis=1) + rng.normal(size=rows) > 0).astype(int)
    keys = list(SPECS) if name == "wide_at_limit" else ["svm"]
    return df, "y", [], keys


def run(name: str) -> dict:
    import pandas as pd  # noqa: F401  (imports counted in the idle figure)
    from app.ml.recipe import parse_recipe
    from app.ml.training import train

    if name == "idle":
        return {"scenario": name, "peak_rss_mb": peak_mb()}
    df, target, steps, keys = build(name)
    recipe = parse_recipe({"target": target, "split": {"test_size": 0.2, "seed": 42}, "steps": steps})
    start = time.perf_counter()
    done = train(df, recipe, keys)
    seconds = round(time.perf_counter() - start, 1)
    models = []
    for entry in done.results:
        key = entry["model_type"]
        item = {"model": entry["model_name"], "fit_seconds": round(entry["training_time"] / 1000, 2)}
        if entry.get("error"):
            item["error"] = entry["error"]
        else:
            pipeline = done.pipelines[key]
            item["stored_mb"] = round(len(pickle.dumps(pipeline, protocol=pickle.HIGHEST_PROTOCOL)) / 1048576, 2)
            batch = done.holdout.drop(columns=[target]).head(10_000)
            began = time.perf_counter()
            pipeline.score(batch)
            item["score_seconds"] = round(time.perf_counter() - began, 2)
            item["scored_rows"] = len(batch)
        models.append(item)
    return {"scenario": name, "rows": len(df), "columns": len(df.columns), "train_rows": done.evaluation["train_rows"],
            "features": done.evaluation["features"], "total_seconds": seconds, "peak_rss_mb": peak_mb(),
            "models": models}


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--out", default="../docs/evidence/resources.json")
    args.add_argument("--one", choices=SCENARIOS)
    options = args.parse_args()
    if options.one:
        print(json.dumps(run(options.one)))
        return
    results = []
    for name in SCENARIOS:
        out = subprocess.run([sys.executable, "-m", "scripts.measure_resources", "--one", name],
                             capture_output=True, text=True, timeout=1800)
        if out.returncode:
            results.append({"scenario": name, "failed": (out.stderr.strip().splitlines() or ["?"])[-1][:300]})
        else:
            results.append(json.loads(out.stdout.strip().splitlines()[-1]))
        print(name, "done", flush=True)
    report = {"machine": {"platform": platform.platform(), "arch": platform.machine(),
                          "python": platform.python_version()}, "scenarios": results}
    Path(options.out).write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
