"""
The two evaluation orders of the stroke case study.

`corrected` is the workbench's own training path. `contaminated` and `untouched` run the faulty order on purpose,
to measure what it claims and what it is worth. They live here, apart from the workbench: nothing they fit is
stored, offered for prediction or reachable from a session.
"""
import time

import numpy as np
import pandas as pd

from app import case_studies
from app.ml.engine import apply_step, fit_step
from app.ml.libraries import load
from app.ml.models import DECISION, SPECS
from app.ml.pipeline import FittedPipeline, matrix, required_columns
from app.ml.recipe import Recipe, parse_document, recipe_hash
from app.ml.training import read_target, score_metrics, split_rows, train
from app.ml.values import kind_of

SLUG = "stroke-leakage"
TARGET = "stroke"
LIVE_MODEL = "random_forest"


def load_data() -> pd.DataFrame:
    """The sample, read as an upload of it is read, without importing anything that needs a database."""
    return pd.read_csv(case_studies.folder(SLUG) / "stroke.csv")


def recipe(name: str, seed: int) -> Recipe:
    found = parse_document(case_studies.recipe_document(SLUG, name)).recipe()
    return found.model_copy(update={"split": found.split.model_copy(update={"seed": seed})})


def classes(y) -> dict:
    y = np.asarray(y)
    return {"positive": int((y == 1).sum()), "negative": int((y == 0).sum())}


def _result(truth, scores, predicted) -> dict:
    metrics, confusion = score_metrics(truth, scores, predicted)
    return {"metrics": metrics, "confusion_matrix": confusion}


def _faulty_order(df: pd.DataFrame, plan: Recipe):
    """Run the faulty recipe as written: whole-table steps, balancing, then the split, then the rest."""
    before = [s for s in plan.steps if s.before_split and s.op != "resample"]
    after = [s for s in plan.steps if not s.before_split]
    balance = next(s for s in plan.steps if s.before_split and s.op == "resample")
    assert balance.method == "smote"
    seed = plan.split.seed

    table, fitted = df, []
    for step in before:
        item, _ = fit_step(step, table)
        table = apply_step(item, table).df
        fitted.append(item)
    features = [c for c in table.columns if c != TARGET]
    real = len(table)
    x, y = load().SMOTE(random_state=seed).fit_resample(matrix(table, features), table[TARGET].to_numpy().astype(int))
    y = np.asarray(y)
    train_at, test_at = load().train_test_split(
        np.arange(len(x)), test_size=plan.split.test_size, random_state=seed, stratify=y)

    fit_part = pd.DataFrame(x[train_at], columns=features)
    test_part = pd.DataFrame(x[test_at], columns=features)
    for step in after:
        item, _ = fit_step(step, fit_part)
        fit_part, test_part = apply_step(item, fit_part).df, apply_step(item, test_part).df
        fitted.append(item)

    synthetic = test_at >= real
    composition = {
        "rows_before_balancing": real,
        "rows_after_balancing": len(x),
        "train": classes(y[train_at]),
        "test": {**classes(y[test_at]),
                 "synthetic": int(synthetic.sum()),
                 "synthetic_positive": int((synthetic & (y[test_at] == 1)).sum())},
    }
    return (matrix(fit_part, features), y[train_at]), (matrix(test_part, features), y[test_at]), fitted, features, composition


def _fit(key: str, seed: int, x, y):
    return SPECS[key].build(seed).fit(x, y)


def contaminated(df: pd.DataFrame, seed: int, keys: list[str]) -> tuple[dict, dict]:
    """What the faulty order reports about itself. Not a measure of anything on new rows."""
    (x, y), (x_test, y_test), _, _, composition = _faulty_order(df, recipe("incorrect", seed))
    out = {}
    for key in keys:
        model = _fit(key, seed, x, y)
        scores = model.decision_function(x_test) if SPECS[key].score_type == DECISION \
            else model.predict_proba(x_test)[:, 1]
        out[key] = _result(y_test, scores, np.asarray(model.predict(x_test)).astype(int))
    return out, composition


def untouched(df: pd.DataFrame, seed: int, keys: list[str]) -> dict:
    """
    The faulty order given only the corrected pipeline's training rows, then scored on the corrected pipeline's
    test rows. This is the only like-for-like comparison: both kinds of model meet the same real, unseen rows.
    """
    plan = recipe("corrected", seed)
    train_ids, test_ids = split_rows(read_target(df, plan), plan)
    work, holdout = df.loc[sorted(train_ids)], df.loc[sorted(test_ids)]
    (x, y), _, fitted, features, _ = _faulty_order(work, recipe("incorrect", seed))
    faulty = recipe("incorrect", seed)
    inputs = required_columns([str(c) for c in df.columns], TARGET, faulty.steps)
    typed = [(c, kind_of(df[c])) for c in inputs]
    truth_all = holdout[TARGET].astype(int)

    out = {}
    for key in keys:
        pipeline = FittedPipeline(key, _fit(key, seed, x, y), fitted, typed, features, TARGET, "0", "1",
                                  recipe_hash(faulty))
        scored = pipeline.score(holdout[inputs])
        out[key] = _result(truth_all.loc[scored.rows].to_numpy(), scored.scores, scored.predicted)
    return out


def corrected(df: pd.DataFrame, seed: int, keys: list[str]) -> tuple[dict, dict]:
    """Exactly what training this recipe in the workbench does."""
    run = train(df, recipe("corrected", seed), keys)
    failed = [r["error"] for r in run.results if "error" in r]
    if failed:
        raise RuntimeError("; ".join(failed))
    out = {r["model_id"]: {"metrics": r["metrics"], "confusion_matrix": r["confusion_matrix"]} for r in run.results}
    ev = run.evaluation
    composition = {
        "train": {"positive": ev["train_positive"], "negative": ev["train_rows"] - ev["train_positive"]},
        "train_balanced": {"positive": ev["train_positive_used"],
                           "negative": ev["train_rows_used"] - ev["train_positive_used"]},
        "test": {"positive": ev["test_positive"], "negative": ev["test_rows"] - ev["test_positive"],
                 "synthetic": 0, "synthetic_positive": 0},
    }
    return out, composition


def live(seed: int) -> dict:
    """One model, one split, both orders, computed now. Small enough for a free server."""
    started = time.perf_counter()
    df = load_data()
    keys = [LIVE_MODEL]
    reported, faulty_composition = contaminated(df, seed, keys)
    same_rows = untouched(df, seed, keys)
    honest, honest_composition = corrected(df, seed, keys)
    return {
        "source": "live",
        "model": LIVE_MODEL,
        "model_name": SPECS[LIVE_MODEL].name,
        "seed": seed,
        "contaminated": reported[LIVE_MODEL],
        "untouched": same_rows[LIVE_MODEL],
        "corrected": honest[LIVE_MODEL],
        "test": {"contaminated": faulty_composition["test"], "corrected": honest_composition["test"]},
        "seconds": round(time.perf_counter() - started, 1),
    }
