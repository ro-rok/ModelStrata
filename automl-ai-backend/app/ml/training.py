"""
Splits the uploaded rows first, then fits preparation, balancing and models on the training rows only.
The same `prepare` call drives the on-screen preview, so what is inspected is what is trained on.
"""
import time
import warnings as python_warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from app.config import MAX_FEATURES, MAX_SVM_ROWS, MAX_TRAIN_ROWS
from app.ml.engine import Fitted, apply_step, check_order, fit_step, training_blockers
from app.ml.errors import PipelineError
from app.ml.libraries import load
from app.ml.models import SPECS
from app.ml.pipeline import FittedPipeline, matrix, required_columns
from app.ml.recipe import Recipe, recipe_hash
from app.ml.values import TEXT, key_of, kind_of

USUAL_POSITIVES = ({"0", "1"}, "1"), ({"False", "True"}, "True")


@dataclass
class Target:
    name: str
    keys: pd.Series          # one spelling per row that has a target value
    negative: str
    positive: str


def read_target(df: pd.DataFrame, recipe: Recipe) -> Target:
    name = recipe.target
    if not name:
        raise PipelineError("Choose the column to predict.", "NO_TARGET")
    if name not in df.columns:
        raise PipelineError(f'The target "{name}" is not a column of this file.', "NO_TARGET")
    keys = df[name].dropna().map(key_of).astype(object)
    counts = keys.value_counts()
    if len(counts) != 2:
        raise PipelineError(
            f'"{name}" has {len(counts):,} distinct values. Only targets with exactly two values are supported.',
            "TARGET_NOT_BINARY")
    values = set(counts.index)
    positive = recipe.positive_class
    if positive is not None:
        if positive not in values:
            raise PipelineError(f'"{positive}" is not a value of "{name}".', "BAD_POSITIVE_CLASS")
    else:
        for pair, usual in USUAL_POSITIVES:
            if values == pair:
                positive = usual
        if positive is None and {v.lower() for v in values} == {"no", "yes"}:
            positive = next(v for v in values if v.lower() == "yes")
        if positive is None:
            # The rarer value; on a tie, the one that sorts last.
            positive = sorted(values, key=lambda v: (-counts[v], v))[-1]
    negative = next(v for v in values if v != positive)
    return Target(name, keys, negative, positive)


def split_rows(target: Target, recipe: Recipe) -> tuple[list, list]:
    """Stratified on the target, decided by row position, so feature values cannot move a row."""
    counts = target.keys.value_counts()
    if counts.min() < 3:
        raise PipelineError("Each target value needs at least 3 rows to train and test.", "TOO_FEW_ROWS")
    try:
        train, test = load().train_test_split(
            np.asarray(target.keys.index), test_size=recipe.split.test_size, random_state=recipe.split.seed,
            stratify=target.keys.to_numpy().astype(str))
    except ValueError as exc:
        raise PipelineError(f"This table cannot be split with a test share of {recipe.split.test_size}: {exc}",
                            "TOO_FEW_ROWS") from exc
    return list(train), list(test)


@dataclass
class Resampled:
    x: pd.DataFrame
    y: np.ndarray
    origin: list                 # row id, or None for a row SMOTE made up
    synthetic: int = 0
    duplicated: int = 0
    removed: list = field(default_factory=list)


@dataclass
class Prepared:
    mode: str                    # "train_fit": fitted on training rows. "all_rows": preview only.
    target: Target | None
    train: pd.DataFrame
    test: pd.DataFrame
    fitted: list[Fitted]
    dropped: dict
    unseen: dict
    resampled: Resampled | None
    warnings: list[dict]
    blockers: list[dict]


def _resample(step, train: pd.DataFrame, target: Target, seed: int) -> Resampled:
    x = train.drop(columns=[target.name])
    y = (target.keys.loc[train.index] == target.positive).to_numpy().astype(int)
    minority = int(min(y.sum(), len(y) - y.sum()))
    if minority < 2:
        raise PipelineError("Balancing needs at least 2 training rows of each target value.", "TOO_FEW_ROWS", step.id)
    positions = np.arange(len(x)).reshape(-1, 1)
    if step.method == "smote":
        text = [c for c in x.columns if kind_of(x[c]) == TEXT]
        if text:
            raise PipelineError(f"SMOTE needs numbers only. Encode or drop {', '.join(text[:6])} first.",
                                "NOT_NUMERIC", step.id)
        values = matrix(x, list(x.columns))
        gaps = [c for i, c in enumerate(x.columns) if not np.isfinite(values[:, i]).all()]
        if gaps:
            raise PipelineError(f"SMOTE cannot work with missing values. Fill {', '.join(gaps[:6])} first.",
                                "MISSING_VALUES", step.id)
        if len(x) > MAX_TRAIN_ROWS:
            raise PipelineError(f"SMOTE is limited to {MAX_TRAIN_ROWS:,} training rows here.", "TOO_LARGE", step.id)
        sampler = load().SMOTE(random_state=seed, k_neighbors=min(5, minority - 1))
        x_new, y_new = sampler.fit_resample(values, y)
        made = len(x_new) - len(x)
        frame = pd.DataFrame(x_new, columns=x.columns)
        return Resampled(frame, np.asarray(y_new), list(train.index) + [None] * made, synthetic=made)

    cls = load().RandomOverSampler if step.method == "random_oversample" else load().RandomUnderSampler
    sampler = cls(random_state=seed)
    sampler.fit_resample(positions, y)
    chosen = sampler.sample_indices_
    origin = [train.index[i] for i in chosen]
    kept = set(chosen.tolist())
    return Resampled(
        x.iloc[chosen].reset_index(drop=True), y[chosen], origin,
        duplicated=len(chosen) - len(kept),
        removed=[train.index[i] for i in range(len(x)) if i not in kept],
    )


def prepare(df: pd.DataFrame, recipe: Recipe, upto: int | None = None) -> Prepared:
    """
    Run the first `upto` steps (all of them by default). `df` is the uploaded table, indexed by row id,
    and is not modified.
    """
    check_order(recipe)
    blockers = training_blockers(recipe)
    warnings: list[dict] = []
    target = None
    try:
        target = read_target(df, recipe)
        train_ids, test_ids = split_rows(target, recipe)
    except PipelineError as exc:
        blockers.append({"step_id": None, "message": exc.message, "code": exc.code})
    steps = recipe.steps if upto is None else recipe.steps[:upto]

    if blockers:
        # Without a split there is nothing to hold out, so the preview is fitted on every row and says so.
        mode, train, test = "all_rows", df, df.iloc[0:0]
    else:
        missing_target = len(df) - len(target.keys)
        if missing_target:
            warnings.append({"step_id": None,
                             "message": f"{missing_target:,} rows have no target value and are left out."})
        mode, train, test = "train_fit", df.loc[train_ids], df.loc[test_ids]

    fitted: list[Fitted] = []
    dropped: dict = {}
    unseen: dict = {}
    resampled = None
    for step in steps:
        if step.op == "resample":
            if mode == "train_fit":
                resampled = _resample(step, train, target, recipe.split.seed)
            continue
        item, notes = fit_step(step, train)
        warnings.extend({"step_id": step.id, "message": n} for n in notes)
        for part in ("train", "test"):
            frame = train if part == "train" else test
            applied = apply_step(item, frame)
            dropped.update(applied.dropped)
            for row, found in applied.unseen.items():
                unseen.setdefault(row, []).extend(found)
            if part == "train":
                train = applied.df
            else:
                test = applied.df
        if not len(train):
            raise PipelineError("This step leaves no training rows.", "NO_ROWS", step.id)
        fitted.append(item)
    return Prepared(mode, target, train, test, fitted, dropped, unseen, resampled, warnings, blockers)


def feature_problems(prepared: Prepared) -> dict:
    """What stops a model from reading the prepared training table."""
    features = [c for c in prepared.train.columns if not prepared.target or c != prepared.target.name]
    text = [c for c in features if kind_of(prepared.train[c]) == TEXT]
    usable = [c for c in features if c not in text]
    frame = prepared.train
    missing = [c for c in usable if frame[c].isna().any()]
    return {"features": features, "text": text, "missing": missing}


@dataclass
class TrainingRun:
    results: list[dict]
    pipelines: dict[str, FittedPipeline]
    evaluation: dict
    holdout: pd.DataFrame        # the untouched test rows as uploaded


def score_metrics(y_true: np.ndarray, scores: np.ndarray, predicted: np.ndarray) -> tuple[dict, list]:
    values = {
        "accuracy": load().accuracy_score(y_true, predicted),
        "precision": load().precision_score(y_true, predicted, zero_division=0),
        "recall": load().recall_score(y_true, predicted, zero_division=0),
        "f1": load().f1_score(y_true, predicted, zero_division=0),
        "roc_auc": load().roc_auc_score(y_true, scores),
        "average_precision": load().average_precision_score(y_true, scores),
    }
    matrix_ = load().confusion_matrix(y_true, predicted, labels=[0, 1])
    return {k: round(float(v), 4) for k, v in values.items()}, matrix_.tolist()


def train(df: pd.DataFrame, recipe: Recipe, model_keys: list[str], on_progress=lambda index, key: None) -> TrainingRun:
    unknown = [m for m in model_keys if m not in SPECS]
    if unknown:
        raise PipelineError(f"Unsupported model: {', '.join(unknown)}.", "UNSUPPORTED_MODEL")
    prepared = prepare(df, recipe)
    if prepared.blockers:
        first = prepared.blockers[0]
        raise PipelineError(first["message"], first.get("code", "NOT_TRAINABLE"), first.get("step_id"))
    target = prepared.target
    problems = feature_problems(prepared)
    if problems["text"]:
        raise PipelineError(
            f"Models need numbers. Encode or drop these text columns first: {', '.join(problems['text'][:8])}.",
            "NOT_NUMERIC")
    features = problems["features"]
    if not features:
        raise PipelineError("There are no columns left to learn from.", "NO_FEATURES")
    if len(features) > MAX_FEATURES:
        raise PipelineError(f"The table has more than {MAX_FEATURES} columns.", "TOO_MANY_FEATURES")

    if prepared.resampled is not None:
        x_train, y_train = matrix(prepared.resampled.x, features), prepared.resampled.y
    else:
        x_train = matrix(prepared.train, features)
        y_train = (target.keys.loc[prepared.train.index] == target.positive).to_numpy().astype(int)
    if np.isinf(x_train).any():
        raise PipelineError("A column holds an infinite value. Drop or fix it before training.", "BAD_VALUE")
    if len(np.unique(y_train)) != 2:
        raise PipelineError("The training rows contain only one target value.", "TOO_FEW_ROWS")

    inputs = required_columns([str(c) for c in df.columns], target.name, recipe.steps)
    typed_inputs = [(c, kind_of(df[c])) for c in inputs]
    # Every test row, including any a drop step removed: scoring reports those as unscored.
    _, test_ids = split_rows(target, recipe)
    holdout = df.loc[sorted(test_ids)]

    results, pipelines = [], {}
    unscored_counts: list[int] = []
    digest = recipe_hash(recipe)
    for index, key in enumerate(model_keys):
        spec = SPECS[key]
        on_progress(index, key)
        started = time.perf_counter()
        entry = {"model_id": key, "model_name": spec.name, "model_type": key, "score_type": spec.score_type}
        try:
            if len(x_train) > MAX_TRAIN_ROWS:
                raise PipelineError(
                    f"{len(x_train):,} training rows is over the limit of {MAX_TRAIN_ROWS:,}. "
                    "Add random undersampling or upload fewer rows.", "TOO_LARGE")
            if key == "svm" and len(x_train) > MAX_SVM_ROWS:
                raise PipelineError(
                    f"The support vector machine is limited to {MAX_SVM_ROWS:,} training rows here.", "TOO_LARGE")
            if key == "knn" and len(x_train) < 5:
                raise PipelineError("K-Nearest Neighbors needs at least 5 training rows.", "TOO_FEW_ROWS")
            if not spec.allows_missing and np.isnan(x_train).any():
                gaps = [f for i, f in enumerate(features) if np.isnan(x_train[:, i]).any()]
                raise PipelineError(
                    f"{spec.name} cannot read missing values. Add a fill step for {', '.join(gaps[:8])}.",
                    "MISSING_VALUES")
            estimator = spec.build(recipe.split.seed)
            with python_warnings.catch_warnings(record=True) as caught:
                python_warnings.simplefilter("always")
                estimator.fit(x_train, y_train)
            notes = sorted({str(w.message).split("\n")[0][:200] for w in caught
                            if "converge" in str(w.message).lower()})
            pipeline = FittedPipeline(key, estimator, prepared.fitted, typed_inputs, features,
                                      target.name, target.negative, target.positive, digest)
            scored = pipeline.score(holdout[inputs])
            truth = (target.keys.loc[scored.rows] == target.positive).to_numpy().astype(int)
            if len(np.unique(truth)) != 2:
                raise PipelineError(
                    "The test rows that can be scored contain only one target value, so the scores are undefined.",
                    "TOO_FEW_ROWS")
            metrics, confusion = score_metrics(truth, scored.scores, scored.predicted)
            unscored_counts.append(len(holdout) - len(scored.rows))
            entry.update(metrics=metrics, confusion_matrix=confusion, warnings=notes,
                         test_rows=len(scored.rows), test_positive=int(truth.sum()),
                         test_rows_unscored=len(holdout) - len(scored.rows))
            pipelines[key] = pipeline
        except PipelineError as exc:
            entry["error"] = exc.message
        except Exception as exc:  # a library failure for one model must not lose the others
            entry["error"] = f"{spec.name} could not be trained: {str(exc).splitlines()[0][:200]}"
        entry["training_time"] = round((time.perf_counter() - started) * 1000, 1)
        entry["trained_at"] = datetime.now(timezone.utc).isoformat()
        results.append(entry)

    resampled = prepared.resampled
    train_positive = int((target.keys.loc[prepared.train.index] == target.positive).sum())
    evaluation = {
        "target": target.name,
        "positive_class": target.positive,
        "negative_class": target.negative,
        "test_size": recipe.split.test_size,
        "seed": recipe.split.seed,
        "rows_uploaded": len(df),
        "rows_without_target": len(df) - len(target.keys),
        "train_rows": len(prepared.train),
        "train_positive": train_positive,
        "train_rows_used": len(x_train),
        "train_positive_used": int(y_train.sum()),
        "synthetic_rows": resampled.synthetic if resampled else 0,
        "duplicated_rows": resampled.duplicated if resampled else 0,
        "undersampled_rows": len(resampled.removed) if resampled else 0,
        "test_rows": len(holdout),
        "test_positive": int((target.keys.loc[holdout.index] == target.positive).sum()),
        # The most any model left out; each result carries its own count.
        "test_rows_unscored": max(unscored_counts, default=len(holdout)),
        "features": len(features),
    }
    return TrainingRun(results, pipelines, evaluation, holdout)

