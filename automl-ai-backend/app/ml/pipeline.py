"""A fitted pipeline: learned preparation plus a fitted model. Scoring never fits anything."""
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from app.ml.engine import Fitted, apply_step
from app.ml.models import DECISION, SPECS


@dataclass
class Scored:
    rows: list                      # row ids that got a score, in input order
    scores: np.ndarray
    predicted: np.ndarray           # 1 = the positive class
    unscored: dict = field(default_factory=dict)   # row id -> reason
    notes: dict = field(default_factory=dict)      # row id -> warnings


def required_columns(original: list[str], target: str, steps) -> list[str]:
    """Original columns a new file must have. A column dropped before anything reads it is not needed."""
    needed = []
    for column in original:
        if column == target:
            continue
        first = next((s for s in steps if s.op != "resample" and column in s.columns), None)
        if first is None or first.op != "drop_columns":
            needed.append(column)
    return needed


def transform(fitted: list[Fitted], raw: pd.DataFrame) -> tuple[pd.DataFrame, dict, dict]:
    df, dropped, unseen = raw, {}, {}
    for item in fitted:
        if item.step.op == "drop_columns":
            df = df.drop(columns=[c for c in item.step.columns if c in df.columns])
            continue
        applied = apply_step(item, df)
        df = applied.df
        dropped.update(applied.dropped)
        for row, notes in applied.unseen.items():
            unseen.setdefault(row, []).extend(notes)
    return df, dropped, unseen


def matrix(df: pd.DataFrame, names: list[str]) -> np.ndarray:
    if not len(df):
        return np.empty((0, len(names)))
    return np.column_stack([df[n].to_numpy(dtype="float64", na_value=np.nan) for n in names])


@dataclass
class FittedPipeline:
    model_type: str
    estimator: Any
    steps: list[Fitted]
    inputs: list[tuple[str, str]]   # (original column, kind) a new file must have
    features: list[str]             # columns the model reads, in order
    target: str
    negative: str
    positive: str
    recipe_hash: str

    @property
    def score_type(self) -> str:
        return SPECS[self.model_type].score_type

    def score(self, raw: pd.DataFrame) -> Scored:
        """`raw` holds the input columns, indexed by row id."""
        df, unscored, notes = transform(self.steps, raw)
        x = matrix(df, self.features)
        gaps = np.isnan(x)
        bad = np.isinf(x).any(axis=1)
        allows_missing = SPECS[self.model_type].allows_missing
        if not allows_missing:
            bad |= gaps.any(axis=1)
        for position in np.flatnonzero(bad):
            names = [n for i, n in enumerate(self.features) if not np.isfinite(x[position, i])]
            unscored[df.index[position]] = (
                f"missing or unusable value in {', '.join(names[:5])}, and the recipe has no fill for it")
        keep = ~bad
        rows = list(df.index[keep])
        x = x[keep]
        if allows_missing:
            for position in np.flatnonzero(np.isnan(x).any(axis=1)):
                notes.setdefault(rows[position], []).append("has a missing value, which the model handles itself")
        if not rows:
            return Scored([], np.empty(0), np.empty(0, dtype=int), unscored, notes)
        if self.score_type == DECISION:
            scores = self.estimator.decision_function(x)
        else:
            scores = self.estimator.predict_proba(x)[:, 1]
        predicted = np.asarray(self.estimator.predict(x)).astype(int)
        return Scored(rows, np.asarray(scores, dtype="float64"), predicted, unscored,
                      {r: n for r, n in notes.items() if r in set(rows)})
