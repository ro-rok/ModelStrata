"""
Fits and applies recipe steps. `fit_step` is the only function here that learns anything from data;
`apply_step` uses what was learned and never looks at the rest of the table to decide a value.
"""
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from app.config import MAX_FEATURES, MAX_ONEHOT_CATEGORIES
from app.ml import audit
from app.ml.errors import PipelineError
from app.ml.libraries import load
from app.ml.recipe import Recipe
from app.ml.values import BOOLEAN, NUMERIC, TEXT, key_of, kind_of, ordered_keys

SCALERS = {"standard": "StandardScaler", "minmax": "MinMaxScaler", "robust": "RobustScaler", "maxabs": "MaxAbsScaler"}


@dataclass
class Fitted:
    step: Any
    state: dict = field(default_factory=dict)


@dataclass
class Applied:
    """What applying one step did, row by row, for reporting."""

    df: pd.DataFrame
    dropped: dict[Any, str] = field(default_factory=dict)  # row id -> why
    unseen: dict[Any, list[str]] = field(default_factory=dict)  # row id -> notes


def _names(columns: list[str]) -> str:
    return ", ".join(f'"{c}"' for c in columns[:8]) + (f" and {len(columns) - 8} more" if len(columns) > 8 else "")


def check_order(recipe: Recipe) -> None:
    """Rules about where steps may sit, independent of the data. A leaking order is never run."""
    leaks = audit.findings(recipe)
    if leaks:
        worst = next((f for f in leaks if f["severity"] == audit.CRITICAL), leaks[0])
        raise PipelineError(f"Data leakage: {worst['title'].lower()}. {worst['fix']}", worst["code"],
                            worst["step_id"])
    for position, step in enumerate(recipe.steps):
        if step.op == "resample" and position != len(recipe.steps) - 1:
            raise PipelineError(
                "Class balancing has to be the last step. It only changes the training rows, so anything after it "
                "would be fitted on added or removed rows.", "STEP_ORDER", step.id)
        if step.op != "resample" and recipe.target and recipe.target in step.columns:
            raise PipelineError(f'"{recipe.target}" is the target and cannot be prepared.', "STEP_TARGET", step.id)


def training_blockers(recipe: Recipe) -> list[dict]:
    """Steps that can prepare a table for download but cannot be repeated on new rows."""
    return [
        {
            "step_id": s.id,
            "message": "Copying the value above or below depends on row order. A random train and test split, and a "
                       "new file to predict, do not keep that order. Fill with the median, mean, most common value "
                       "or a fixed value instead to train.",
        }
        for s in recipe.steps if s.op == "fill_direction"
    ]


def _require(df: pd.DataFrame, step, columns: list[str]) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise PipelineError(
            f"{_names(missing)} is not in the table at this step. An earlier step may have dropped or replaced it.",
            "UNKNOWN_COLUMN", step.id)


def _require_numeric(df: pd.DataFrame, step, what: str) -> None:
    bad = [c for c in step.columns if kind_of(df[c]) == TEXT]
    if bad:
        raise PipelineError(f"{what} needs numbers, and {_names(bad)} holds text. Encode it first.",
                            "NOT_NUMERIC", step.id)


def _floats(series: pd.Series) -> np.ndarray:
    return series.to_numpy(dtype="float64", na_value=np.nan)


def _fill_value(step, series: pd.Series, column: str):
    kind = kind_of(series)
    raw = step.value
    if kind == NUMERIC:
        try:
            number = float(raw)
        except (TypeError, ValueError):
            number = np.nan
        if not np.isfinite(number) or isinstance(raw, bool):
            raise PipelineError(f'"{column}" holds numbers, so the value must be a number.', "BAD_VALUE", step.id)
        return number
    if kind == BOOLEAN:
        word = str(raw).strip().lower()
        if word not in ("true", "false"):
            raise PipelineError(f'"{column}" holds true or false, so the value must be one of those.',
                                "BAD_VALUE", step.id)
        return word == "true"
    return raw if isinstance(raw, str) else key_of(raw)


def fit_step(step, train: pd.DataFrame) -> tuple[Fitted, list[str]]:
    """Learn what this step needs from the training rows. Returns the fitted step and any warnings."""
    warnings: list[str] = []
    state: dict = {}
    _require(train, step, step.columns)

    if step.op in ("drop_columns", "drop_missing_rows"):
        pass

    elif step.op == "impute":
        for column in step.columns:
            series = train[column]
            if step.method in ("mean", "median"):
                if kind_of(series) != NUMERIC:
                    raise PipelineError(f'"{column}" does not hold numbers, so it has no {step.method}.',
                                        "NOT_NUMERIC", step.id)
                value = series.mean() if step.method == "mean" else series.median()
            elif step.method == "mode":
                mode = series.mode(dropna=True)
                value = mode.iloc[0] if len(mode) else np.nan
            else:
                value = _fill_value(step, series, column)
            if pd.isna(value):
                raise PipelineError(f'"{column}" has no values in the training rows to fill from.',
                                    "NOTHING_TO_FIT", step.id)
            state[column] = value

    elif step.op == "fill_direction":
        pass

    elif step.op == "encode":
        for column in step.columns:
            keys = ordered_keys(train[column])
            if step.method != "binary" and not keys:
                raise PipelineError(f'"{column}" has no values in the training rows.', "NOTHING_TO_FIT", step.id)
            if step.method == "onehot":
                if len(keys) > MAX_ONEHOT_CATEGORIES:
                    raise PipelineError(
                        f'"{column}" has {len(keys):,} distinct values. One-hot is limited to '
                        f"{MAX_ONEHOT_CATEGORIES}; drop the column or use label encoding.", "TOO_MANY_CATEGORIES", step.id)
            if step.method == "binary" and "yes" not in keys:
                warnings.append(f'"{column}" has no value "yes", so every row becomes 0.')
            state[column] = keys

    elif step.op == "skew":
        _require_numeric(train, step, "Skew correction")
        for column in step.columns:
            values = _floats(train[column])
            values = values[np.isfinite(values)]
            if step.method in ("log", "sqrt"):
                negatives = int((values < 0).sum())
                if negatives:
                    warnings.append(f'"{column}" has {negatives} negative values in the training rows; they become 0.')
                continue
            if len(values) < 2 or np.ptp(values) == 0:
                raise PipelineError(f'"{column}" has one value only, so {step.method} cannot be fitted to it.',
                                    "NOTHING_TO_FIT", step.id)
            if step.method == "boxcox":
                _, lam = load().stats.boxcox(np.clip(values, 1e-5, None))
            else:
                _, lam = load().stats.yeojohnson(values)
            state[column] = float(lam)

    elif step.op == "scale":
        _require_numeric(train, step, "Scaling")
        block = np.column_stack([_floats(train[c]) for c in step.columns])
        empty = [c for i, c in enumerate(step.columns) if not np.isfinite(block[:, i]).any()]
        if empty:
            raise PipelineError(f"{_names(empty)} has no values in the training rows to scale.",
                                "NOTHING_TO_FIT", step.id)
        state["scaler"] = getattr(load(), SCALERS[step.method])().fit(block)

    return Fitted(step, state), warnings


def apply_step(fitted: Fitted, df: pd.DataFrame) -> Applied:
    """Apply a fitted step to any rows. Learns nothing."""
    step, state = fitted.step, fitted.state
    _require(df, step, step.columns)
    out = Applied(df)

    if step.op == "drop_columns":
        out.df = df.drop(columns=step.columns)
        return out

    if step.op == "drop_missing_rows":
        gaps = df[step.columns].isna()
        bad = gaps.any(axis=1)
        for row, flags in gaps[bad].iterrows():
            out.dropped[row] = "missing value in " + ", ".join(flags[flags].index)
        out.df = df[~bad]
        return out

    df = df.copy()

    if step.op == "impute":
        for column in step.columns:
            value = state[column]
            if kind_of(df[column]) == NUMERIC:
                df[column] = df[column].astype("float64").fillna(float(value))
            else:
                df[column] = df[column].astype(object).where(df[column].notna(), value)
                if kind_of(pd.Series([value])) == BOOLEAN and df[column].notna().all():
                    df[column] = df[column].astype(bool)

    elif step.op == "fill_direction":
        for column in step.columns:
            df[column] = df[column].ffill() if step.method == "forward" else df[column].bfill()

    elif step.op == "encode":
        for column in step.columns:
            keys = state[column]
            values = df[column]
            spelled = values.map(key_of, na_action="ignore").astype(object)
            unseen = values.notna() & ~spelled.isin(keys)
            for row, value in zip(df.index[unseen], spelled[unseen]):
                out.unseen.setdefault(row, []).append(f'"{column}" has a value not seen in training')
            if step.method == "binary":
                df[column] = (spelled == "yes").astype("int64")
            elif step.method in ("label", "ordinal"):
                codes = {k: i for i, k in enumerate(keys)}
                coded = spelled.map(codes, na_action="ignore")
                coded[unseen] = -1
                df[column] = pd.to_numeric(coded)
            else:
                kept = keys[1:] if step.drop_first else keys
                names = [f"{column}_{k}" for k in kept]
                clash = [n for n in names if n in df.columns]
                if clash:
                    raise PipelineError(f"One-hot would create {_names(clash)}, which already exists.",
                                        "NAME_CLASH", step.id)
                hot = pd.DataFrame({n: (spelled == k).to_numpy(bool) for n, k in zip(names, kept)}, index=df.index)
                position = df.columns.get_loc(column)
                df = pd.concat([df.iloc[:, :position], hot, df.iloc[:, position + 1:]], axis=1)
        if len(df.columns) > MAX_FEATURES + 1:
            raise PipelineError(f"This step would make more than {MAX_FEATURES} columns.", "TOO_MANY_FEATURES", step.id)

    elif step.op == "skew":
        _require_numeric(df, step, "Skew correction")
        for column in step.columns:
            values = _floats(df[column]).copy()  # pandas may hand back a read-only view
            present = ~np.isnan(values)
            x = values[present]
            if step.method == "log":
                x = np.log1p(np.clip(x, 0, None))
            elif step.method == "sqrt":
                x = np.sqrt(np.clip(x, 0, None))
            elif step.method == "boxcox":
                x = load().special.boxcox(np.clip(x, 1e-5, None), state[column])
            elif len(x):
                x = load().stats.yeojohnson(x, lmbda=state[column])
            values[present] = x
            df[column] = values

    elif step.op == "scale":
        _require_numeric(df, step, "Scaling")
        if len(df):
            block = np.column_stack([_floats(df[c]) for c in step.columns])
            scaled = state["scaler"].transform(block)
            for i, column in enumerate(step.columns):
                df[column] = scaled[:, i]

    out.df = df
    return out
