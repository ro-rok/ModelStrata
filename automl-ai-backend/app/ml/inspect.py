"""What a recipe does to the table: overall, and before and after any one step."""
import numpy as np
import pandas as pd

from app.ml import audit
from app.ml.engine import training_blockers
from app.ml.errors import PipelineError
from app.ml.recipe import Recipe
from app.ml.training import Prepared, feature_problems, prepare
from app.ml.values import NUMERIC, TEXT, key_of, kind_of, records, to_json

MAX_SHOWN_COLUMNS = 14
MAX_CATEGORIES = 12


def report(df: pd.DataFrame, recipe: Recipe) -> dict:
    """Whether the recipe runs on this table, what comes out, and whether models can be trained on it."""
    try:
        done = prepare(df, recipe)
    except PipelineError as exc:
        return {"ok": False, "errors": [{"step_id": exc.step_id, "message": exc.message, "code": exc.code}],
                "warnings": [], "trainable": False, "blockers": training_blockers(recipe), "output": None,
                "mode": None, "target": None, "leakage": audit.findings(recipe)}

    problems = feature_problems(done)
    blockers = list(done.blockers)
    if problems["text"]:
        blockers.append({"step_id": None, "code": "NOT_NUMERIC",
                         "message": f"Encode or drop these text columns: {', '.join(problems['text'][:8])}."})
    if not problems["features"]:
        blockers.append({"step_id": None, "code": "NO_FEATURES", "message": "There are no columns left to learn from."})
    frame = done.train
    columns = [{"name": c, "kind": kind_of(frame[c]), "missing": int(frame[c].isna().sum())} for c in frame.columns]
    resampled = done.resampled
    return {
        "ok": True,
        "errors": [],
        "leakage": [],  # a leaking recipe cannot get this far
        "warnings": done.warnings,
        "trainable": not blockers,
        "blockers": blockers,
        "missing_in_features": problems["missing"],
        "mode": done.mode,
        "target": None if done.target is None else {
            "name": done.target.name, "positive_class": done.target.positive,
            "negative_class": done.target.negative},
        "output": {
            "train_rows": len(done.train),
            "test_rows": len(done.test),
            "rows_removed": len(done.dropped),
            "columns": columns,
            "train_rows_after_balancing": len(resampled.x) if resampled else None,
            "synthetic_rows": resampled.synthetic if resampled else 0,
        },
    }


def _summary(series: pd.Series) -> dict:
    values = series.to_numpy(dtype="float64", na_value=np.nan)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"count": 0, "mean": None, "std": None, "min": None, "max": None}
    return {"count": int(len(values)), "mean": to_json(values.mean()),
            "std": to_json(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "min": to_json(values.min()), "max": to_json(values.max())}


def _categories(series: pd.Series) -> dict:
    counts = series.dropna().map(key_of).value_counts()
    return {"distinct": int(len(counts)),
            "top": [{"value": k, "count": int(n)} for k, n in counts.head(MAX_CATEGORIES).items()]}


def _column_profile(frame: pd.DataFrame, name: str) -> dict | None:
    if name not in frame.columns:
        return None
    series = frame[name]
    kind = kind_of(series)
    body = _summary(series) if kind == NUMERIC else _categories(series)
    return {"kind": kind, "missing": int(series.isna().sum()), **body}


def _changed(before: pd.Series, after: pd.Series) -> pd.Series:
    """Cells whose value differs. Both gaps count as equal; 1 and 1.0 are equal."""
    if kind_of(before) != TEXT and kind_of(after) != TEXT:
        a = before.to_numpy(dtype="float64", na_value=np.nan)
        b = after.to_numpy(dtype="float64", na_value=np.nan)
        same = (a == b) | (np.isnan(a) & np.isnan(b))
    else:
        a = before.astype(object).map(key_of, na_action="ignore")
        b = after.astype(object).map(key_of, na_action="ignore")
        same = ((a == b) | (a.isna() & b.isna())).to_numpy()
    return pd.Series(~same, index=before.index)


def _partitions(done: Prepared) -> list[tuple[str, pd.DataFrame]]:
    if done.mode == "all_rows":
        return [("all", done.train)]
    return [("train", done.train), ("test", done.test)]


def _class_counts(done: Prepared, labels: np.ndarray | None = None, index=None) -> dict | None:
    target = done.target
    if target is None:
        return None
    if labels is None:
        labels = (target.keys.reindex(index).dropna() == target.positive).to_numpy()
    positive = int(np.sum(labels))
    return {"positive": positive, "negative": int(len(labels) - positive)}


def inspect_step(df: pd.DataFrame, recipe: Recipe, position: int, offset: int = 0, limit: int = 20,
                 changed_only: bool = True) -> dict:
    """Before and after step `position`, fitted on the training rows exactly as training does it."""
    if not 0 <= position < len(recipe.steps):
        raise PipelineError("That step is not in the recipe.", "UNKNOWN_STEP")
    step = recipe.steps[position]
    before = prepare(df, recipe, upto=position)
    after = prepare(df, recipe, upto=position + 1)

    base = {"step_id": step.id, "op": step.op, "mode": after.mode, "offset": offset, "limit": limit,
            "warnings": [w for w in after.warnings if w["step_id"] == step.id]}
    if step.op == "resample":
        return {**base, **_inspect_resample(after, offset, limit)}

    parts_before, parts_after = dict(_partitions(before)), dict(_partitions(after))
    first_before, first_after = next(iter(parts_before.values())), next(iter(parts_after.values()))
    added = [c for c in first_after.columns if c not in first_before.columns]
    removed = [c for c in first_before.columns if c not in first_after.columns]
    common = [c for c in first_before.columns if c in first_after.columns]

    partitions, changed_cells, changed_mask = [], {}, {}
    removed_rows: dict = {}
    for name, old in parts_before.items():
        new = parts_after[name]
        gone = old.index.difference(new.index, sort=False)
        for row in gone:
            removed_rows[row] = name
        kept = new.index
        for column in common:
            mask = _changed(old.loc[kept, column], new[column])
            if mask.any():
                changed_cells[column] = changed_cells.get(column, 0) + int(mask.sum())
                changed_mask.setdefault(column, set()).update(kept[mask.to_numpy()])
        partitions.append({
            "name": name,
            "rows_before": len(old), "rows_after": len(new),
            "columns_before": len(old.columns), "columns_after": len(new.columns),
            "missing_before": int(old.isna().sum().sum()), "missing_after": int(new.isna().sum().sum()),
            "classes_before": _class_counts(before, index=old.index),
            "classes_after": _class_counts(after, index=new.index),
        })

    affected = list(dict.fromkeys([*(c for c in step.columns), *removed, *added]))
    profiles = [{"column": c, "before": _column_profile(first_before, c), "after": _column_profile(first_after, c)}
                for c in affected[:MAX_SHOWN_COLUMNS * 2]]

    shown_before = [c for c in affected if c in first_before.columns][:MAX_SHOWN_COLUMNS]
    shown_after = [c for c in affected if c in first_after.columns][:MAX_SHOWN_COLUMNS]
    all_before = pd.concat([p[[*shown_before]] for p in parts_before.values()]) if shown_before else None
    all_after = pd.concat([p[[*shown_after]] for p in parts_after.values()]) if shown_after else None
    membership = {row: name for name, p in parts_before.items() for row in p.index}
    touched = set(removed_rows)
    for rows in changed_mask.values():
        touched |= rows
    reshaped = bool(added or removed)
    candidates = sorted(membership if (reshaped or not changed_only or not touched) else touched)
    page = candidates[offset:offset + limit]

    old_rows = records(all_before.loc[page]) if all_before is not None else [{} for _ in page]
    present = [r for r in page if r not in removed_rows]
    new_rows = dict(zip(present, records(all_after.loc[present]) if all_after is not None else [{} for _ in present]))
    sample = []
    for row, old in zip(page, old_rows):
        flags = [c for c, rows in changed_mask.items() if row in rows]
        status = "removed" if row in removed_rows else "changed" if flags else "kept"
        sample.append({"row": int(row), "partition": membership[row], "status": status,
                       "before": old, "after": new_rows.get(row), "changed": flags})

    return {
        **base,
        "partitions": partitions,
        "columns_added": added,
        "columns_removed": removed,
        "rows_removed": len(removed_rows),
        "rows_added": 0,
        "changed_cells": changed_cells,
        "profiles": profiles,
        "sample_columns_before": shown_before,
        "sample_columns_after": shown_after,
        "sample": sample,
        "sample_total": len(candidates),
    }


def _inspect_resample(done: Prepared, offset: int, limit: int) -> dict:
    """Balancing touches training rows only, so the held-out rows are reported unchanged."""
    if done.resampled is None:
        raise PipelineError("Balancing needs a valid two-value target and a train and test split.", "NOT_TRAINABLE")
    result, train, target = done.resampled, done.train, done.target
    shown = [c for c in train.columns if c != target.name][:MAX_SHOWN_COLUMNS - 1]
    partitions = [
        {"name": "train", "rows_before": len(train), "rows_after": len(result.x),
         "columns_before": len(train.columns), "columns_after": len(train.columns),
         "missing_before": int(train.isna().sum().sum()),
         "missing_after": int(result.x.isna().sum().sum()),
         "classes_before": _class_counts(done, index=train.index),
         "classes_after": _class_counts(done, labels=result.y)},
        {"name": "test", "rows_before": len(done.test), "rows_after": len(done.test),
         "columns_before": len(done.test.columns), "columns_after": len(done.test.columns),
         "missing_before": int(done.test.isna().sum().sum()), "missing_after": int(done.test.isna().sum().sum()),
         "classes_before": _class_counts(done, index=done.test.index),
         "classes_after": _class_counts(done, index=done.test.index)},
    ]

    seen: set = set()
    changes = []  # (position in the balanced table or None, row id or None, status)
    for position, row in enumerate(result.origin):
        if row is None:
            changes.append((position, None, "synthetic"))
        elif row in seen:
            changes.append((position, row, "duplicate"))
        else:
            seen.add(row)
    changes.extend((None, row, "removed") for row in result.removed)
    sample = []
    for position, row, status in changes[offset:offset + limit]:
        values = records(result.x.iloc[[position]][shown])[0] if position is not None else None
        original = records(train.loc[[row], shown])[0] if row is not None else None
        label = int(result.y[position]) if position is not None else int(target.keys[row] == target.positive)
        sample.append({"row": None if row is None else int(row), "partition": "train", "status": status,
                       "before": original, "after": values if status != "removed" else None,
                       "changed": [], "label": target.positive if label else target.negative})
    return {
        "partitions": partitions,
        "columns_added": [],
        "columns_removed": [],
        "rows_removed": len(result.removed),
        "rows_added": result.synthetic + result.duplicated,
        "synthetic_rows": result.synthetic,
        "duplicated_rows": result.duplicated,
        "changed_cells": {},
        "profiles": [],
        "sample_columns_before": shown,
        "sample_columns_after": shown,
        "sample": sample,
        "sample_total": len(changes),
    }
