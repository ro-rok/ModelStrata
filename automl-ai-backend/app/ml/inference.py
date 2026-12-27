"""Reads a new file, checks it against what a fitted pipeline expects, and scores it."""
import csv
import io
import re

import numpy as np
import pandas as pd

from app.config import MAX_PREDICT_ROWS
from app.ml.errors import PipelineError
from app.ml.pipeline import FittedPipeline
from app.ml.values import BOOLEAN, NUMERIC, to_json
from app.utils.csv_safety import to_csv

ID_NAME = re.compile(r"(^|[_\s\-])id$|^id$|identifier", re.IGNORECASE)
_TRUE, _FALSE = {"true", "1", "yes"}, {"false", "0", "no"}
MAX_ROW_NOTES = 5


def read_text_table(contents: bytes) -> pd.DataFrame:
    """Every cell as written, so that a wrong type can be named instead of silently converted."""
    if not contents.strip():
        raise PipelineError("The file is empty.", "EMPTY_FILE")
    if b"\x00" in contents[:4096]:
        raise PipelineError("This is not a text CSV file.", "INVALID_CSV")
    try:
        text = contents.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = contents.decode("latin-1")
    try:
        header = next(csv.reader(io.StringIO(text, newline=None)))
        df = pd.read_csv(io.StringIO(text, newline=None), dtype=str, index_col=False)
    except (StopIteration, ValueError, csv.Error, pd.errors.ParserError) as exc:
        raise PipelineError(f"The file could not be read as CSV: {str(exc).splitlines()[0][:200] if str(exc) else 'no rows'}",
                            "INVALID_CSV") from exc
    repeated = sorted({h for h in header if header.count(h) > 1})
    if repeated:
        raise PipelineError(f"These column names appear twice: {', '.join(repeated[:5])}.", "DUPLICATE_COLUMNS")
    if not len(df):
        raise PipelineError("The file has a header and no rows.", "EMPTY_FILE")
    df.columns = [str(c) for c in df.columns]
    df.index = pd.RangeIndex(1, len(df) + 1)  # data row number in the uploaded file
    return df


def type_inputs(text: pd.DataFrame, inputs: list[tuple[str, str]]) -> tuple[pd.DataFrame, dict]:
    """Convert the required columns to the kind seen in training. Returns bad rows with reasons."""
    missing = [c for c, _ in inputs if c not in text.columns]
    if missing:
        raise PipelineError(f"The file lacks these required columns: {', '.join(missing[:10])}.", "MISSING_COLUMNS")
    typed, invalid = {}, {}
    for column, kind in inputs:
        raw = text[column].astype(object).where(text[column].notna(), None)
        if kind == NUMERIC:
            values = pd.to_numeric(raw, errors="coerce").astype("float64")
            bad = raw.notna() & (values.isna() | np.isinf(values))
            values = values.where(~bad)
            expected = "a number"
        elif kind == BOOLEAN:
            words = raw.map(lambda v: str(v).strip().lower(), na_action="ignore")
            values = words.map({**{w: True for w in _TRUE}, **{w: False for w in _FALSE}}).astype(object)
            bad = raw.notna() & values.isna()
            if not bad.any() and values.notna().all():
                values = values.astype(bool)
            expected = "true or false"
        else:
            values, bad, expected = raw, pd.Series(False, index=text.index), "text"
        if bad.any() and bad.sum() == raw.notna().sum():
            raise PipelineError(
                f'Column "{column}" should hold {expected}, but none of its values do (for example "{str(raw[bad].iloc[0])[:40]}").',
                "WRONG_TYPE")
        for row, value in zip(text.index[bad], raw[bad]):
            invalid.setdefault(row, []).append(f'{column}: "{str(value)[:40]}" is not {expected}')
        typed[column] = values
    frame = pd.DataFrame(typed, index=text.index)
    return frame, {row: "; ".join(reasons[:3]) for row, reasons in invalid.items()}


def predict(pipeline: FittedPipeline, contents: bytes, id_column: str | None = None) -> dict:
    text = read_text_table(contents)
    if len(text) > MAX_PREDICT_ROWS:
        raise PipelineError(f"The file has {len(text):,} rows. One prediction request takes up to {MAX_PREDICT_ROWS:,}.",
                            "TOO_MANY_ROWS")
    names = [c for c, _ in pipeline.inputs]
    typed, invalid = type_inputs(text, pipeline.inputs)
    if id_column and id_column not in text.columns:
        raise PipelineError(f'The file has no column "{id_column}".', "MISSING_COLUMNS")
    ignored = [c for c in text.columns if c not in names]
    ids = [id_column] if id_column else [c for c in ignored if ID_NAME.search(c)][:3]

    scored = pipeline.score(typed.drop(index=list(invalid)))
    unscored = {**scored.unscored, **invalid}
    by_row = {r: (float(s), int(p)) for r, s, p in zip(scored.rows, scored.scores, scored.predicted)}

    rows, table = [], []
    for row in text.index:
        identifiers = [to_json(text.at[row, c]) if pd.notna(text.at[row, c]) else None for c in ids]
        notes = scored.notes.get(row, [])[:MAX_ROW_NOTES]
        if row in by_row:
            score, positive = by_row[row]
            label = pipeline.positive if positive else pipeline.negative
            entry = {"row": int(row), "status": "scored", "label": label, "positive": bool(positive),
                     "score": score, "reason": None, "notes": notes}
        else:
            entry = {"row": int(row), "status": "not_scored", "label": None, "positive": None,
                     "score": None, "reason": unscored.get(row, "not scored"), "notes": notes}
        entry["ids"] = identifiers
        rows.append(entry)
        table.append([entry["row"], *identifiers, entry["status"], entry["label"], entry["score"],
                      pipeline.score_type, entry["reason"], "; ".join(notes)])

    header = ["row", *ids, "status", "predicted_" + pipeline.target, "score_for_" + pipeline.positive,
              "score_type", "reason", "notes"]
    scored_count = sum(1 for r in rows if r["status"] == "scored")
    return {
        "score_type": pipeline.score_type,
        "target": pipeline.target,
        "positive_class": pipeline.positive,
        "negative_class": pipeline.negative,
        "id_columns": ids,
        "summary": {
            "rows": len(rows),
            "scored": scored_count,
            "not_scored": len(rows) - scored_count,
            "predicted_positive": sum(1 for r in rows if r["positive"]),
            "rows_with_notes": sum(1 for r in rows if r["notes"]),
            "ignored_columns": ignored,
        },
        "rows": rows,
        "csv": to_csv(header, table),
    }
