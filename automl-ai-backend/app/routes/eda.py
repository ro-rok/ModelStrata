"""Statistics of the file as uploaded."""
import numpy as np
from fastapi import APIRouter, Depends

from app import sessions, store
from app.ml.values import NUMERIC, key_of, kind_of, to_json

router = APIRouter()
MAX_CORRELATION_COLUMNS = 30


def _numeric(series) -> dict:
    values = series.replace([np.inf, -np.inf], np.nan).dropna()
    if not len(values):
        return {k: None for k in ("mean", "median", "std", "min", "max", "q25", "q75", "skewness")}
    stats = {"mean": values.mean(), "median": values.median(), "std": values.std(), "min": values.min(),
             "max": values.max(), "q25": values.quantile(0.25), "q75": values.quantile(0.75),
             "skewness": values.skew()}
    return {k: to_json(float(v)) for k, v in stats.items()}


def _histogram(series, bins: int = 20) -> dict | None:
    values = series.to_numpy(dtype="float64", na_value=np.nan)
    values = values[np.isfinite(values)]
    if not len(values):
        return None
    counts, edges = np.histogram(values, bins=bins)
    return {"counts": counts.tolist(), "edges": [float(e) for e in edges]}


@router.get("/summary")
def summary(session: store.Session = Depends(sessions.require_session)):
    df = session.df
    numeric = [c for c in df.columns if kind_of(df[c]) == NUMERIC]
    other = [c for c in df.columns if c not in numeric]
    categorical = {}
    for column in other:
        counts = df[column].dropna().map(key_of).value_counts()
        categorical[column] = {
            "unique_count": int(len(counts)),
            "top_values": [{"value": v, "count": int(n)} for v, n in counts.head(10).items()]}
    shown = numeric[:MAX_CORRELATION_COLUMNS]
    correlations = df[shown].corr() if len(shown) > 1 else None
    return {
        "row_count": len(df),
        "column_count": len(df.columns),
        "numerical_summary": {c: _numeric(df[c]) for c in numeric},
        "categorical_summary": categorical,
        "histograms": {c: _histogram(df[c]) for c in numeric},
        "missing_values": {c: {"count": int(n)} for c, n in df.isna().sum().items() if n},
        "correlation_columns": shown if correlations is not None else [],
        "correlations": [] if correlations is None
        else [[to_json(v) for v in row] for row in correlations.to_numpy()],
    }
