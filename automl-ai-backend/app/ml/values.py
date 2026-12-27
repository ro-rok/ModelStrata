"""How a cell's kind and identity are decided, the same way at training and at prediction."""
import math
from typing import Any

import numpy as np
import pandas as pd

NUMERIC, BOOLEAN, TEXT = "numeric", "boolean", "text"


def kind_of(series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series):
        return BOOLEAN
    if pd.api.types.is_numeric_dtype(series):
        return NUMERIC
    return TEXT


def key_of(value: Any) -> str:
    """One spelling per value, so that 1, 1.0 and numpy.int64(1) are the same category."""
    if isinstance(value, (bool, np.bool_)):
        return "True" if value else "False"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return str(int(value)) if float(value).is_integer() and abs(value) < 1e15 else repr(float(value))
    return str(value)


def ordered_keys(series: pd.Series) -> list[str]:
    """Distinct values, numbers in numeric order and everything else in text order."""
    values = pd.unique(series.dropna())
    if kind_of(series) == NUMERIC:
        values = sorted(values)
    else:
        values = sorted(values, key=str)
    return list(dict.fromkeys(key_of(v) for v in values))


def to_json(value: Any) -> Any:
    """A value the browser can read: no numpy types, no NaN, no infinity."""
    if value is None or value is pd.NA:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, str):
        return value
    return str(value)


def records(df: pd.DataFrame) -> list[dict[str, Any]]:
    columns = [(str(c), df[c].tolist()) for c in df.columns]
    return [{name: to_json(values[i]) for name, values in columns} for i in range(len(df))]
