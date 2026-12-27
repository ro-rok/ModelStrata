"""
The cases on which the server's preparation and the browser table engine are compared: three of the
public sample files and a small random table with awkward values.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from app.sessions import parse_file, schema_of

SAMPLES = Path(__file__).resolve().parents[3] / "automl-ai-frontend" / "public" / "sample"
SAMPLE_NAMES = ("stroke", "heart", "water_potability")
SCALING = ("standard", "minmax", "robust", "maxabs")
ENCODING = ("onehot", "label", "ordinal", "binary")


def edge_table(rows: int = 60, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    def gappy(values):
        out = np.array(values, dtype=object)
        out[rng.random(rows) < 0.15] = None
        return out

    return pd.DataFrame({
        "a": gappy(rng.choice([1, 2, 2, 5, 9, 100], rows)),
        "b": gappy(rng.uniform(-50, 50, rows).round(6)),
        "c": rng.choice([0, 0, 0, 7], rows),
        "flag": rng.choice([True, False], rows),
        "text": gappy(rng.choice(["yes", "no", "Yes", "zeta", "Alpha", "éclair"], rows)),
        "target": np.arange(rows) % 2,
    })


def datasets(folder: Path) -> dict:
    """name -> (path of the CSV, the table as the server reads it, its schema)."""
    edge = folder / "edge.csv"
    edge_table().to_csv(edge, index=False)
    out = {}
    for name, path in [*((n, SAMPLES / f"{n}.csv") for n in SAMPLE_NAMES), ("edge", edge)]:
        df = parse_file(path.read_bytes(), path.name)
        out[name] = (path, df, schema_of(df))
    return out


def cases(df: pd.DataFrame, schema: list[dict]) -> list[dict]:
    """Each case is a list of browser operations; the last one is the operation under test."""
    kinds = {s["column"]: s["inferred_type"] for s in schema}
    gaps = [c for c in df.columns if df[c].isna().any()]

    def clean(column, strategy):
        return {"kind": "clean", "column": column, "strategy": strategy}

    def change(kind, method, column):
        return {"kind": "transform", "type": kind, "method": method, "columns": [column]}

    fill_all = [clean(c, "fill_median" if kinds[c] == "numerical" else "fill_mode") for c in gaps]
    out = []
    for column in gaps:
        strategies = ["drop_rows", "fill_mode", "forward_fill", "backward_fill"]
        if kinds[column] == "numerical":
            strategies += ["fill_mean", "fill_median"]
        out += [{"name": f"{s}:{column}", "ops": [clean(column, s)]} for s in strategies]
    for column in df.columns:
        if kinds[column] == "numerical" and df[column].nunique() > 2 and column.lower() != "id":
            out += [{"name": f"{m}:{column}", "ops": [*fill_all, change("skew_correction", m, column)]}
                    for m in ("log", "sqrt")]
            out += [{"name": f"{m}:{column}", "ops": [*fill_all, change("scaling", m, column)]} for m in SCALING]
        if kinds[column] == "categorical":
            out += [{"name": f"{m}:{column}", "ops": [*fill_all, change("encoding", m, column)]} for m in ENCODING]
    return out
