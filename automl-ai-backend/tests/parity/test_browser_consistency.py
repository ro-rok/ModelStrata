"""
29. The server's preparation, fitted on every row, gives the same table as the browser engine that
draws the homepage illustration. The workspace itself shows only server results.
"""
import pandas as pd
import pytest

from app.ml.engine import apply_step, fit_step
from app.ml.recipe import parse_recipe
from tests.parity import compare, corpus

pytestmark = pytest.mark.skipif(compare.available() is not None, reason=str(compare.available()))


def to_step(index: int, op: dict) -> dict:
    base = {"id": f"s{index}", "columns": op["columns"] if op["kind"] == "transform" else [op["column"]]}
    if op["kind"] == "clean":
        strategy = op["strategy"]
        if strategy == "drop_rows":
            return {**base, "op": "drop_missing_rows"}
        if strategy.endswith("_fill"):
            return {**base, "op": "fill_direction", "method": strategy.removesuffix("_fill")}
        return {**base, "op": "impute", "method": strategy.removeprefix("fill_")}
    if op["type"] == "encoding":
        # The browser leaves out the first one-hot level, as the earlier server did.
        return {**base, "op": "encode", "method": op["method"], "drop_first": op["method"] == "onehot"}
    return {**base, "op": "scale" if op["type"] == "scaling" else "skew", "method": op["method"]}


def server_table(df: pd.DataFrame, ops: list[dict]) -> pd.DataFrame:
    recipe = parse_recipe({"steps": [to_step(i, op) for i, op in enumerate(ops)]})
    for step in recipe.steps:
        fitted, _ = fit_step(step, df)
        df = apply_step(fitted, df).df
    return df


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    folder = tmp_path_factory.mktemp("parity")
    data = corpus.datasets(folder)
    job = {name: {"path": str(path), "schema": schema, "rows": len(df), "cases": corpus.cases(df, schema)}
           for name, (path, df, schema) in data.items()}
    return data, job, compare.browser_results(job, folder)


@pytest.mark.parametrize("name", [*corpus.SAMPLE_NAMES, "edge"])
def test_server_and_browser_agree(run, name):
    data, job, browser = run
    df = data[name][1]
    failures = {}
    for case in job[name]["cases"]:
        found = compare.difference(server_table(df, case["ops"]), browser[f"{name}|{case['name']}"])
        if found:
            failures[case["name"]] = found
    print(f"{name}: {len(job[name]['cases']) - len(failures)} of {len(job[name]['cases'])} cases agree")
    assert not failures, failures
