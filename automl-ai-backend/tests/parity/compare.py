"""Run the browser engine and compare its tables with a server's."""
import json
import math
import shutil
import subprocess
from pathlib import Path

import pandas as pd

from app.ml.values import to_json

HERE = Path(__file__).resolve().parent
ESBUILD = HERE.parents[2] / "automl-ai-frontend" / "node_modules" / ".bin" / "esbuild"


def available() -> str | None:
    """Why the comparison cannot run, or None if it can."""
    if not shutil.which("node"):
        return "Node is not installed"
    if not ESBUILD.exists():
        return "frontend dependencies are not installed (npm ci in automl-ai-frontend)"
    return None


def browser_results(job: dict, folder: Path) -> dict:
    bundle, job_path, out_path = folder / "engine.mjs", folder / "job.json", folder / "out.json"
    subprocess.run([str(ESBUILD), str(HERE / "entry.ts"), "--bundle", "--platform=node", "--format=esm",
                    f"--outfile={bundle}", "--log-level=warning"], check=True, capture_output=True, text=True)
    job_path.write_text(json.dumps(job))
    subprocess.run(["node", str(bundle), str(job_path), str(out_path)], check=True, capture_output=True, text=True)
    return json.loads(out_path.read_text())


def _same(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, str) or isinstance(b, str):
        return str(a).lower() == str(b).lower()
    return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-9)


def difference(server: pd.DataFrame, browser: dict) -> str | None:
    """None when both tables hold the same rows, columns and values."""
    if "error" in browser:
        return f"the browser refused: {browser['error']}"
    columns = [str(c) for c in server.columns]
    if sorted(columns) != sorted(browser["columns"]):
        return f"columns differ: only server {sorted(set(columns) - set(browser['columns']))[:4]}, " \
               f"only browser {sorted(set(browser['columns']) - set(columns))[:4]}"
    if [int(i) for i in server.index] != [i for i, _ in browser["rows"]]:
        return f"rows differ: server {len(server)}, browser {len(browser['rows'])}"
    for position, column in enumerate(browser["columns"]):
        mine = [to_json(v) for v in server[column].tolist()]
        theirs = [values[position] for _, values in browser["rows"]]
        wrong = [i for i, (a, b) in enumerate(zip(mine, theirs)) if not _same(a, b)]
        if wrong:
            return f"{column}: {len(wrong)} cells differ, first server={mine[wrong[0]]!r} browser={theirs[wrong[0]]!r}"
    return None
