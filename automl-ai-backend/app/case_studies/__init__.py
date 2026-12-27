"""Worked examples that ship with the app: a data sample, its recipes and a recorded benchmark."""
import json
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).parent

CATALOG = {
    "stroke-leakage": {
        "folder": "stroke",
        "title": "The 99% Accuracy Illusion — Stroke Prediction and Data Leakage",
        "summary": "An earlier notebook scored about 0.99 by balancing the classes before splitting the data. "
                   "See the faulty step, correct it and compare.",
    },
}
PIPELINES = ("incorrect", "corrected")


def folder(slug: str) -> Path:
    return ROOT / CATALOG[slug]["folder"]


@lru_cache
def benchmark(slug: str) -> dict:
    return json.loads((folder(slug) / "benchmark.v1.json").read_text())


@lru_cache
def recipe_document(slug: str, name: str) -> dict:
    return json.loads((folder(slug) / "recipes" / f"{name}.recipe.json").read_text())
