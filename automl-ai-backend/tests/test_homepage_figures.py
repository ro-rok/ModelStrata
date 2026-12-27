"""The number on the homepage is the one the engine gives today."""
import json

from experiments.homepage_sample import SITE, result


def test_homepage_result_is_reproducible():
    assert json.loads((SITE / "run.json").read_text()) == result()
