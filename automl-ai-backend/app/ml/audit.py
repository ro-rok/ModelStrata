"""
Leakage audit: does any preparation see rows that are later used to measure the model?

It reads the order of a recipe against the split and nothing else, so it needs no data. A step marked
`before_split` runs on the whole table, test rows included.
"""
from app.ml.recipe import Recipe

SCOPE = (
    "This audit checks the order of preparation steps against the split. It cannot see leakage that is already in "
    "the columns, such as a value recorded after the outcome, the same record appearing twice, or rows that share a "
    "person or a time period."
)

CRITICAL, MODERATE = "critical", "moderate"


def _learned(step) -> str | None:
    """What a step takes from the rows it is fitted on. None if it learns nothing."""
    method = getattr(step, "method", None)
    if step.op == "impute" and method != "constant":
        return f"the {'most common value' if method == 'mode' else method} used to fill gaps"
    if step.op == "encode" and method != "binary":
        return "the list of categories"
    if step.op == "skew" and method in ("boxcox", "yeojohnson"):
        return "the power of the transform"
    if step.op == "scale":
        return "the statistics used to scale"
    if step.op == "fill_direction":
        return "values copied from neighbouring rows"
    return None


def findings(recipe: Recipe) -> list[dict]:
    """The leaking steps, in recipe order."""
    out = []
    for position, step in enumerate(recipe.steps):
        if not step.before_split:
            continue
        where = {"step_id": step.id, "step": position + 1, "op": step.op}
        if step.op == "resample":
            made_up = step.method == "smote"
            out.append({**where, "code": "LEAKAGE_BALANCE_BEFORE_SPLIT", "severity": CRITICAL,
                        "title": "Classes are balanced before the split",
                        "detail": (
                            "Synthetic rows are interpolated between real rows, including rows that then become test "
                            "rows, and land on both sides of the split. The test set is no longer new to the model and "
                            "no longer has the real class balance." if made_up else
                            "Rows are repeated or removed before the split, so copies of one row can land in both "
                            "training and test, and the test set no longer has the real class balance."),
                        "fix": "Split first, then balance the training rows only."})
        elif _learned(step):
            out.append({**where, "code": "LEAKAGE_FIT_BEFORE_SPLIT", "severity": MODERATE,
                        "title": "A step learns from every row before the split",
                        "detail": f"It takes {_learned(step)} from the whole table, so the test rows help prepare "
                                  "the data the model learns from.",
                        "fix": "Split first, fit this step on the training rows, then apply it to the test rows."})
    return out


def audit(recipe: Recipe) -> dict:
    found = findings(recipe)
    codes = {f["code"] for f in found}
    checks = [
        {"label": "Nothing that learns from the data runs before the split",
         "passed": "LEAKAGE_FIT_BEFORE_SPLIT" not in codes},
        {"label": "Classes are balanced after the split, on training rows only",
         "passed": "LEAKAGE_BALANCE_BEFORE_SPLIT" not in codes},
    ]
    return {"passed": not found, "findings": found, "checks": checks, "scope": SCOPE,
            "has_balancing": any(s.op == "resample" for s in recipe.steps)}
