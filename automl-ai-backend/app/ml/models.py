"""The eight supported classifiers, with what each one can and cannot do."""
from dataclasses import dataclass
from typing import Any, Callable

from app.ml.libraries import load

PROBABILITY, DECISION = "probability", "decision"


@dataclass(frozen=True)
class ModelSpec:
    key: str
    name: str
    build: Callable[[int], Any]
    score_type: str = PROBABILITY
    allows_missing: bool = False
    seeded: bool = True
    note: str = ""


SPECS = {
    s.key: s for s in (
        ModelSpec("logistic", "Logistic Regression",
                  lambda seed: load().LogisticRegression(solver="liblinear", max_iter=100, random_state=seed)),
        ModelSpec("random_forest", "Random Forest",
                  lambda seed: load().RandomForestClassifier(n_estimators=100, max_depth=10, random_state=seed, n_jobs=1)),
        ModelSpec("decision_tree", "Decision Tree",
                  lambda seed: load().DecisionTreeClassifier(max_depth=5, random_state=seed)),
        ModelSpec("knn", "K-Nearest Neighbors", lambda seed: load().KNeighborsClassifier(n_neighbors=5, n_jobs=1),
                  seeded=False, note="Has no random part."),
        ModelSpec("svm", "Support Vector Machine", lambda seed: load().SVC(C=1.0, kernel="rbf"),
                  score_type=DECISION, seeded=False,
                  note="Gives a signed distance from the boundary, not a probability."),
        ModelSpec("xgboost", "XGBoost",
                  lambda seed: load().XGBClassifier(eval_metric="logloss", random_state=seed, n_jobs=1),
                  allows_missing=True),
        ModelSpec("lightgbm", "LightGBM",
                  lambda seed: load().LGBMClassifier(num_leaves=31, max_depth=7, learning_rate=0.05, colsample_bytree=0.8,
                                              random_state=seed, n_jobs=1, deterministic=True,
                                              force_col_wise=True, verbosity=-1),
                  allows_missing=True),
        ModelSpec("naive_bayes", "Naive Bayes", lambda seed: load().GaussianNB(), seeded=False,
                  note="Has no random part."),
    )
}


def capability_list() -> list[dict]:
    return [
        {"key": s.key, "name": s.name, "score_type": s.score_type, "allows_missing": s.allows_missing,
         "seeded": s.seeded, "note": s.note}
        for s in SPECS.values()
    ]
