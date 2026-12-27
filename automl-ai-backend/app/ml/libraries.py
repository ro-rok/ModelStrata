"""
The heavy libraries, imported when they are first needed instead of at startup, so a process that only serves
AniExplorer never loads them. Every import goes through `load()`: two threads importing these packages at once
can see one of them half loaded.
"""
# ruff: noqa: F401 - every import below is handed out through locals()
import threading
from types import SimpleNamespace

_lock = threading.Lock()
_loaded: SimpleNamespace | None = None


def _import() -> SimpleNamespace:
    from imblearn.over_sampling import SMOTE, RandomOverSampler
    from imblearn.under_sampling import RandomUnderSampler
    from lightgbm import LGBMClassifier
    from scipy import special, stats
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                                 precision_score, recall_score, roc_auc_score)
    from sklearn.model_selection import train_test_split
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import MaxAbsScaler, MinMaxScaler, RobustScaler, StandardScaler
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier
    from xgboost import XGBClassifier

    return SimpleNamespace(**locals())


def load() -> SimpleNamespace:
    global _loaded
    if _loaded is None:
        with _lock:
            if _loaded is None:
                _loaded = _import()
    return _loaded


def load_in_background() -> None:
    """Called when a table is uploaded, so the first preview or training run does not wait for the imports."""
    if _loaded is None:
        threading.Thread(target=load, name="load-ml-libraries", daemon=True).start()
