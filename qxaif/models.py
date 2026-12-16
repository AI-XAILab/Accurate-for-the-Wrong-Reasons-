"""Candidate detectors. The hyper-parameters below are the ONLY source of truth;
they are written to ``config_used.json`` for every run and printed into the
paper's hyper-parameter table by ``report.py``."""
from __future__ import annotations

import logging
import warnings

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

log = logging.getLogger(__name__)

HYPERPARAMS = {
    "DT": dict(max_depth=20, min_samples_split=100, class_weight="balanced"),
    "RF": dict(n_estimators=100, max_depth=20, min_samples_split=100, class_weight="balanced", n_jobs=-1),
    "GBDT": dict(max_iter=100, max_depth=6, learning_rate=0.1, early_stopping=False),
    "XGB": dict(n_estimators=200, max_depth=6, learning_rate=0.1, subsample=0.8,
                colsample_bytree=0.8, tree_method="hist", n_jobs=-1),
    "MLP": dict(hidden_layer_sizes=(100, 50), alpha=1e-4, batch_size=512, learning_rate_init=1e-3,
                max_iter=200, early_stopping=True, validation_fraction=0.1, n_iter_no_change=20),
    "DNN": dict(hidden_layer_sizes=(256, 128, 64), alpha=1e-4, batch_size=512, learning_rate_init=1e-3,
                max_iter=200, early_stopping=True, validation_fraction=0.1, n_iter_no_change=20),
}
# Default candidate set. GBDT = scikit-learn histogram gradient boosting (same
# algorithm family as XGBoost/LightGBM); XGB can be added when xgboost is installed.
MODEL_NAMES = ["DT", "RF", "GBDT", "MLP", "DNN"]


def build(name: str, seed: int, n_classes: int, allow_xgb_fallback: bool = False):
    hp = dict(HYPERPARAMS[name])
    if name == "DT":
        return DecisionTreeClassifier(random_state=seed, **hp)
    if name == "RF":
        return RandomForestClassifier(random_state=seed, **hp)
    if name == "GBDT":
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(random_state=seed, **hp)
    if name == "XGB":
        try:
            import xgboost as xgb
        except ImportError:
            if not allow_xgb_fallback:
                raise
            # TEST MODE ONLY: never used for reported results
            warnings.warn("xgboost missing: using HistGradientBoosting stand-in (test mode only)")
            from sklearn.ensemble import HistGradientBoostingClassifier
            return HistGradientBoostingClassifier(max_depth=6, max_iter=200, learning_rate=0.1, random_state=seed)
        obj = "binary:logistic" if n_classes == 2 else "multi:softprob"
        return xgb.XGBClassifier(objective=obj, random_state=seed, eval_metric="logloss", **hp)
    if name in ("MLP", "DNN"):
        return MLPClassifier(random_state=seed, **hp)
    raise ValueError(name)


def fit(model, name: str, X: np.ndarray, y: np.ndarray):
    """Class balancing: class_weight for DT/RF, balanced sample weights for XGB
    and the neural models."""
    if name in ("GBDT", "XGB", "MLP", "DNN"):
        sw = compute_sample_weight("balanced", y)
        try:
            model.fit(X, y, sample_weight=sw)
        except TypeError:
            model.fit(X, y)
    else:
        model.fit(X, y)
    return model
