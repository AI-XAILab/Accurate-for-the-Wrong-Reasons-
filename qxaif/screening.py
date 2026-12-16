"""Feature screening.

Methods
* ``none``  : no screening (ablation).
* ``mi``    : model-agnostic mutual information (default; avoids favouring trees).
* ``lgbm``  : LightGBM + TreeSHAP (for comparison).

Rule (unchanged from the paper): keep the smallest prefix of features, ranked by
importance, that reaches ``cum_importance`` of the total importance, but never
fewer than ``min_keep_frac`` of all features. Fitted on a training subsample only.
"""
from __future__ import annotations

import numpy as np
from sklearn.feature_selection import mutual_info_classif


def screen(X: np.ndarray, y: np.ndarray, method: str = "mi", cum_importance: float = 0.99,
           min_keep_frac: float = 0.8, seed: int = 0, max_rows: int = 50_000) -> np.ndarray:
    d = X.shape[1]
    if method == "none":
        return np.arange(d)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=min(len(X), max_rows), replace=False)
    Xs, ys = X[idx], y[idx]
    if method == "mi":
        imp = mutual_info_classif(Xs, ys, random_state=seed)
    elif method == "lgbm":
        import lightgbm as lgb
        import shap
        m = lgb.LGBMClassifier(num_leaves=30, learning_rate=0.05, feature_fraction=0.9,
                               bagging_fraction=0.8, bagging_freq=1, random_state=seed, verbose=-1)
        m.fit(Xs, ys)
        sv = shap.TreeExplainer(m).shap_values(Xs[:5000])
        sv = np.stack(sv, -1) if isinstance(sv, list) else sv
        imp = np.abs(sv).mean(axis=tuple(i for i in range(sv.ndim) if i != 1))
    else:
        raise ValueError(method)
    imp = np.maximum(imp, 0)
    order = np.argsort(-imp, kind="stable")
    if imp.sum() == 0:
        return np.sort(order)
    cum = np.cumsum(imp[order]) / imp.sum()
    k = max(int(np.searchsorted(cum, cum_importance) + 1), int(np.ceil(min_keep_frac * d)))
    return np.sort(order[:min(k, d)])
