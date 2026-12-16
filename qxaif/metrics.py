"""Explanation-quality metrics (revised).

Faithfulness
  * deletion / insertion curves of the predicted-class probability p_k minus the
    probability at the all-baseline input (excess areas), replacing
    features by the training mean (0 for numeric features in the standardised
    space, level frequency for one-hot features);
  * UNNORMALISED AUCs are stored per sample;
  * every explanation is compared with RANDOM feature orderings of the same sample;
  * the normalised score is computed at DATASET level:
    s = 0.5 + 0.5 * sum_i g_i / sum_i range_i, with g_i the per-sample AUC gain
    of the explanation ordering over random orderings and range_i the span of
    probabilities visited by the curves (both in probability units). There is no
    per-sample min-max scaling, so a 0.999->0.998 drop contributes a gain of order
    0.001, not a full-range curve. 0.5 = random-ordering level;
  * samples whose curves are flat (|p(x) - p(baseline)| < flat_eps) are counted
    and reported (they carry no faithfulness information);
  * s_abl is a SPEARMAN rank correlation between signed attributions and signed
    single-feature ablation effects.

Robustness
  * per-feature Gaussian noise sigma * std_j (std_j = 1 in the standardised space)
    applied to numeric features only, identical for every model family;
  * common random numbers: the same permutations/background are used for x and
    x~, so a deterministic model with an unchanged input gets J=1;
  * samples whose predicted class flips are excluded (and counted);
  * zero-noise repeatability baseline: same x, different explainer seed;
  * top-k Jaccard (k stated) and normalised L1 attribution distance.

Simplicity (no threshold, no sigmoid constants)
  * k80 = number of features holding 80 % of the absolute attribution mass,
    s_sparse = 1 - k80/d;
  * Gini coefficient of the absolute attribution distribution.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

SUB_WEIGHTS = {  # equal sub-weights; varied in the Dirichlet sensitivity analysis
    "faith": {"s_del": 1 / 3, "s_ins": 1 / 3, "s_abl": 1 / 3},
    "robust": {"s_jac": 0.5, "s_dist": 0.5},
    "simple": {"s_sparse": 0.5, "s_gini": 0.5},
}


def _proba_target(predict_proba, Z, t):
    return predict_proba(Z)[np.arange(len(Z)), t]


# --------------------------------------------------------------------------
# Faithfulness
# --------------------------------------------------------------------------
def curves(predict_proba, X, phi, target, order=None, baseline=None):
    """Deletion and insertion probability curves (n, d+1) for the given orders."""
    n, d = X.shape
    base = np.zeros(d, np.float32) if baseline is None else baseline
    if order is None:
        order = np.argsort(-phi, axis=1, kind="stable")      # most supportive first
    ranks = np.argsort(order, axis=1)
    steps = np.arange(d + 1)
    m = (ranks[:, None, :] < steps[None, :, None])             # (n, d+1, d) feature already moved
    Xd = np.where(m, base[None, None, :], X[:, None, :])        # deletion: moved -> baseline
    Xi = np.where(m, X[:, None, :], base[None, None, :])        # insertion: moved -> x
    t = np.repeat(target, d + 1)
    pd_ = _proba_target(predict_proba, Xd.reshape(-1, d), t).reshape(n, d + 1)
    pi_ = _proba_target(predict_proba, Xi.reshape(-1, d), t).reshape(n, d + 1)
    return pd_, pi_


def auc(c):
    return np.trapezoid(c, dx=1.0 / (c.shape[1] - 1), axis=1)


def faithfulness(predict_proba, X, phi, target, rng, baseline, n_random=5, flat_eps=0.05):
    n, d = X.shape
    cd, ci = curves(predict_proba, X, phi, target, baseline=baseline)
    pb = cd[:, -1:]
    a_del, a_ins = auc(cd - pb), auc(ci - pb)
    r_del, r_ins = np.zeros(n), np.zeros(n)
    hi = np.maximum(cd.max(1), ci.max(1))
    lo = np.minimum(cd.min(1), ci.min(1))
    for _ in range(n_random):
        order = np.argsort(rng.random((n, d)), axis=1)
        rd, ri = curves(predict_proba, X, phi, target, order=order, baseline=baseline)
        r_del += auc(rd - pb) / n_random
        r_ins += auc(ri - pb) / n_random
        hi = np.maximum(hi, np.maximum(rd.max(1), ri.max(1)))
        lo = np.minimum(lo, np.minimum(rd.min(1), ri.min(1)))
    span = np.abs(cd[:, 0] - cd[:, -1])                       # |p(x) - p(baseline)|
    # single-feature ablation effects
    Z = np.repeat(X[:, None, :], d, axis=1)
    Z[:, np.arange(d), np.arange(d)] = baseline[None, :]
    p0 = cd[:, 0]
    eff = p0[:, None] - _proba_target(predict_proba, Z.reshape(-1, d), np.repeat(target, d)).reshape(n, d)
    rho = np.full(n, np.nan)
    for i in range(n):
        if np.ptp(eff[i]) > 1e-9 and np.ptp(phi[i]) > 1e-12:
            rho[i] = spearmanr(phi[i], eff[i]).statistic
    return {
        "auc_del": a_del, "auc_ins": a_ins, "auc_del_rand": r_del, "auc_ins_rand": r_ins,
        "span": span, "range": hi - lo, "flat": span < flat_eps, "rho_abl": rho,
    }


def faith_scores(per):
    """Dataset-level normalised faithfulness from per-sample arrays."""
    gd = per["auc_del_rand"] - per["auc_del"]          # >0: explanation removes evidence faster
    gi = per["auc_ins"] - per["auc_ins_rand"]          # >0: explanation restores evidence faster
    rho = np.nanmean(per["rho_abl"]) if np.isfinite(per["rho_abl"]).any() else 0.0

    R = per["range"].sum() + 1e-12                      # total available probability range

    s = {
        # dataset-level normalised gain over random orderings, mapped to [0, 1]:
        # s = 0.5 + 0.5 * sum(g_i) / sum(range_i). 0.5 = random-ordering level.
        # No per-sample min-max scaling: samples whose probability hardly moves
        # contribute (almost) nothing to numerator and denominator.
        "s_del": float(np.clip(0.5 + 0.5 * gd.sum() / R, 0, 1)),
        "s_ins": float(np.clip(0.5 + 0.5 * gi.sum() / R, 0, 1)),
        "gain_del": float(gd.mean()), "gain_ins": float(gi.mean()),
        "s_abl": float((rho + 1) / 2),
        "auc_del": float(per["auc_del"].mean()), "auc_del_rand": float(per["auc_del_rand"].mean()),
        "auc_ins": float(per["auc_ins"].mean()), "auc_ins_rand": float(per["auc_ins_rand"].mean()),
        "flat_frac": float(per["flat"].mean()),
    }
    return s


# --------------------------------------------------------------------------
# Robustness
# --------------------------------------------------------------------------
def topk_jaccard(a, b, k):
    ia = np.argsort(-np.abs(a), axis=1)[:, :k]
    ib = np.argsort(-np.abs(b), axis=1)[:, :k]
    inter = np.array([len(set(x) & set(y)) for x, y in zip(ia, ib)])
    return inter / (2 * k - inter)


def l1_dist(a, b):
    return np.abs(a - b).sum(1) / (np.abs(a).sum(1) + np.abs(b).sum(1) + 1e-12)


# --------------------------------------------------------------------------
# Simplicity
# --------------------------------------------------------------------------
def simplicity(phi, mass=0.8):
    a = np.abs(phi)
    tot = a.sum(1, keepdims=True) + 1e-12
    p = np.sort(a / tot, axis=1)[:, ::-1]
    d = phi.shape[1]
    k80 = (np.cumsum(p, 1) < mass - 1e-9).sum(1) + 1
    ps = np.sort(a / tot, axis=1)                                # ascending for Gini
    idx = np.arange(1, d + 1)
    gini = ((2 * idx - d - 1) * ps).sum(1) / (d - 1 + 1e-12)     # 0 uniform .. 1 concentrated
    return {"k80": k80, "s_sparse": 1 - k80 / d, "s_gini": np.clip(gini, 0, 1)}


# --------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------
def dims(comp: dict, sub=None):
    sub = sub or SUB_WEIGHTS
    out = {}
    for dim, ws in sub.items():
        out[dim] = sum(w * comp[k] for k, w in ws.items()) / sum(ws.values())
    return out


def ahp_weights(A):
    A = np.asarray(A, float)
    vals, vecs = np.linalg.eig(A)
    i = np.argmax(vals.real)
    w = np.abs(vecs[:, i].real)
    w /= w.sum()
    n = len(A)
    ci = (vals[i].real - n) / (n - 1)
    ri = {3: 0.58, 4: 0.90, 5: 1.12}[n]
    return w, float(vals[i].real), float(ci / ri)


AHP_MATRIX = [[1, 2, 4], [1 / 2, 1, 3], [1 / 4, 1 / 3, 1]]


def qxai(dimscores: dict, w=None):
    if w is None:
        w, _, _ = ahp_weights(AHP_MATRIX)
    return float(w[0] * dimscores["faith"] + w[1] * dimscores["robust"] + w[2] * dimscores["simple"])
