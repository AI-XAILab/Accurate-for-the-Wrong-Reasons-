"""Attribution methods.

PRIMARY (used for QXAI): one model-agnostic, interventional Shapley estimator –
antithetic permutation sampling against a fixed background set – applied
IDENTICALLY to every model family in the same standardised feature space.
This removes the explainer confound criticised in (TreeExplainer vs
Gradient/DeepExplainer). Its sampling noise is measured explicitly by the
zero-noise repeatability baseline.

SECONDARY (optional, if ``shap`` is installed): model-specific TreeSHAP for the
tree models, used only to check that the primary estimator agrees with exact
TreeSHAP (rank agreement reported in the appendix table).
"""
from __future__ import annotations

import numpy as np


class PermutationShapley:
    def __init__(self, predict_proba, background: np.ndarray, n_permutations: int = 8,
                 seed: int = 0, max_rows_per_call: int = 250_000):
        if n_permutations % 2:
            n_permutations += 1  # antithetic pairs
        self.f = predict_proba
        self.bg = np.asarray(background, np.float32)
        self.M = n_permutations
        self.seed = seed
        self.max_rows = max_rows_per_call

    def _perms(self, d, seed):
        rng = np.random.default_rng(seed)
        half = [rng.permutation(d) for _ in range(self.M // 2)]
        return np.array(half + [p[::-1] for p in half])

    def explain(self, X: np.ndarray, target: np.ndarray, seed: int | None = None) -> np.ndarray:
        """Return attributions (n, d) for the probability of class ``target[i]``."""
        X = np.asarray(X, np.float32)
        n, d = X.shape
        B = len(self.bg)
        perms = self._perms(d, self.seed if seed is None else seed)          # (M, d)
        # step masks: masks[m, k, j] = 1 if feature j is among first k of perm m
        ranks = np.argsort(perms, axis=1)                                     # position of j in perm m
        masks = (ranks[:, None, :] < np.arange(d + 1)[None, :, None]).astype(np.float32)  # (M, d+1, d)
        rows_per_sample = self.M * B * (d + 1)
        chunk = max(1, self.max_rows // rows_per_sample)
        out = np.zeros((n, d), np.float64)
        for s in range(0, n, chunk):
            xs = X[s:s + chunk]                                               # (c, d)
            c = len(xs)
            diff = xs[:, None, :] - self.bg[None, :, :]                       # (c, B, d)
            Z = self.bg[None, None, :, None, :] + masks[None, :, None, :, :] * diff[:, None, :, None, :]
            P = self.f(Z.reshape(-1, d))                                      # (c*M*B*(d+1), C)
            P = P.reshape(c, self.M, B, d + 1, -1)
            t = target[s:s + chunk]
            v = np.take_along_axis(P, t[:, None, None, None, None], axis=4)[..., 0]
            inc = np.diff(v, axis=3)                                          # (c, M, B, d) by step
            # step k adds feature perms[m, k]
            phi = np.zeros((c, self.M, B, d))
            np.put_along_axis(phi, np.broadcast_to(perms[None, :, None, :], phi.shape), inc, axis=3)
            out[s:s + chunk] = phi.mean(axis=(1, 2))
        return out


def tree_shap(model, X: np.ndarray, target: np.ndarray):
    """Exact path-dependent TreeSHAP for the predicted class (optional check)."""
    try:
        import shap
    except ImportError:
        return None
    try:
        sv = shap.TreeExplainer(model).shap_values(X, check_additivity=False)
    except Exception:  # unsupported model type
        return None
    sv = np.asarray(sv)
    if isinstance(sv, list) or sv.ndim == 3:
        sv = np.stack(sv, -1) if isinstance(sv, list) else sv
        if sv.shape[0] != len(X):        # (C, n, d) layout
            sv = np.moveaxis(sv, 0, -1)
        return sv[np.arange(len(X)), :, target]
    # binary models return margin for class 1 only
    return np.where(target[:, None] == 1, sv, -sv)
