"""Sanity tests:  python -m pytest -q tests   (or  python tests/test_core.py)"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qxaif import metrics as M  # noqa: E402
from qxaif.explain import PermutationShapley  # noqa: E402


def _additive(w):
    return lambda Z: np.stack([0.5 - Z @ w, 0.5 + Z @ w], 1)


def test_shapley_exact_on_additive_model():
    rng = np.random.default_rng(0)
    w = rng.normal(size=6) * 0.05
    bg, X = rng.normal(size=(8, 6)), rng.normal(size=(5, 6))
    phi = PermutationShapley(_additive(w), bg, 4).explain(X, np.ones(5, int))
    assert np.allclose(phi, (X - bg.mean(0)) * w, atol=1e-6)


def test_shapley_efficiency():
    rng = np.random.default_rng(1)
    f = lambda Z: np.stack([1 - 1 / (1 + np.exp(-Z[:, 0] * Z[:, 1])), 1 / (1 + np.exp(-Z[:, 0] * Z[:, 1]))], 1)  # noqa
    bg, X = rng.normal(size=(6, 4)), rng.normal(size=(4, 4))
    phi = PermutationShapley(f, bg, 6).explain(X, np.ones(4, int))
    assert np.allclose(phi.sum(1), f(X)[:, 1] - f(bg)[:, 1].mean(), atol=1e-6)


def test_faithfulness_true_vs_random_attribution():
    rng = np.random.default_rng(2)
    w = np.array([0.2, 0.1, 0.05, 0, 0, 0]) / 3
    f = _additive(w)
    X = rng.normal(size=(200, 6)).astype(np.float32)
    t = f(X).argmax(1)
    base = np.zeros(6, np.float32)
    good = X * w * np.where(t == 1, 1, -1)[:, None]
    bad = rng.normal(size=good.shape)
    sg = M.faith_scores(M.faithfulness(f, X, good, t, np.random.default_rng(0), base))
    sb = M.faith_scores(M.faithfulness(f, X, bad, t, np.random.default_rng(0), base))
    assert sg["s_del"] > 0.65 and sg["s_ins"] > 0.65 and sg["s_abl"] > 0.9
    assert abs(sb["s_del"] - 0.5) < 0.1 and abs(sb["s_ins"] - 0.5) < 0.1


def test_no_effect_size_inflation():
    """Near-flat samples must not dominate the score. Half the samples
    come from a model whose probability barely moves (perfectly explained), half
    from an informative model explained with RANDOM attributions. Per-sample
    min-max scaling would give ~0.75; the dataset-level score stays ~0.5."""
    rng = np.random.default_rng(3)
    w_flat, w_inf = np.full(6, 1e-6), np.array([0.2, 0.1, 0.05, 0.02, 0, 0]) / 3
    X = rng.normal(size=(400, 6)).astype(np.float32)
    flat = np.arange(400) < 200
    def f(Z):
        # rows are evaluated in blocks of the same sample; use a feature flag in the last column
        p = 0.5 + np.where(Z[:, -1:] > 100, Z[:, :-1] @ w_flat[:-1][:, None] * 0 + (Z[:, :-1] @ w_flat[:-1])[:, None], (Z[:, :-1] @ w_inf[:-1])[:, None])
        return np.hstack([1 - p, p])
    X[:, -1] = np.where(flat, 1000.0, -1000.0)            # flag that baseline replacement cannot hit
    base = np.zeros(6, np.float32); base[-1] = 0
    phi = np.where(flat[:, None], X * w_flat, rng.normal(size=X.shape)); phi[:, -1] = -1e9  # flag feature last
    t = np.ones(400, int)
    s = M.faith_scores(M.faithfulness(f, X, phi, t, np.random.default_rng(0), base))
    assert abs(s["s_del"] - 0.5) < 0.15, s


def test_simplicity_extremes():
    conc = np.zeros((1, 10)); conc[0, 0] = 1
    unif = np.ones((1, 10))
    assert M.simplicity(conc)["s_gini"][0] > 0.99 and M.simplicity(unif)["s_gini"][0] < 1e-9
    assert M.simplicity(conc)["k80"][0] == 1 and M.simplicity(unif)["k80"][0] == 8


def test_ahp():
    w, lam, cr = M.ahp_weights(M.AHP_MATRIX)
    assert abs(w.sum() - 1) < 1e-9 and cr < 0.1


if __name__ == "__main__":
    for n, fn in list(globals().items()):
        if n.startswith("test_"):
            fn()
            print("ok", n)


def test_robust_noise_scale():
    """IQR-based scale equals the SD for Gaussian features and is smaller for heavy tails."""
    from qxaif.evaluate import noise_scale
    rng = np.random.default_rng(5)
    g = rng.normal(size=20000)
    heavy = rng.standard_t(1.5, size=20000)
    X = np.stack([g / g.std(), heavy / heavy.std(), np.zeros(20000)], 1).astype(np.float32)
    s = noise_scale(X, np.array([True, True, False]), "iqr")
    assert abs(s[0] - 1) < 0.05 and s[1] < 0.5 and s[2] == 0
    assert np.all(noise_scale(X, np.array([True, True, False]), "sd") == [1, 1, 0])


def test_dedup_removes_repeats_before_split():
    import pandas as pd
    from qxaif.data import prepare
    rng = np.random.default_rng(6)
    base = pd.DataFrame({"a": rng.integers(0, 3, 600), "b": rng.integers(0, 3, 600)})
    base["label"] = np.where(base.a + base.b > 2, "attack", "benign")
    cfg = {"name": "toy", "binary_label": "label", "benign_values": ["benign"], "dedup": True}
    P = prepare(cfg, "binary", 0, df=base)
    assert P.stats["rows_after_dedup"] <= 9 * 2 and P.stats["test_rows_duplicated_in_train"] == 0.0
