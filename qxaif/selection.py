"""Model-selection policies and their analysis.

All selection quantities come from the VALIDATION partition.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

from . import metrics as M

COMPONENTS = ["s_del", "s_ins", "s_abl", "s_jac", "s_dist", "s_sparse", "s_gini"]


def admissible(g: pd.DataFrame, delta: float, min_recall: float | None = None):
    best = g["val_f1"].max()
    ok = g["val_f1"] >= best - delta - 1e-9
    if min_recall is not None:
        ok &= g["val_min_class_recall"] >= min_recall
        if not ok.any():                      # fall back to the F1 constraint alone
            ok = g["val_f1"] >= best - delta - 1e-9
    return ok


def choose(g: pd.DataFrame, policy: str, delta=0.5, min_recall=None, score="qxai"):
    """g = rows of one run (one per model). Returns the selected model name."""
    if policy == "predictive":
        return g.loc[g["val_f1"].idxmax(), "model"]
    if policy == "qxai":
        return g.loc[g[score].idxmax(), "model"]
    if policy == "constrained":
        a = g[admissible(g, delta, min_recall)]
        return a.loc[a[score].idxmax(), "model"]
    raise ValueError(policy)


def pareto_set(g: pd.DataFrame, cols=("val_f1", "S_f", "S_r", "S_c")):
    X = g[list(cols)].to_numpy()
    keep = []
    for i in range(len(X)):
        dominated = any((X[j] >= X[i]).all() and (X[j] > X[i]).any() for j in range(len(X)) if j != i)
        if not dominated:
            keep.append(g.iloc[i]["model"])
    return sorted(keep)


def selection_table(res: pd.DataFrame, delta=0.5, min_recall=None) -> pd.DataFrame:
    out = []
    for (ds, task), G in res.groupby(["dataset", "task"]):
        sel = {"predictive": [], "qxai": [], "constrained": [], "constrained_recall": [], "pareto": []}
        differs = 0
        for _, g in G.groupby("seed"):
            g = g.reset_index(drop=True)
            p, q = choose(g, "predictive"), choose(g, "qxai")
            c = choose(g, "constrained", delta)
            sel["predictive"].append(p)
            sel["qxai"].append(q)
            sel["constrained"].append(c)
            sel["constrained_recall"].append(choose(g, "constrained", delta, min_recall) if min_recall else c)
            sel["pareto"].append("/".join(pareto_set(g)))
            differs += int(c != p and c != q)
        n = G["seed"].nunique()
        row = {"dataset": ds, "task": task, "n_seeds": n}
        for k, v in sel.items():
            row[k] = _freq(v)
        row["constrained_differs_from_both"] = f"{differs}/{n}"
        out.append(row)
    return pd.DataFrame(out)


def _freq(v):
    s = pd.Series(v).value_counts()
    return ", ".join(f"{m} ({c}/{len(v)})" for m, c in s.items())


def delta_sweep(res: pd.DataFrame, deltas=(0, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20)) -> pd.DataFrame:
    out = []
    for (ds, task), G in res.groupby(["dataset", "task"]):
        row = {"dataset": ds, "task": task}
        for d in deltas:
            picks = [choose(g.reset_index(drop=True), "constrained", d) for _, g in G.groupby("seed")]
            s = pd.Series(picks).value_counts()
            row[f"d={d}"] = f"{s.index[0]} ({s.iloc[0]}/{len(picks)})"
        out.append(row)
    return pd.DataFrame(out)


def weight_sensitivity(res: pd.DataFrame, n_draws=2000, delta=0.5, seed=0) -> pd.DataFrame:
    """Dirichlet sampling of BOTH top-level and internal sub-weights; reports how
    often each model is selected, unconstrained and constrained."""
    rng = np.random.default_rng(seed)
    out = []
    for (ds, task), G in res.groupby(["dataset", "task"]):
        cnt_u, cnt_c, tot = {}, {}, 0
        for _, g in G.groupby("seed"):
            g = g.reset_index(drop=True)
            for _ in range(n_draws // max(1, G["seed"].nunique())):
                w = rng.dirichlet([1, 1, 1])
                sub = {"faith": dict(zip(["s_del", "s_ins", "s_abl"], rng.dirichlet([1, 1, 1]))),
                       "robust": dict(zip(["s_jac", "s_dist"], rng.dirichlet([1, 1]))),
                       "simple": dict(zip(["s_sparse", "s_gini"], rng.dirichlet([1, 1])))}
                sc = g.apply(lambda r: M.qxai(M.dims(r[COMPONENTS].to_dict(), sub), w), axis=1)
                gg = g.assign(_q=sc)
                u = choose(gg, "qxai", score="_q")
                c = choose(gg, "constrained", delta, score="_q")
                cnt_u[u] = cnt_u.get(u, 0) + 1
                cnt_c[c] = cnt_c.get(c, 0) + 1
                tot += 1
        fmt = lambda d: ", ".join(f"{k} {100 * v / tot:.0f}%" for k, v in sorted(d.items(), key=lambda kv: -kv[1]))  # noqa: E731
        out.append({"dataset": ds, "task": task, "unconstrained": fmt(cnt_u), "constrained": fmt(cnt_c)})
    return pd.DataFrame(out)


def rank_agreement(res: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (ds, task), G in res.groupby(["dataset", "task"]):
        rs, ts = [], []
        for _, g in G.groupby("seed"):
            rs.append(spearmanr(g["val_f1"], g["qxai"]).statistic)
            ts.append(kendalltau(g["val_f1"], g["qxai"]).statistic)
        out.append({"dataset": ds, "task": task,
                    "spearman_mean": np.nanmean(rs), "spearman_sd": np.nanstd(rs),
                    "kendall_mean": np.nanmean(ts), "kendall_sd": np.nanstd(ts)})
    return pd.DataFrame(out)


def ranking_stability(res: pd.DataFrame) -> pd.DataFrame:
    """How often each model has the highest QXAI across seeds, and whether the
    QXAI difference between the top two models exceeds the seed-to-seed SD."""
    out = []
    for (ds, task), G in res.groupby(["dataset", "task"]):
        agg = G.groupby("model")["qxai"].agg(["mean", "std"]).sort_values("mean", ascending=False)
        top = [g.loc[g["qxai"].idxmax(), "model"] for _, g in G.groupby("seed")]
        gap = agg["mean"].iloc[0] - agg["mean"].iloc[1]
        out.append({"dataset": ds, "task": task, "top_model": agg.index[0],
                    "top_freq": f"{top.count(agg.index[0])}/{len(top)}",
                    "gap_to_second": gap, "pooled_sd": float(np.sqrt((agg['std'].iloc[:2] ** 2).mean())),
                    "separated": bool(gap > 2 * np.sqrt((agg['std'].iloc[:2] ** 2).mean()))})
    return pd.DataFrame(out)
