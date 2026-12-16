"""One run = (dataset, task, feature regime, screening method, seed).

Writes, per model:
  raw/<run>/<model>_per_sample.csv   every per-sample quantity behind the tables
  raw/<run>/<model>_attributions.npz attributions (primary, repeat, perturbed)
and returns one summary row per model.
"""
from __future__ import annotations

import json
import logging
import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from . import metrics as M
from .data import prepare
from .explain import PermutationShapley, tree_shap
from .models import HYPERPARAMS, MODEL_NAMES, build, fit
from .screening import screen

log = logging.getLogger(__name__)


def perf(y, p, n_classes):
    avg = "binary" if n_classes == 2 else "macro"
    rec = recall_score(y, p, average=None, labels=np.arange(n_classes), zero_division=0)
    return {
        "acc": accuracy_score(y, p) * 100,
        "prec": precision_score(y, p, average=avg, zero_division=0) * 100,
        "rec": recall_score(y, p, average=avg, zero_division=0) * 100,
        "f1": f1_score(y, p, average=avg, zero_division=0) * 100,
        "min_class_recall": rec.min() * 100,            #
        "max_class_fnr": (1 - rec.min()) * 100,
        "per_class_recall": json.dumps([round(float(r) * 100, 4) for r in rec]),
    }


def pick_explain_set(y, n, rng):
    """Class-stratified sample of validation indices (equal share per class)."""
    classes = np.unique(y)
    per = max(1, n // len(classes))
    idx = []
    for c in classes:
        pool = np.flatnonzero(y == c)
        idx.append(rng.choice(pool, size=min(per, len(pool)), replace=False))
    idx = np.concatenate(idx)
    if len(idx) < n:  # top up from the remaining rows
        rest = np.setdiff1d(np.arange(len(y)), idx)
        idx = np.concatenate([idx, rng.choice(rest, size=min(n - len(idx), len(rest)), replace=False)])
    return np.sort(idx)


def bootstrap_ci(fn, n, rng, B=500):
    vals = []
    for _ in range(B):
        vals.append(fn(rng.integers(0, n, n)))
    vals = np.array(vals)
    return np.percentile(vals, 2.5, axis=0), np.percentile(vals, 97.5, axis=0)


def run_one(cfg: dict, task: str, seed: int, regime: str, screening: str, xcfg: dict,
            out_dir: str, df=None, models=None, regime_label: str | None = None) -> list[dict]:
    t0 = time.time()
    rng = np.random.default_rng(seed)
    P = prepare(cfg, task, seed, regime, df=df)
    keep = screen(P.X_train, P.y_train, screening, xcfg.get("cum_importance", 0.99),
                  xcfg.get("min_keep_frac", 0.8), seed)
    Xtr, Xva, Xte = P.X_train[:, keep], P.X_val[:, keep], P.X_test[:, keep]
    fnames = [P.feature_names[i] for i in keep]
    num_mask = P.numeric_mask[keep]
    C = len(P.class_names)
    rlab = regime_label or regime
    run_id = f"{cfg['name']}__{task}__{rlab}__{screening}__s{seed}"
    rdir = os.path.join(out_dir, "raw", run_id)
    os.makedirs(rdir, exist_ok=True)
    meta = dict(P.stats, regime=rlab, screening=screening, n_features_after_screening=len(keep),
                features=fnames, explainer=xcfg, hyperparameters=HYPERPARAMS)
    with open(os.path.join(rdir, "run_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1, default=str)

    bg_idx = rng.choice(len(Xtr), size=min(xcfg["background"], len(Xtr)), replace=False)
    background = Xtr[bg_idx]
    base = Xtr.mean(0).astype(np.float32)
    ex_idx = pick_explain_set(P.y_val, xcfg["n_explain"], rng)
    Xe = Xva[ex_idx]

    rows = []
    for name in models or MODEL_NAMES:
        tm = time.time()
        model = fit(build(name, seed, C, xcfg.get("allow_xgb_fallback", False)), name, Xtr, P.y_train)
        pv, pt = model.predict(Xva), model.predict(Xte)
        row = {"run": run_id, "dataset": cfg["name"], "task": task, "regime": rlab,
               "screening": screening, "seed": seed, "model": name,
               "n_explained": int(len(Xe)), "n_features": int(len(keep))}
        row.update({f"val_{k}": v for k, v in perf(P.y_val, pv, C).items()})
        row.update({f"test_{k}": v for k, v in perf(P.y_test, pt, C).items()})
        if task == "multi" or task == "binary":
            np.save(os.path.join(rdir, f"{name}_test_pred.npy"), pt)

        f = model.predict_proba
        target = model.predict(Xe)
        exp = PermutationShapley(f, background, xcfg["n_permutations"], seed=seed)
        phi = exp.explain(Xe, target)
        phi_rep = exp.explain(Xe, target, seed=seed + 10_000)        # zero-noise repeatability

        per = pd.DataFrame({"val_index": ex_idx, "y_true": P.y_val[ex_idx], "y_pred": target})
        # faithfulness
        fa = M.faithfulness(f, Xe, phi, target, np.random.default_rng(seed + 1), base,
                            n_random=xcfg.get("n_random_orders", 5))
        for k in ("auc_del", "auc_ins", "auc_del_rand", "auc_ins_rand", "span", "range", "flat", "rho_abl"):
            per[k] = fa[k]
        # robustness
        k = xcfg.get("top_k", 5)
        per["jac_rep"] = M.topk_jaccard(phi, phi_rep, k)
        per["dist_rep"] = M.l1_dist(phi, phi_rep)
        noisy = {}
        scale = noise_scale(Xtr, num_mask, xcfg.get("noise_scale", "sd"))
        for sig in xcfg["noise_levels"]:
            nrng = np.random.default_rng(seed + int(sig * 1e6))
            Xn = Xe + sig * nrng.standard_normal(Xe.shape).astype(np.float32) * scale[None, :]
            same = model.predict(Xn) == target
            phi_n = exp.explain(Xn, target)                          # common random numbers
            noisy[sig] = phi_n
            per[f"flip_{sig}"] = ~same
            per[f"jac_{sig}"] = np.where(same, M.topk_jaccard(phi, phi_n, k), np.nan)
            per[f"jac_all_{sig}"] = M.topk_jaccard(phi, phi_n, k)      # flipped rows kept
            per[f"dist_{sig}"] = np.where(same, M.l1_dist(phi, phi_n), np.nan)
            per[f"acc_noisy_{sig}"] = (model.predict(Xn) == P.y_val[ex_idx])
        # simplicity
        si = M.simplicity(phi)
        for kk, v in si.items():
            per[kk] = v
        # optional exact TreeSHAP agreement for tree models
        ts = tree_shap(model, Xe, target) if name in ("DT", "RF", "GBDT", "XGB") else None
        if ts is not None:
            per["treeshap_spearman"] = [pd.Series(a).corr(pd.Series(b), method="spearman")
                                        for a, b in zip(phi, ts)]
        per.to_csv(os.path.join(rdir, f"{name}_per_sample.csv"), index=False)
        np.savez_compressed(os.path.join(rdir, f"{name}_attributions.npz"), phi=phi, phi_rep=phi_rep,
                            **{f"phi_noise_{s}": v for s, v in noisy.items()}, features=np.array(fnames))

        comp = summarise(per, xcfg)
        row.update(comp)
        # bootstrap CI over explained samples for the composite
        lo, hi = bootstrap_ci(lambda ii: summarise(per.iloc[ii], xcfg)["qxai"], len(per),
                              np.random.default_rng(seed + 7), B=xcfg.get("bootstrap", 300))
        row["qxai_ci_lo"], row["qxai_ci_hi"] = float(lo), float(hi)
        row["seconds"] = round(time.time() - tm, 1)
        rows.append(row)
        log.info("%s %s val_f1=%.3f qxai=%.3f (%.0fs)", run_id, name, row["val_f1"], row["qxai"], row["seconds"])
    log.info("run %s done in %.0fs", run_id, time.time() - t0)
    return rows


def noise_scale(Xtr: np.ndarray, num_mask: np.ndarray, how: str = "sd") -> np.ndarray:
    """Per-feature perturbation scale in the standardised space.

    'sd'  : one standard deviation (=1 after standardisation).
    'iqr' : the robust spread IQR/1.349 of the training data; it equals the SD for
            Gaussian features but is much smaller for heavy-tailed traffic features,
            whose SD is inflated by a few extreme flows. Features without spread in
            their central half (IQR = 0) are not perturbed.
    """
    if how == "sd":
        return num_mask.astype(np.float32)
    if how == "iqr":
        q75, q25 = np.percentile(Xtr, [75, 25], axis=0)
        return ((q75 - q25) / 1.349 * num_mask).astype(np.float32)
    raise ValueError(how)


def summarise(per: pd.DataFrame, xcfg: dict) -> dict:
    fa = M.faith_scores({k: per[k].to_numpy() for k in
                         ("auc_del", "auc_ins", "auc_del_rand", "auc_ins_rand", "span", "range", "flat", "rho_abl")})
    sig = xcfg["noise_levels"]
    jac = float(np.nanmean([np.nanmean(per[f"jac_{s}"]) for s in sig]))
    dist = float(np.nanmean([np.nanmean(per[f"dist_{s}"]) for s in sig]))
    comp = dict(fa)
    comp.update({
        "s_jac": jac, "s_dist": 1 - dist,
        "jac_rep": float(per["jac_rep"].mean()), "s_dist_rep": float(1 - per["dist_rep"].mean()),
        "s_sparse": float(per["s_sparse"].mean()), "s_gini": float(per["s_gini"].mean()),
        "k80": float(per["k80"].mean()),
    })
    for s in sig:
        comp[f"jac_{s}"] = float(np.nanmean(per[f"jac_{s}"]))
        if f"jac_all_{s}" in per:
            comp[f"jac_all_{s}"] = float(per[f"jac_all_{s}"].mean())
        comp[f"flip_{s}"] = float(per[f"flip_{s}"].mean())
        comp[f"acc_noisy_{s}"] = float(per[f"acc_noisy_{s}"].mean() * 100)
    if "treeshap_spearman" in per:
        comp["treeshap_spearman"] = float(per["treeshap_spearman"].mean())
    d = M.dims(comp)
    comp.update({"S_f": d["faith"], "S_r": d["robust"], "S_c": d["simple"]})
    comp["qxai"] = M.qxai(d)
    return comp
