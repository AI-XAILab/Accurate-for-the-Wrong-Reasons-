#!/usr/bin/env python3
"""Is the instability of tree-model attributions an artefact of the Shapley estimator?

For every setting and split, the script re-creates the main run exactly (same data
split, screening, background rows, explained rows and fitted models) and compares
the attribution robustness obtained with

  est_P8_B8    the estimator of the main study (8 antithetic permutations, 8 background rows)
  est_P64_B8   eight times more permutations, same background
  est_P32_B32  four times more permutations and a four times larger background
  exact_B8     exact interventional TreeSHAP with the background of the main study (trees only)
  exact_B32    exact interventional TreeSHAP with the larger background (trees only)

For each configuration it reports the top-5 Jaccard overlap between the attributions
of an input and of the same input under 1% Gaussian noise (rows whose prediction
flips are excluded, as in the main study), the zero-noise repeatability, and, for
trees, the top-5 agreement with exact TreeSHAP on the same background.

    python experiments/estimator_check.py --config configs/paper.json --seeds 0 1 --out results/estimator_check.csv
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qxaif import metrics as M  # noqa: E402
from qxaif.data import load_frame, prepare  # noqa: E402
from qxaif.evaluate import pick_explain_set  # noqa: E402
from qxaif.explain import PermutationShapley  # noqa: E402
from qxaif.models import MODEL_NAMES, build, fit  # noqa: E402
from qxaif.screening import screen  # noqa: E402

TREES = ("DT", "RF", "GBDT")


def exact_treeshap(model, name, background, X, target):
    """Exact interventional TreeSHAP of the predicted-class probability."""
    import shap
    out = "probability" if name == "GBDT" else "raw"
    ex = shap.TreeExplainer(model, data=background, feature_perturbation="interventional", model_output=out)
    sv = np.asarray(ex.shap_values(X, check_additivity=False))
    if sv.ndim == 2:                         # binary GBDT: probability of class 1 only
        return np.where(target[:, None] == 1, sv, -sv)
    if sv.shape[0] != len(X):
        sv = np.moveaxis(sv, 0, -1)
    return sv[np.arange(len(X)), :, target]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paper.json")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--n-rows", type=int, default=100)
    ap.add_argument("--sigma", type=float, default=0.01)
    ap.add_argument("--out", default="results/estimator_check.csv")
    ap.add_argument("--datasets", nargs="*")
    a = ap.parse_args()
    C = json.load(open(a.config))
    xc = C["explainer"]
    rows = []
    for cfg in C["datasets"]:
        if a.datasets and cfg["name"] not in a.datasets:
            continue
        df = load_frame(cfg, seed=0)
        for task in C["tasks"]:
            for seed in a.seeds:
                t0 = time.time()
                rng = np.random.default_rng(seed)
                P = prepare(cfg, task, seed, C.get("main_regime", "clean"), df=df)
                keep = screen(P.X_train, P.y_train, C.get("main_screening", "mi"), xc.get("cum_importance", 0.99),
                              xc.get("min_keep_frac", 0.8), seed)
                Xtr, Xva = P.X_train[:, keep], P.X_val[:, keep]
                num = P.numeric_mask[keep]
                bg8 = Xtr[rng.choice(len(Xtr), size=min(xc["background"], len(Xtr)), replace=False)]
                ex_idx = pick_explain_set(P.y_val, xc["n_explain"], rng)       # identical to the main run
                sub = np.random.default_rng(seed + 99).choice(len(ex_idx), size=min(a.n_rows, len(ex_idx)), replace=False)
                Xe = Xva[ex_idx][np.sort(sub)]
                bg32 = Xtr[np.random.default_rng(seed + 123).choice(len(Xtr), size=32, replace=False)]
                nz = np.random.default_rng(seed + 555).standard_normal(Xe.shape).astype(np.float32)
                Xn = Xe + a.sigma * nz * num[None, :]
                C_ = len(P.class_names)
                for name in MODEL_NAMES:
                    model = fit(build(name, seed, C_, False), name, Xtr, P.y_train)
                    f = model.predict_proba
                    tgt = model.predict(Xe)
                    same = model.predict(Xn) == tgt
                    confs = {"est_P8_B8": (8, bg8), "est_P64_B8": (64, bg8), "est_P32_B32": (32, bg32)}
                    phis = {}
                    for cname, (p, bg) in confs.items():
                        e = PermutationShapley(f, bg, p, seed=seed)
                        ph, ph_n = e.explain(Xe, tgt), e.explain(Xn, tgt)
                        ph_r = e.explain(Xe, tgt, seed=seed + 10_000)
                        phis[cname] = ph
                        rows.append(dict(dataset=cfg["name"], task=task, seed=seed, model=name, config=cname,
                                         jac_noise=float(np.mean(M.topk_jaccard(ph, ph_n, 5)[same])),
                                         jac_repeat=float(np.mean(M.topk_jaccard(ph, ph_r, 5))),
                                         flip=float(1 - same.mean()), n=int(len(Xe))))
                    if name in TREES:
                        for cname, bg in (("exact_B8", bg8), ("exact_B32", bg32)):
                            try:
                                ph, ph_n = exact_treeshap(model, name, bg, Xe, tgt), exact_treeshap(model, name, bg, Xn, tgt)
                            except Exception as err:  # unsupported model output
                                print("TreeSHAP failed:", name, err)
                                continue
                            phis[cname] = ph
                            rows.append(dict(dataset=cfg["name"], task=task, seed=seed, model=name, config=cname,
                                             jac_noise=float(np.mean(M.topk_jaccard(ph, ph_n, 5)[same])),
                                             jac_repeat=1.0, flip=float(1 - same.mean()), n=int(len(Xe))))
                        if "exact_B8" in phis:
                            for cname in ("est_P8_B8", "est_P64_B8"):
                                rows.append(dict(dataset=cfg["name"], task=task, seed=seed, model=name,
                                                 config=f"agree_{cname}_vs_exact_B8",
                                                 jac_noise=float(np.mean(M.topk_jaccard(phis[cname], phis["exact_B8"], 5))),
                                                 jac_repeat=np.nan, flip=np.nan, n=int(len(Xe))))
                print(cfg["name"], task, seed, f"{time.time() - t0:.0f}s", flush=True)
                pd.DataFrame(rows).to_csv(a.out, index=False)
    pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
