"""Data-validity audits and end-to-end evaluation.

* single_feature_leak_test: a depth-4 tree trained on ONE source
  column at a time. A single column that almost perfectly separates the classes
  (e.g. a record sequence number, file offset or TTL that fingerprints the
  attacking host) is a shortcut candidate.
* duplicates are reported by data.prepare (test rows also present in train).
* run_e2e: two-stage IDS (binary detector -> attack-type classifier) on
  ONE common split that contains benign traffic, so multiclass errors and
  detection-stage errors are both counted.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .data import prepare
from .models import MODEL_NAMES, build, fit


def single_feature_leak_test(cfg, task, seed, df=None, max_rows=100_000):
    P = prepare(cfg, task, seed, regime="full", df=df)
    rng = np.random.default_rng(seed)
    tr = rng.choice(len(P.X_train), size=min(max_rows, len(P.X_train)), replace=False)
    avg = "binary" if len(P.class_names) == 2 else "macro"
    src = np.array(P.source_columns)
    rows = []
    for col in pd.unique(src):
        cols = np.flatnonzero(src == col)
        m = DecisionTreeClassifier(max_depth=4, random_state=seed, class_weight="balanced")
        m.fit(P.X_train[tr][:, cols], P.y_train[tr])
        f1 = f1_score(P.y_val, m.predict(P.X_val[:, cols]), average=avg, zero_division=0) * 100
        rows.append({"dataset": cfg["name"], "task": task, "column": col, "single_feature_f1": f1,
                     "listed_as_shortcut": col in set(cfg.get("shortcut_columns", []))})
    out = pd.DataFrame(rows).sort_values("single_feature_f1", ascending=False)
    out.attrs["dup"] = P.stats["test_rows_duplicated_in_train"]
    return out


def run_e2e(cfg, seed, regime="clean", df=None, xcfg=None, models=None):
    xcfg = xcfg or {}
    P = prepare(cfg, "e2e", seed, regime, df=df)
    benign = P.class_names.index("Benign")
    ytr_b = (P.y_train != benign).astype(int)
    rows = []
    attack_classes = [i for i in range(len(P.class_names)) if i != benign]
    for name in models or MODEL_NAMES:
        mb = fit(build(name, seed, 2, xcfg.get("allow_xgb_fallback", False)), name, P.X_train, ytr_b)
        mal = P.y_train != benign
        # re-index attack labels to 0..K-1 for the second stage
        remap = {c: i for i, c in enumerate(attack_classes)}
        ym = np.array([remap[c] for c in P.y_train[mal]])
        # the second stage has its own scaler, fitted on training attacks only (a
        # scaler fitted with benign traffic pushes attack rows to extreme values)
        sc = StandardScaler().fit(P.X_train[mal])
        mm = fit(build(name, seed, len(attack_classes), xcfg.get("allow_xgb_fallback", False)), name,
                 sc.transform(P.X_train[mal]), ym)
        stage1 = mb.predict(P.X_test)
        pred = np.full(len(P.y_test), benign)
        hit = stage1 == 1
        if hit.any():
            pred[hit] = np.array(attack_classes)[mm.predict(sc.transform(P.X_test[hit]))]
        is_att = P.y_test != benign
        # oracle second stage = attack-only multiclass score as reported in the paper
        oracle = np.array(attack_classes)[mm.predict(sc.transform(P.X_test[is_att]))]
        rows.append({
            "dataset": cfg["name"], "model": name, "seed": seed,
            "e2e_macro_f1": f1_score(P.y_test, pred, average="macro") * 100,
            "e2e_attack_macro_f1": f1_score(P.y_test, pred, labels=attack_classes, average="macro") * 100,
            "attack_only_macro_f1": f1_score(P.y_test[is_att], oracle, average="macro") * 100,
            "missed_attacks_pct": float(((pred == benign) & is_att).sum() / max(1, is_att.sum()) * 100),
        })
    return rows
