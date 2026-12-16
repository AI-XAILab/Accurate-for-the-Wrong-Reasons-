#!/usr/bin/env python3
"""Run every experiment of the revised paper and regenerate all LaTeX tables.

    python run_all.py --config configs/paper.json            # full study
    python run_all.py --config configs/synthetic.json         # smoke test
    python run_all.py --config configs/paper.json --report-only

Runs are resumable: finished runs found in results/summary.csv are skipped.
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import sys

import pandas as pd

from qxaif.audit import run_e2e, single_feature_leak_test
from qxaif.data import load_frame
from qxaif.evaluate import run_one
from qxaif.report import build_all, build_publication_tables

log = logging.getLogger("qxaif")


def check_columns(cfg):
    path = cfg["path"][0] if isinstance(cfg["path"], list) else cfg["path"]
    cols = set(c.strip() for c in pd.read_csv(path, nrows=5).columns)
    for key in ("binary_label", "attack_label"):
        if cfg.get(key) and cfg[key] not in cols:
            sys.exit(f"[{cfg['name']}] label column '{cfg[key]}' not found. Columns: {sorted(cols)}")
    for key in ("drop_columns", "shortcut_columns", "label_leak_columns"):
        missing = [c for c in cfg.get(key, []) if c not in cols]
        if missing:
            log.warning("[%s] %s not in file (ignored): %s", cfg["name"], key, missing)
    alt = cfg.get("alt_split") or {}
    for key in ("group_column", "time_column"):
        c = alt.get(key) or cfg.get(key)
        if c and c not in cols:
            log.warning("[%s] %s '%s' missing -> alternative split disabled", cfg["name"], key, c)
            cfg["alt_split"] = None


def append(path, rows):
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(path, mode="a", header=not os.path.exists(path), index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--tables-dir", default=None)
    ap.add_argument("--datasets", nargs="*", help="subset of dataset names")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    C = json.load(open(args.config))
    out = C["out_dir"]
    os.makedirs(out, exist_ok=True)
    xcfg = C["explainer"]
    tables_dir = args.tables_dir or os.path.join(out, "tables")
    json.dump(C, open(os.path.join(out, "config_used.json"), "w"), indent=2)

    if not args.report_only:
        summ = os.path.join(out, "summary.csv")
        done = set(pd.read_csv(summ)["run"]) if os.path.exists(summ) else set()
        mr, ms_ = C.get("main_regime", "clean"), C.get("main_screening", "mi")
        for cfg in C["datasets"]:
            if args.datasets and cfg["name"] not in args.datasets:
                continue
            check_columns(cfg)
            df = load_frame(cfg, seed=0)
            log.info("%s: %d rows loaded", cfg["name"], len(df))
            jobs = []
            for task in C["tasks"]:
                for s in C["seeds"]:
                    jobs.append((cfg, task, s, mr, ms_, None))
                for s in C.get("ablation_seeds", []):
                    if C.get("run_full_regime"):
                        jobs.append((cfg, task, s, "full", ms_, None))
                    if C.get("run_no_screening"):
                        jobs.append((cfg, task, s, mr, "none", None))
                    if C.get("run_alt_split") and cfg.get("alt_split"):
                        alt = copy.deepcopy(cfg)
                        alt.update(cfg["alt_split"])
                        jobs.append((alt, task, s, mr, ms_, f"{mr}_altsplit"))
            for c, task, s, reg, scr, lab in jobs:
                rid = f"{c['name']}__{task}__{lab or reg}__{scr}__s{s}"
                if rid in done:
                    log.info("skip %s (done)", rid)
                    continue
                try:
                    rows = run_one(c, task, s, reg, scr, xcfg, out, df=df, regime_label=lab)
                except Exception as e:  # keep going; failure is logged and reported
                    log.exception("run %s failed: %s", rid, e)
                    continue
                append(summ, rows)
                done.add(rid)
            if C.get("run_leak_test"):
                for task in C["tasks"]:
                    L = single_feature_leak_test(cfg, task, 0, df=df)
                    append(os.path.join(out, "leak_test.csv"), L.to_dict("records"))
            if C.get("run_e2e"):
                for s in C.get("ablation_seeds", C["seeds"][:1]):
                    append(os.path.join(out, "e2e.csv"), run_e2e(cfg, s, mr, df=df, xcfg=xcfg))
    st = build_all(out, tables_dir, xcfg, C.get("main_regime", "clean"), C.get("main_screening", "mi"))
    build_publication_tables(out, tables_dir, xcfg, C.get("main_regime", "clean"), C.get("main_screening", "mi"))
    print(st.to_string())
    log.info("tables written to %s", tables_dir)


if __name__ == "__main__":
    main()
