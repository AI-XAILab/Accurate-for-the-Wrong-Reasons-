#!/usr/bin/env python3
"""Print the columns of a dataset file and flag likely identifier / ordering /
host-fingerprint columns, so that ``shortcut_columns`` in the config can be set
correctly before running the study.

    python inspect_columns.py data/5G-NIDD/Combined.csv --label "Attack Type"
"""
import argparse
import re

import pandas as pd

PATTERNS = [r"^unnamed", r"(^|[_.\s])(id|idx|index)$", r"seq", r"offset", r"ttl", r"hops", r"addr", r"\bip\b",
            r"ip\.(src|dst)", r"src ?ip|dst ?ip", r"port", r"time", r"stamp", r"stream", r"flow ?id", r"frame\.number",
            r"mac|eth\.(src|dst)", r"tcpbase", r"vid", r"tool"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--label", default=None, help="attack-type column for a quick single-column check")
    ap.add_argument("--rows", type=int, default=200_000)
    a = ap.parse_args()
    df = pd.read_csv(a.csv, nrows=a.rows, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    print(f"{len(df.columns)} columns, {len(df)} rows read\n")
    for c in df.columns:
        flag = any(re.search(p, c, re.I) for p in PATTERNS)
        nun = df[c].nunique(dropna=True)
        purity = ""
        if a.label and c != a.label and nun > 1:
            # how well does the column alone determine the label? (majority label per value)
            maj = df.groupby(c)[a.label].agg(lambda s: s.value_counts().iloc[0]).sum() / len(df)
            purity = f" label-purity={maj:.3f}"
        print(f"{'SUSPECT ' if flag else '        '}{c!r:40} dtype={str(df[c].dtype):8} unique={nun}{purity}")
    print("\nColumns marked SUSPECT (and any with label-purity close to 1 but no semantic meaning) "
          "should normally go to shortcut_columns.")


if __name__ == "__main__":
    main()
