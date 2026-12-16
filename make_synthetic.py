#!/usr/bin/env python3
"""Synthetic 5G-like flow data for smoke-testing the pipeline (NOT for results).

Contains deliberate artefacts so that the audits can be checked:
* ``Seq``  : record index, rows are written in blocks per class -> shortcut;
* ``sTtl`` : nearly identifies the (attacking) host -> shortcut;
* exact duplicate rows.
"""
import os
import sys

import numpy as np
import pandas as pd


def make(n=6000, seed=0, path="data/synthetic/synth.csv"):
    rng = np.random.default_rng(seed)
    classes = ["Benign", "UDPFlood", "SYNFlood", "HTTPFlood", "SYNScan"]
    probs = [0.5, 0.15, 0.15, 0.1, 0.1]
    y = rng.choice(classes, size=n, p=probs)
    y = np.sort(y)  # capture in blocks -> Seq becomes a shortcut
    k = np.array([classes.index(v) for v in y])
    d = {}
    d["Seq"] = np.arange(n)
    d["sTtl"] = np.where(k == 0, rng.choice([64, 128], n), 60 + k) + (rng.random(n) < 0.03) * 5
    d["Dur"] = rng.exponential(1 + k, n)
    d["TotPkts"] = rng.poisson(5 + 6 * (k == 1) + 3 * (k == 2), n)
    d["TotBytes"] = d["TotPkts"] * rng.normal(300 + 200 * (k == 3), 40, n)
    d["SrcRate"] = rng.lognormal(1 + 0.6 * (k == 1), 0.6, n)
    d["SynAck"] = rng.exponential(0.1 + 0.3 * (k == 2), n)
    d["TcpRtt"] = rng.exponential(0.05 + 0.1 * (k == 4), n)
    for j in range(8):
        d[f"noise{j}"] = rng.normal(size=n)
    d["Proto"] = np.where(np.isin(k, [1]), "udp", np.where(rng.random(n) < 0.1, "icmp", "tcp"))
    d["State"] = rng.choice(["CON", "REQ", "RST", "FIN"], n, p=[0.4, 0.3, 0.2, 0.1])
    d["Label"] = np.where(k == 0, "Benign", "Malicious")
    d["Attack Type"] = y
    d["Attack Tool"] = np.where(k == 0, "Benign", "hping3")
    d["StartTime"] = np.sort(rng.random(n))
    df = pd.DataFrame(d)
    df = pd.concat([df, df.sample(200, random_state=seed)], ignore_index=True)  # duplicates
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print("wrote", path, df.shape)


if __name__ == "__main__":
    make(int(sys.argv[1]) if len(sys.argv) > 1 else 6000)
