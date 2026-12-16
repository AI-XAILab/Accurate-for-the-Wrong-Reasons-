"""Data loading, leakage-safe preprocessing and splitting.

Design decisions:
* Train / validation / test partitions. Model selection uses validation only;
  test is used only to report the performance of the selected models.
* Split can be stratified-random, group-based (e.g. session / flow id) or
  time-based.
* All preprocessing is fitted on the training partition only.
* All models are trained and explained in ONE common standardised feature space,
  so perturbation noise and deletion baselines mean the same thing for every
  model family. Tree models are invariant to this monotone rescaling.
* Identifier / ordering / host-fingerprint columns are removed through the
  ``shortcut_columns`` list of the dataset config.
"""
from __future__ import annotations

import dataclasses
import json
import logging
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

log = logging.getLogger(__name__)


@dataclasses.dataclass
class Prepared:
    """Arrays in the common standardised space plus bookkeeping."""

    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    feature_names: list
    numeric_mask: np.ndarray          # True for standardised numeric columns
    class_names: list
    source_columns: list              # original column for every output feature
    stats: dict                       # sizes, class counts, duplicates ...


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def load_frame(cfg: dict, seed: int) -> pd.DataFrame:
    paths = cfg["path"] if isinstance(cfg["path"], list) else [cfg["path"]]
    frames = []
    for p in paths:
        if p.endswith(".parquet"):
            frames.append(pd.read_parquet(p))
        else:
            frames.append(pd.read_csv(p, low_memory=False))
    df = pd.concat(frames, ignore_index=True)
    df.columns = [str(c).strip() for c in df.columns]
    max_rows = cfg.get("max_rows")
    if max_rows and len(df) > max_rows:
        # stratified subsample on the attack label so rare classes survive
        lab = cfg.get("attack_label") or cfg["binary_label"]
        rng = np.random.default_rng(seed)
        frac = max_rows / len(df)
        keep = []
        for _, idx in df.groupby(lab).indices.items():
            k = max(1, int(round(len(idx) * frac)))
            keep.append(rng.choice(idx, size=min(k, len(idx)), replace=False))
        df = df.iloc[np.sort(np.concatenate(keep))].reset_index(drop=True)
    return df


def make_labels(df: pd.DataFrame, cfg: dict, task: str):
    """Return (y_raw, mask). Binary: benign=0/malicious=1. Multi: attack type on
    malicious rows only (benign excluded, as in the paper; see e2e evaluation)."""
    blab = cfg["binary_label"]
    benign_vals = set(map(str, cfg.get("benign_values", ["Benign", "benign", "BENIGN", "0", "Normal", "normal"])))
    is_benign = df[blab].astype(str).str.strip().isin(benign_vals)
    if task == "binary":
        return (~is_benign).astype(int).to_numpy(), np.ones(len(df), bool)
    if task == "multi":
        alab = cfg["attack_label"]
        mask = ~is_benign.to_numpy()
        return df[alab].astype(str).str.strip().to_numpy(), mask
    if task == "e2e":  # benign + attack types in one label space
        alab = cfg["attack_label"]
        y = np.where(is_benign, "Benign", df[alab].astype(str).str.strip())
        return y, np.ones(len(df), bool)
    raise ValueError(task)


# --------------------------------------------------------------------------
# Splitting
# --------------------------------------------------------------------------
def split_indices(df: pd.DataFrame, y: np.ndarray, cfg: dict, seed: int):
    mode = cfg.get("split", "random")
    n = len(df)
    idx = np.arange(n)
    test_frac, val_frac = cfg.get("test_size", 0.2), cfg.get("val_size", 0.2)
    if mode == "group":
        g = df[cfg["group_column"]].astype(str).to_numpy()
        gss = GroupShuffleSplit(n_splits=1, test_size=test_frac, random_state=seed)
        tr_val, te = next(gss.split(idx, y, g))
        gss2 = GroupShuffleSplit(n_splits=1, test_size=val_frac / (1 - test_frac), random_state=seed + 1)
        tr, va = next(gss2.split(tr_val, y[tr_val], g[tr_val]))
        return tr_val[tr], tr_val[va], te
    if mode == "time":
        tcol = df[cfg["time_column"]]
        t = pd.to_numeric(tcol, errors="coerce")
        if t.notna().mean() < 0.95:                      # textual timestamps
            t = pd.to_datetime(tcol, errors="coerce").astype("int64")
        order = np.argsort(t.fillna(t.min()).to_numpy(), kind="stable")
        n_te, n_va = int(n * test_frac), int(n * val_frac)
        return order[: n - n_te - n_va], order[n - n_te - n_va: n - n_te], order[n - n_te:]
    strat = y if _can_stratify(y) else None
    tr_val, te = train_test_split(idx, test_size=test_frac, random_state=seed, stratify=strat)
    strat2 = y[tr_val] if strat is not None and _can_stratify(y[tr_val]) else None
    tr, va = train_test_split(tr_val, test_size=val_frac / (1 - test_frac), random_state=seed + 1, stratify=strat2)
    return tr, va, te


def _can_stratify(y):
    _, c = np.unique(y, return_counts=True)
    return c.min() >= 3


# --------------------------------------------------------------------------
# Preprocessing (fit on train only)
# --------------------------------------------------------------------------
class Preprocessor:
    def __init__(self, max_levels=20, min_support=0.01, min_non_null=0.5):
        self.max_levels, self.min_support, self.min_non_null = max_levels, min_support, min_non_null

    def fit(self, df: pd.DataFrame):
        self.num_cols, self.cat_cols = [], []
        nn = df.notna().mean()
        for c in df.columns:
            if nn[c] < self.min_non_null:      # mostly-missing columns are dropped
                continue
            conv = pd.to_numeric(df[c], errors="coerce")
            if conv.notna().mean() >= 0.95:
                self.num_cols.append(c)
            else:
                self.cat_cols.append(c)
        num = self._num(df)
        self.median = num.median()
        num = num.fillna(self.median)
        self.mean = num.mean()
        self.std = num.std(ddof=0).replace(0, 1.0)
        keep = num.std(ddof=0) > 0          # drop constant columns
        self.num_cols = [c for c in self.num_cols if keep[c]]
        self.levels = {}
        for c in self.cat_cols:
            freq = df[c].astype(str).value_counts(normalize=True)
            lv = list(freq[freq >= self.min_support].index[: self.max_levels])
            if lv:
                self.levels[c] = lv
        self.cat_cols = list(self.levels)
        return self

    def _num(self, df):
        return df[self.num_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        num = self._num(df).fillna(self.median[self.num_cols])
        Xn = ((num - self.mean[self.num_cols]) / self.std[self.num_cols]).to_numpy(np.float32)
        blocks = [Xn]
        for c in self.cat_cols:
            s = df[c].astype(str)
            lv = self.levels[c]
            oh = np.zeros((len(df), len(lv) + 1), np.float32)
            pos = s.map({v: i for i, v in enumerate(lv)}).fillna(len(lv)).astype(int).to_numpy()
            oh[np.arange(len(df)), pos] = 1.0
            blocks.append(oh)
        X = np.concatenate(blocks, axis=1)
        return np.clip(X, -50, 50)  # guards against extreme heavy-tailed values

    @property
    def feature_names(self):
        names = list(self.num_cols)
        for c in self.cat_cols:
            names += [f"{c}={v}" for v in self.levels[c]] + [f"{c}=other"]
        return names

    @property
    def source_columns(self):
        src = list(self.num_cols)
        for c in self.cat_cols:
            src += [c] * (len(self.levels[c]) + 1)
        return src

    @property
    def numeric_mask(self):
        m = np.zeros(len(self.feature_names), bool)
        m[: len(self.num_cols)] = True
        return m


def prepare(cfg: dict, task: str, seed: int, regime: str = "clean",
            df: Optional[pd.DataFrame] = None) -> Prepared:
    """regime='clean' removes identifier/shortcut columns; 'full' only removes
    the columns of a conventional pipeline (``drop_columns``: IP addresses, row index)."""
    df = load_frame(cfg, seed) if df is None else df
    y_raw, mask = make_labels(df, cfg, task)
    df, y_raw = df.loc[mask].reset_index(drop=True), y_raw[mask]

    label_cols = [cfg["binary_label"], cfg.get("attack_label")] + cfg.get("label_leak_columns", [])
    drop = set(c for c in label_cols if c) | set(cfg.get("drop_columns", []))
    if regime == "clean":
        drop |= set(cfg.get("shortcut_columns", []))
    for c in (cfg.get("group_column"), cfg.get("time_column")):
        if c:
            drop.add(c)  # never a model input
    feats = [c for c in df.columns if c not in drop]
    n_before_dedup = len(df)
    if cfg.get("dedup"):
        # remove exact repeats of (model inputs, label) BEFORE splitting, so that no
        # test row can also occur in training; conflicting labels are kept once each
        key = df[feats].copy()
        key["__label__"] = y_raw
        h = pd.util.hash_pandas_object(key, index=False)
        keep = ~h.duplicated().to_numpy()
        df, y_raw = df.loc[keep].reset_index(drop=True), y_raw[keep]
        log.info("%s: dedup kept %d of %d rows", cfg["name"], len(df), n_before_dedup)
    n_after_dedup = len(df)
    # rare attack classes cannot be split / evaluated reliably
    if task != "binary":
        vals, cnt = np.unique(y_raw, return_counts=True)
        keep_cls = set(vals[cnt >= cfg.get("min_class_count", 30)])
        m = np.isin(y_raw, list(keep_cls))
        if (~m).any():
            log.warning("%s: dropping rare classes %s", cfg["name"], sorted(set(vals) - keep_cls))
        df, y_raw = df.loc[m].reset_index(drop=True), y_raw[m]

    tr, va, te = split_indices(df, y_raw, cfg, seed)

    pre = Preprocessor(cfg.get("max_levels", 20), cfg.get("min_level_support", 0.01),
                       cfg.get("min_non_null", 0.5)).fit(df.iloc[tr][feats])
    Xtr, Xva, Xte = (pre.transform(df.iloc[i][feats]) for i in (tr, va, te))

    classes = sorted(np.unique(y_raw).tolist()) if task != "binary" else [0, 1]
    cmap = {c: i for i, c in enumerate(classes)}
    enc = lambda a: np.array([cmap[v] for v in a])  # noqa: E731
    ytr, yva, yte = enc(y_raw[tr]), enc(y_raw[va]), enc(y_raw[te])

    stats = {
        "dataset": cfg["name"], "task": task, "regime": regime, "seed": seed,
        "split": cfg.get("split", "random"),
        "n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)),
        "n_features": int(Xtr.shape[1]),
        "class_counts_test": {str(classes[k]): int(v) for k, v in zip(*np.unique(yte, return_counts=True))},
        "dropped_columns": sorted(c for c in drop if c in df.columns),
        "rows_before_dedup": int(n_before_dedup), "rows_after_dedup": int(n_after_dedup),
        "test_rows_duplicated_in_train": duplicate_fraction(Xtr, Xte),
    }
    stats.update(label_ambiguity(np.vstack([Xtr, Xva, Xte]), np.concatenate([ytr, yva, yte])))
    log.info("prepared %s", json.dumps({k: stats[k] for k in ("dataset", "task", "regime", "n_train", "n_test", "n_features")}))
    return Prepared(Xtr, Xva, Xte, ytr, yva, yte, pre.feature_names, pre.numeric_mask,
                    [str(c) for c in classes], pre.source_columns, stats)


def duplicate_fraction(Xtr: np.ndarray, Xte: np.ndarray) -> float:
    """Fraction of test rows whose full feature vector also appears in train."""
    h = lambda X: pd.util.hash_pandas_object(pd.DataFrame(np.round(X, 6)), index=False).to_numpy()  # noqa: E731
    return float(np.isin(h(Xte), h(Xtr)).mean())


def label_ambiguity(X: np.ndarray, y: np.ndarray) -> dict:
    """Share of rows whose exact feature vector also occurs with another label, and
    the highest accuracy any classifier could reach on these features (each group
    of identical vectors predicted as its majority label)."""
    h = pd.util.hash_pandas_object(pd.DataFrame(np.round(X, 6)), index=False).to_numpy()
    d = pd.DataFrame({"h": h, "y": y})
    nun = d.groupby("h")["y"].transform("nunique")
    maj = d.groupby(["h", "y"]).size().groupby(level=0).max().sum()
    return {"ambiguous_row_share": float((nun > 1).mean()), "max_achievable_acc": float(maj / len(d))}
