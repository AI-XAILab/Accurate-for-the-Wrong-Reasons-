#!/usr/bin/env python3
"""Publication figures, generated from results/ only.

    python make_figures.py --results results --out figures

fig_framework.pdf   protocol overview (panels with example boxes)
fig_artefacts.pdf   share of attribution on capture-artefact columns (5G-NIDD)
fig_shortcut.pdf    F1 with vs. without capture artefacts (dot pairs with deltas)
fig_quality.pdf     QXAI per setting (grouped bars, SD error bars, value labels)
fig_robustness.pdf  top-5 Jaccard under 1% noise vs. estimator repeatability
fig_delta.pdf       selected model as a function of the tolerance delta
fig_weights.pdf     share of random weightings selecting each model
fig_tradeoff.pdf    (appendix) validation F1 vs QXAI per model and split
fig_attr_<ds>.pdf   (appendix) mean |attribution| of the top clean features
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Patch, Rectangle  # noqa: E402

# ---------------------------------------------------------------- style
# Two family hues (tree models = orange, neural networks = blue), validated for
# CVD separation; hatching distinguishes models within a family (second channel),
# and every bar carries its value as a direct label.
ORANGE, BLUE = "#E8A06A", "#5AA6DB"
ORDER = ["DT", "RF", "GBDT", "MLP", "DNN"]
FAMILY = {"DT": ORANGE, "RF": ORANGE, "GBDT": ORANGE, "MLP": BLUE, "DNN": BLUE}
HATCH = {"DT": "", "RF": "///", "GBDT": "...", "MLP": "", "DNN": "///"}
MARKERS = {"DT": "o", "RF": "s", "GBDT": "D", "MLP": "^", "DNN": "v"}
C_FULL, C_CLEAN = "#3B7DD8", "#E0483E"        # dot pairs: with / without artefacts
INK, INK2, GRID = "#1a1a1a", "#555555", "#d9d9d9"
SETTINGS = [("5G-NIDD", "binary"), ("5G-NIDD", "multi"), ("5GC-PFCP", "binary"),
            ("5GC-PFCP", "multi"), ("5GAD", "binary"), ("5GAD", "multi")]
LABEL = {"binary": "detection", "multi": "attack type"}
COL_W, TEXT_W = 3.5, 7.16


def setup_style():
    fam = "Inter" if any(f.name == "Inter" for f in font_manager.fontManager.ttflist) else "DejaVu Sans"
    plt.rcParams.update({
        "font.family": fam, "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 8,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.edgecolor": INK, "axes.linewidth": 0.7, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK, "xtick.major.size": 3, "ytick.major.size": 3,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
        "grid.linestyle": (0, (4, 3)), "axes.axisbelow": True,
        "legend.frameon": True, "legend.edgecolor": "#cccccc", "legend.fancybox": True, "legend.framealpha": 1,
        "hatch.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
        "figure.dpi": 150, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    })


def save(fig, out, name):
    fig.savefig(os.path.join(out, name + ".pdf"))
    fig.savefig(os.path.join(out, name + ".png"), dpi=220)
    plt.close(fig)


def main_runs(S):
    return S[(S.regime == "clean") & (S.screening == "mi")]


def settings_label(d, t):
    return f"{d}\n{LABEL[t]}"


def bar(ax, x, h, m, width, err=None):
    """Bar in the family colour; hatch drawn in black on top (reference style)."""
    ax.bar(x, h, width, color=FAMILY[m], edgecolor="white", linewidth=0.8, zorder=2)
    if HATCH[m]:
        ax.bar(x, h, width, color="none", edgecolor=INK, hatch=HATCH[m], linewidth=0, zorder=3)
    if err is not None:
        ax.errorbar(x, h, yerr=err, fmt="none", ecolor=INK, elinewidth=0.8, capsize=2.2, capthick=0.8, zorder=4)


def model_handles(models):
    return [Patch(facecolor=FAMILY[m], edgecolor=INK if HATCH[m] else "white", hatch=HATCH[m], lw=0, label=m)
            for m in models]


# ---------------------------------------------------------------- framework
NAVY, PANEL_EDGE, MUTED = "#1F3B5C", "#2B2B2B", "#5A5A5A"


def _rbox(ax, x, y, w, h, fc, ec="none", lw=0.0, r=4.0, z=2, **kw):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z, **kw)
    ax.add_patch(p)
    return p


def _card(ax, x, y, w, head, body, strip):
    """Two-line card: question (white) above result (tinted strip)."""
    h_top, h_bot = 25.0, 21.0
    _rbox(ax, x, y, w, h_top + h_bot, "white", ec="#B8B8B8", lw=0.6, r=3.5, z=2)
    _rbox(ax, x + 0.3, y + 0.3, w - 0.6, h_bot, strip, r=3.2, z=3)
    ax.add_patch(Rectangle((x + 0.3, y + h_bot - 4), w - 0.6, 4, fc=strip, ec="none", zorder=3))
    t1 = ax.text(x + 6, y + h_bot + h_top / 2, head, ha="left", va="center", fontsize=6.3, zorder=5)
    t2 = ax.text(x + 6, y + h_bot / 2, body, ha="left", va="center", fontsize=6.3, zorder=5)
    return [(t1, (x, y + h_bot, w, h_top)), (t2, (x, y, w, h_bot))]


def fig_framework(out, st):
    W, H = 716.0, 262.0
    fig = plt.figure(figsize=(W / 100, H / 100))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")
    pw, gap, y0, ph = 158.0, 27.0, 6.0, 214.0
    xs = [1 + k * (pw + gap) for k in range(4)]
    titles = ["Audit the data", "Explain every detector", "Score against references", "Select within a tolerance"]
    peach, lilac, mint, sky = "#F8D5B8", "#DDD5F3", "#D5ECCF", "#D3E4F5"
    checks = []
    for k, (x, t) in enumerate(zip(xs, titles)):
        _rbox(ax, x, y0, pw, ph, "#FAFAFA", ec=PANEL_EDGE, lw=1.3, r=8, z=1)
        ax.add_patch(plt.Circle((x + 12, y0 + ph + 19), 8.2, fc=NAVY, ec="none", zorder=3))
        ax.text(x + 12, y0 + ph + 18.6, str(k + 1), ha="center", va="center", color="white", fontsize=7.2,
                fontweight="bold", zorder=4)
        ax.text(x + 25, y0 + ph + 18.6, t, ha="left", va="center", fontsize=8.2, fontweight="bold", color=PANEL_EDGE)
        if k < 3:
            ax.add_patch(FancyArrowPatch((x + pw + 4, y0 + ph / 2), (x + pw + gap - 4, y0 + ph / 2),
                                         arrowstyle="-|>,head_length=5,head_width=3", lw=1.6, color=PANEL_EDGE,
                                         shrinkA=0, shrinkB=0, zorder=5))
    cw = pw - 16

    def stack(x, cards, foot):
        for n, (a, b, c) in enumerate(cards):
            checks.extend(_card(ax, x + 8, y0 + ph - 10 - (n + 1) * 46 - n * 9, cw, a, b, c))
        ft = ax.text(x + pw / 2, y0 + 15, foot, ha="center", va="center", fontsize=6.1, color=MUTED, style="italic")
        checks.append((ft, (x + 4, y0, pw - 8, 30)))

    stack(xs[0], [(r"$\mathbf{Check}$  one column alone", rf"Seq: F1 {st['seq_f1']:.1f}%  $\rightarrow$  removed", peach),
                  (r"$\mathbf{Check}$  same input, two labels", rf"{st['amb']:.0f}% of flows; acc. $\leq$ {st['maxacc']:.1f}%", peach),
                  (r"$\mathbf{Check}$  test rows in training", rf"{st['dup']:.0f}% of test rows duplicated", peach)],
          "5G-NIDD detection")
    # panel 2: five detectors -> one estimator -> attribution matrix
    x = xs[1]
    cy = y0 + ph - 30
    chip_w, chip_gap = 27.0, 3.5
    x_c0 = x + (pw - (5 * chip_w + 4 * chip_gap)) / 2
    est_x, est_w, est_y, est_h = x + 22, pw - 44, y0 + 102, 40
    for k, m in enumerate(ORDER):
        cx = x_c0 + k * (chip_w + chip_gap)
        _rbox(ax, cx, cy, chip_w, 16, FAMILY[m], r=3, z=3)
        tt = ax.text(cx + chip_w / 2, cy + 8, m, ha="center", va="center", fontsize=5.6, fontweight="bold",
                     color=PANEL_EDGE, zorder=4)
        checks.append((tt, (cx, cy, chip_w, 16)))
        ax.add_patch(FancyArrowPatch((cx + chip_w / 2, cy - 1), (x + pw / 2 + (k - 2) * 9, est_y + est_h + 1),
                                     arrowstyle="-|>,head_length=2.6,head_width=1.5", lw=0.7, color=MUTED,
                                     shrinkA=0, shrinkB=0, zorder=2))
    ax.text(x + pw / 2, cy + 23, "candidate detectors", ha="center", va="center", fontsize=6.0, color=MUTED)
    _rbox(ax, est_x, est_y, est_w, est_h, NAVY, r=4, z=3)
    te = ax.text(x + pw / 2, est_y + est_h / 2, "one permutation-Shapley\nestimator, same seed", ha="center",
                 va="center", fontsize=6.3, color="white", zorder=4, linespacing=1.3)
    checks.append((te, (est_x, est_y, est_w, est_h)))
    ax.add_patch(FancyArrowPatch((x + pw / 2, est_y - 1), (x + pw / 2, y0 + 84), arrowstyle="-|>,head_length=3,head_width=1.8",
                                 lw=0.9, color=PANEL_EDGE, shrinkA=0, shrinkB=0, zorder=3))
    rng = np.random.default_rng(3)
    gx, gy, cs = x + pw / 2 - 27, y0 + 38, 9.0
    vals = np.abs(rng.normal(size=(5, 6))) * np.linspace(1.4, 0.3, 6)
    for r_ in range(5):
        for c_ in range(6):
            v = min(vals[r_, c_] / 2.0, 1.0)
            ax.add_patch(Rectangle((gx + c_ * cs, gy + (4 - r_) * cs), cs - 1, cs - 1,
                                   fc=plt.cm.Blues(0.15 + 0.75 * v), ec="none", zorder=3))
    ax.text(gx - 4, gy + 2.5 * cs, "rows", ha="right", va="center", fontsize=5.6, color=MUTED, rotation=90)
    ax.text(gx + 3 * cs, gy - 5, "features", ha="center", va="center", fontsize=5.6, color=MUTED)
    ft = ax.text(x + pw / 2, y0 + 15, "same background and features", ha="center", va="center", fontsize=6.1,
                 color=MUTED, style="italic")
    checks.append((ft, (x + 4, y0, pw - 8, 30)))
    stack(xs[2], [(r"$\mathbf{Faithful}$  delete top features", "vs. random order (= 0.5)", lilac),
                  (r"$\mathbf{Robust}$  top-5 under noise", "vs. the estimator's own repeat", mint),
                  (r"$\mathbf{Simple}$  features for 80% mass", "+ Gini; no tuned thresholds", sky)],
          r"QXAI $= 0.56\,S_f + 0.32\,S_r + 0.12\,S_c$")
    stack(xs[3], [(r"$\mathbf{Admit}$  F1 $\geq$ best $-\,\delta$", st["adm"], sky),
                  (r"$\mathbf{Select}$  highest QXAI", rf"{st['sel']} in {st['selfreq']} splits", sky),
                  (r"$\mathbf{Report}$  is the choice stable?", r"splits, $\delta$ sweep, weights", sky)],
          r"5GC-PFCP detection, $\delta = 0.5$")
    # layout check: every label must sit inside its box with a margin
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    for t, (bx, by, bw, bh) in checks:
        (x0, y0_), (x1, y1) = inv.transform(t.get_window_extent(rend))
        if x0 < bx + 2 or x1 > bx + bw - 2 or y0_ < by or y1 > by + bh:
            raise RuntimeError(f"framework label does not fit: {t.get_text()!r}")
    save(fig, out, "fig_framework")


# ---------------------------------------------------------------- bar charts
def fig_artefacts(S, R, out, shortcut_cols):
    fig, ax = plt.subplots(figsize=(COL_W, 2.0))
    w = 0.15
    for gi, task in enumerate(("binary", "multi")):
        for k, m in enumerate(ORDER):
            vals = []
            for p in sorted(glob.glob(os.path.join(R, "raw", f"5G-NIDD__{task}__full__mi__s*", f"{m}_attributions.npz")))[:2]:
                z = np.load(p, allow_pickle=True)
                imp = np.abs(z["phi"]).mean(0)
                imp = imp / imp.sum()
                feats = [str(f).split("=")[0] for f in z["features"]]
                vals.append(100 * sum(v for f, v in zip(feats, imp) if f in shortcut_cols))
            x = gi + (k - 2) * w
            v = float(np.mean(vals))
            bar(ax, x, v, m, w * 0.92)
            ax.text(x, v + 1.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.4)
    ax.set_xticks([0, 1], ["Detection", "Attack type"])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(0, 100)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))
    ax.set_ylabel("Attribution on capture artefacts")
    ax.legend(handles=model_handles(ORDER), ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.18),
              handlelength=1.3, columnspacing=0.8, fontsize=6.5)
    save(fig, out, "fig_artefacts")


def _grouped(ax, groups, getter, fmt, ylim, err=True):
    w = 0.155
    allv = {m: [] for m in ORDER}
    for gi, key in enumerate(groups):
        for k, m in enumerate(ORDER):
            mu, sd = getter(key, m)
            allv[m].append(mu)
            x = gi + (k - 2) * w
            bar(ax, x, mu, m, w * 0.92, sd if err else None)
            ax.text(x, mu + (sd if err else 0) + 0.012 * (ylim[1] - ylim[0]), fmt(mu), ha="center", va="bottom", fontsize=5.5)
    gi = len(groups)
    for k, m in enumerate(ORDER):
        mu = float(np.mean(allv[m]))
        x = gi + (k - 2) * w
        bar(ax, x, mu, m, w * 0.92)
        ax.text(x, mu + 0.012 * (ylim[1] - ylim[0]), fmt(mu), ha="center", va="bottom", fontsize=5.5)
    ax.set_ylim(*ylim)
    ax.set_xlim(-0.5, gi + 0.5)
    return list(range(gi + 1))


def _fmt2(v):
    return "1.0" if v >= 0.995 else f"{v:.2f}"[1:]


def fig_quality(S, out):
    M = main_runs(S)
    fig, ax = plt.subplots(figsize=(TEXT_W, 2.2))

    def get(key, m):
        r = M[(M.dataset == key[0]) & (M.task == key[1]) & (M.model == m)].qxai
        return r.mean(), r.std()
    xt = _grouped(ax, SETTINGS, get, _fmt2, (0.4, 0.95))
    ax.set_xticks(xt, [settings_label(d, t) for d, t in SETTINGS] + ["Average"])
    ax.set_ylabel("Explanation quality (QXAI)")
    ax.legend(handles=model_handles(ORDER), ncol=5, loc="upper left", handlelength=1.4, columnspacing=1.0)
    ax.set_xlabel("Dataset and task")
    save(fig, out, "fig_quality")


def fig_robustness(S, out, sigma=0.01):
    M = main_runs(S)
    fig, ax = plt.subplots(figsize=(TEXT_W, 2.2))

    def get(key, m):
        r = M[(M.dataset == key[0]) & (M.task == key[1]) & (M.model == m)][f"jac_{sigma}"]
        return r.mean(), r.std()
    xt = _grouped(ax, SETTINGS, get, _fmt2, (0, 1.12))
    w = 0.155
    for gi, key in enumerate(SETTINGS):
        for k, m in enumerate(ORDER):
            rep = M[(M.dataset == key[0]) & (M.task == key[1]) & (M.model == m)].jac_rep.mean()
            x = gi + (k - 2) * w
            ax.plot([x - w * 0.44, x + w * 0.44], [rep, rep], color=INK, lw=1.5, zorder=5, solid_capstyle="butt")
    ax.set_xticks(xt, [settings_label(d, t) for d, t in SETTINGS] + ["Average"])
    ax.set_ylabel("Top-5 overlap under 1% noise")
    ax.yaxis.set_major_locator(mticker.FixedLocator([0, 0.2, 0.4, 0.6, 0.8, 1.0]))
    h = model_handles(ORDER) + [Line2D([], [], color=INK, lw=1.5, label="estimator repeat, no noise")]
    ax.legend(handles=h, ncol=6, loc="upper center", bbox_to_anchor=(0.5, 1.14), handlelength=1.4, columnspacing=1.0)
    ax.set_xlabel("Dataset and task")
    save(fig, out, "fig_robustness")


# ---------------------------------------------------------------- dot pairs with deltas
def fig_shortcut(S, out):
    M = S[S.screening == "mi"]
    fig, axes = plt.subplots(1, len(SETTINGS), figsize=(TEXT_W, 2.45))
    for ax, (d, t) in zip(axes, SETTINGS):
        f = M[(M.dataset == d) & (M.task == t) & (M.regime == "full")]
        c = M[(M.dataset == d) & (M.task == t) & (M.regime == "clean")]
        vals = []
        for k, m in enumerate(ORDER):
            a = f[f.model == m].test_f1.mean()
            b = c[(c.model == m) & c.seed.isin(set(f.seed))].test_f1.mean()
            vals.append((k, a, b))
        lo = min(min(a, b) for _, a, b in vals)
        hi = max(max(a, b) for _, a, b in vals)
        span = max(hi - lo, 1.0)
        for k, a, b in vals:
            ax.plot([k, k], [b, a], color="#d9d9d9", lw=6.5, solid_capstyle="butt", zorder=1)
            ax.scatter([k], [a], s=36, color=C_FULL, zorder=3, edgecolors="white", linewidths=0.5)
            ax.scatter([k], [b], s=36, color=C_CLEAN, zorder=3, edgecolors="white", linewidths=0.5)
            dlt = b - a
            big = abs(dlt) > 0.18 * span
            y = (a + b) / 2 if big else min(a, b) - 0.09 * span
            lab = "0.0" if abs(dlt) < 0.05 else f"{dlt:+.1f}".replace("-", "−")
            ax.text(k, y, lab, ha="center", va="center",
                    fontsize=6.3, fontweight="bold", rotation=90, zorder=4,
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.9) if big else None)
        ax.set_xticks(range(len(ORDER)), ORDER, rotation=90, fontsize=6.4)
        ax.set_xlim(-0.6, len(ORDER) - 0.4)
        ax.set_ylim(lo - 0.2 * span, hi + 0.08 * span)
        ax.set_title(f"{d}\n({LABEL[t]})", fontsize=7)
        ax.grid(axis="x", color=GRID, lw=0.5, ls="-")
        ax.spines[["top", "right"]].set_visible(True)
        ax.tick_params(axis="y", labelsize=6.3)
        ax.yaxis.set_major_locator(mticker.MaxNLocator(5))
    axes[0].set_ylabel("Test F1 (%)")
    h = [Line2D([], [], marker="o", lw=0, color=C_FULL, ms=6, label="with capture artefacts"),
         Line2D([], [], marker="o", lw=0, color=C_CLEAN, ms=6, label="artefacts removed")]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=2)
    fig.tight_layout(w_pad=0.4)
    save(fig, out, "fig_shortcut")


# ---------------------------------------------------------------- tolerance sweep and weights
def fig_delta(S, out, deltas=(0, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20)):
    M = main_runs(S)
    fig, ax = plt.subplots(figsize=(COL_W, 2.05))
    for i, (d, t) in enumerate(SETTINGS):
        g = M[(M.dataset == d) & (M.task == t)]
        for j, dl in enumerate(deltas):
            picks = []
            for _, gs in g.groupby("seed"):
                ok = gs[gs.val_f1 >= gs.val_f1.max() - dl - 1e-9]
                picks.append(ok.loc[ok.qxai.idxmax(), "model"])
            m = pd.Series(picks).value_counts().index[0]
            ax.add_patch(Rectangle((j + 0.04, i + 0.06), 0.92, 0.88, fc=FAMILY[m], ec="white", lw=0.5, zorder=2))
            if HATCH[m]:
                ax.add_patch(Rectangle((j + 0.04, i + 0.06), 0.92, 0.88, fc="none", ec=INK, hatch=HATCH[m], lw=0, zorder=3))
            ax.text(j + 0.5, i + 0.5, m, ha="center", va="center", fontsize=5.4, fontweight="semibold", zorder=4,
                    bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.9))
    k = list(deltas).index(0.5)
    ax.add_patch(Rectangle((k, 0), 1, len(SETTINGS), fill=False, ec=INK, lw=1.3, zorder=5))
    ax.set_xlim(0, len(deltas))
    ax.set_ylim(len(SETTINGS), 0)
    ax.set_xticks(np.arange(len(deltas)) + 0.5, [str(x) for x in deltas], fontsize=6.5)
    ax.set_yticks(np.arange(len(SETTINGS)) + 0.5, [f"{d} {LABEL[t]}" for d, t in SETTINGS], fontsize=6.5)
    ax.set_xlabel(r"F1 tolerance $\delta$ (percentage points)")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    save(fig, out, "fig_delta")


def fig_weights(W, out):
    fig, ax = plt.subplots(figsize=(COL_W, 2.4))
    x = np.arange(len(SETTINGS))
    for off, pol in ((-0.2, "constrained"), (0.2, "unconstrained")):
        for i, (d, t) in enumerate(SETTINGS):
            w = W[(W.dataset == d) & (W.task == t) & (W.policy == pol)].set_index("model").share
            bottom = 0.0
            for m in ORDER:
                v = 100 * float(w.get(m, 0.0))
                if v <= 0:
                    continue
                ax.bar(x[i] + off, v, 0.36, bottom=bottom, color=FAMILY[m], edgecolor="white", lw=0.7, zorder=2)
                if HATCH[m]:
                    ax.bar(x[i] + off, v, 0.36, bottom=bottom, color="none", edgecolor=INK, hatch=HATCH[m], lw=0, zorder=3)
                if v >= 14:
                    ax.text(x[i] + off, bottom + v / 2, m, ha="center", va="center", fontsize=4.9, zorder=4, rotation=90,
                            bbox=dict(boxstyle="round,pad=0.06", fc="white", ec="none", alpha=0.9))
                bottom += v
            ax.text(x[i] + off, 101.5, "C" if pol == "constrained" else "U", ha="center", va="bottom", fontsize=6, color=INK2)
    ax.set_xticks(x, [f"{d}\n{LABEL[t]}" for d, t in SETTINGS], fontsize=5.4)
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))
    ax.set_ylabel("Share of random weightings")
    ax.legend(handles=model_handles(ORDER), ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.27),
              handlelength=1.3, columnspacing=0.7, fontsize=6.3)
    save(fig, out, "fig_weights")


# ---------------------------------------------------------------- appendix
def fig_tradeoff(S, out, delta=0.5):
    M = main_runs(S)
    fig, axes = plt.subplots(2, 3, figsize=(TEXT_W, 3.2))
    for ax, (d, t) in zip(axes.T.flat, SETTINGS):
        g = M[(M.dataset == d) & (M.task == t)]
        best = g.groupby("seed").val_f1.max().mean()
        span = g.val_f1.max() - g.val_f1.min()
        ax.axvspan(best - delta, g.val_f1.max() + 0.04 * span, color=BLUE, alpha=0.12, lw=0)
        ax.axvline(best - delta, color=BLUE, lw=0.8, ls=(0, (3, 2)))
        for m in ORDER:
            r = g[g.model == m]
            ax.scatter(r.val_f1, r.qxai, s=18, color=FAMILY[m], marker=MARKERS[m], edgecolors=INK, linewidths=0.4, zorder=3)
        ax.set_title(f"{d} ({LABEL[t]})")
        ax.xaxis.set_major_locator(mticker.MaxNLocator(4))
        ax.grid(axis="both")
    for ax in axes[-1]:
        ax.set_xlabel("Validation F1 (%)")
    for ax in axes[:, 0]:
        ax.set_ylabel("QXAI")
    h = [Line2D([], [], marker=MARKERS[m], color=FAMILY[m], markeredgecolor=INK, lw=0, ms=5, label=m) for m in ORDER]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=5)
    fig.tight_layout(h_pad=0.9, w_pad=0.8)
    save(fig, out, "fig_tradeoff")


def fig_attr(R, out):
    for d in ["5G-NIDD", "5GC-PFCP", "5GAD"]:
        runs = sorted(glob.glob(os.path.join(R, "raw", f"{d}__binary__clean__mi__s*")))
        if not runs:
            continue
        mats = {}
        for m in ORDER:
            p = os.path.join(runs[0], f"{m}_attributions.npz")
            if os.path.exists(p):
                z = np.load(p, allow_pickle=True)
                mats[m] = pd.Series(np.abs(z["phi"]).mean(0), index=[str(f) for f in z["features"]])
        A = pd.DataFrame(mats)
        A = A / A.sum()
        top = A.mean(axis=1).sort_values(ascending=False).index[:6]
        fig, ax = plt.subplots(figsize=(2.35, 2.2))
        y = np.arange(len(top))
        h = 0.8 / len(A.columns)
        for k, m in enumerate(A.columns):
            yy = y - 0.4 + h * (k + 0.5)
            ax.barh(yy, 100 * A.loc[top, m], height=h * 0.9, color=FAMILY[m], edgecolor="white", lw=0.4)
            if HATCH[m]:
                ax.barh(yy, 100 * A.loc[top, m], height=h * 0.9, color="none", edgecolor=INK, hatch=HATCH[m], lw=0)
        ax.set_yticks(y, list(top), fontsize=6.2)
        ax.invert_yaxis()
        ax.set_xlabel("Share of mean |attribution| (%)")
        ax.set_title(f"{d} (detection)")
        ax.grid(axis="x")
        ax.grid(axis="y", visible=False)
        if d == "5G-NIDD":
            ax.legend(handles=model_handles(list(A.columns)), fontsize=5.8, loc="lower right", handlelength=1.2)
        save(fig, out, f"fig_attr_{d}")


def weight_shares(S, n_draws=2000, delta=0.5, seed=0):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from qxaif import metrics as Mx
    from qxaif.selection import COMPONENTS, choose
    rng = np.random.default_rng(seed)
    M = main_runs(S)
    rows = []
    for d, t in SETTINGS:
        G = M[(M.dataset == d) & (M.task == t)]
        cu, cc, tot = {}, {}, 0
        for _, g in G.groupby("seed"):
            g = g.reset_index(drop=True)
            for _ in range(n_draws // G.seed.nunique()):
                w = rng.dirichlet([1, 1, 1])
                sub = {"faith": dict(zip(["s_del", "s_ins", "s_abl"], rng.dirichlet([1, 1, 1]))),
                       "robust": dict(zip(["s_jac", "s_dist"], rng.dirichlet([1, 1]))),
                       "simple": dict(zip(["s_sparse", "s_gini"], rng.dirichlet([1, 1])))}
                gg = g.assign(_q=g.apply(lambda r: Mx.qxai(Mx.dims(r[COMPONENTS].to_dict(), sub), w), axis=1))
                u, c = choose(gg, "qxai", score="_q"), choose(gg, "constrained", delta, score="_q")
                cu[u] = cu.get(u, 0) + 1
                cc[c] = cc.get(c, 0) + 1
                tot += 1
        for pol, cnt in (("unconstrained", cu), ("constrained", cc)):
            rows += [{"dataset": d, "task": t, "policy": pol, "model": m, "share": v / tot} for m, v in cnt.items()]
    return pd.DataFrame(rows)


def framework_stats(S, R):
    """Numbers shown in the framework figure, read from the results."""
    st = {"seq_f1": float("nan"), "amb": float("nan"), "maxacc": float("nan"), "dup": float("nan")}
    lp = os.path.join(R, "leak_test.csv")
    if os.path.exists(lp):
        L = pd.read_csv(lp)
        r = L[(L.dataset == "5G-NIDD") & (L.task == "binary") & (L.column == "Seq")]
        if len(r):
            st["seq_f1"] = float(r.single_feature_f1.iloc[0])
    mp = os.path.join(R, "run_meta.jsonl")
    if os.path.exists(mp):
        meta = pd.DataFrame([json.loads(x) for x in open(mp)])
        m = meta[(meta.dataset == "5G-NIDD") & (meta.task == "binary") & (meta.regime == "clean") & (meta.screening == "mi")]
        st.update(amb=100 * m.ambiguous_row_share.mean(), maxacc=100 * m.max_achievable_acc.mean(),
                  dup=100 * m.test_rows_duplicated_in_train.mean())
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from qxaif.selection import admissible, choose
    g = main_runs(S)
    g = g[(g.dataset == "5GC-PFCP") & (g.task == "binary")]
    adm, picks = [], []
    for _, gs in g.groupby("seed"):
        gs = gs.reset_index(drop=True)
        adm.append(tuple(sorted(gs[admissible(gs, 0.5)].model)))
        picks.append(choose(gs, "constrained", 0.5))
    a = pd.Series(adm).value_counts().index[0]
    p = pd.Series(picks).value_counts()
    st["adm"] = " and ".join(a) + " qualify"
    st["sel"] = p.index[0]
    st["selfreq"] = f"{p.iloc[0]}/{len(picks)}"
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--config", default="configs/paper.json")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    setup_style()
    S = pd.read_csv(os.path.join(a.results, "summary.csv"))
    global SETTINGS
    present = [(d, t) for d in S.dataset.drop_duplicates() for t in ("binary", "multi")
               if len(S[(S.dataset == d) & (S.task == t)])]
    paper_study = set(present) == set(SETTINGS)
    if not paper_study:
        SETTINGS = present
    cfg = json.load(open(a.config))
    if paper_study:
        nidd = [d for d in cfg["datasets"] if d["name"] == "5G-NIDD"][0]
        fig_framework(a.out, framework_stats(S, a.results))
        if os.path.isdir(os.path.join(a.results, "raw")):
            shortcut = set(nidd.get("shortcut_columns", [])) | set(nidd.get("label_leak_columns", []))
            fig_artefacts(S, a.results, a.out, shortcut)
            fig_attr(a.results, a.out)
    fig_shortcut(S, a.out)
    fig_quality(S, a.out)
    fig_robustness(S, a.out)
    fig_tradeoff(S, a.out)
    fig_delta(S, a.out)
    cache = os.path.join(a.results, "weight_shares.csv")
    W = pd.read_csv(cache) if (paper_study and os.path.exists(cache)) else weight_shares(S)
    if paper_study:
        W.to_csv(cache, index=False)
    fig_weights(W, a.out)
    print("figures written to", a.out)


if __name__ == "__main__":
    main()
