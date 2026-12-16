#!/usr/bin/env python3
"""Figures of the conference version (Springer LNCS, 12.2 cm text width).

fig_overview.tex    Fig. 1, TikZ, compiled with the paper (static file in results/figures_lncs/)
fig_shortcut.pdf    Fig. 2, F1 with (orange) vs. without (blue) capture artefacts
fig_robustness.pdf  Fig. 3, top-5 overlap under noise, estimator repeat and exact TreeSHAP
fig_selection.pdf   Fig. 4, constrained choice vs. tolerance and weight sensitivity

    python make_figures_lncs.py --results results --out figures_lncs

Same data and encodings as make_figures.py (tree models orange, neural networks
blue, hatching within a family); sizes and fonts are set for the LNCS text block.
"""
from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

import make_figures as B  # noqa: E402
from make_figures import (FAMILY, HATCH, INK, LABEL, ORDER, GRID, bar, main_runs,  # noqa: E402
                          model_handles, save)

W_IN = 4.8           # LNCS text width (12.2 cm)
FS = 7.0


def style():
    B.setup_style()
    plt.rcParams.update({"font.size": FS, "axes.titlesize": FS, "axes.labelsize": FS, "xtick.labelsize": 6.5,
                         "ytick.labelsize": 6.5, "legend.fontsize": 6.5})


def fig_shortcut(S, out):
    """F1 with (orange) vs. without (blue) capture artefacts."""
    M = S[S.screening == "mi"]
    fig, axes = plt.subplots(2, 3, figsize=(W_IN, 2.85))
    for ax, (d, t) in zip(axes.T.flat, B.SETTINGS):
        f = M[(M.dataset == d) & (M.task == t) & (M.regime == "full")]
        c = M[(M.dataset == d) & (M.task == t) & (M.regime == "clean")]
        vals = []
        for k, m in enumerate(ORDER):
            a = f[f.model == m].test_f1.mean()
            b = c[(c.model == m) & c.seed.isin(set(f.seed))].test_f1.mean()
            vals.append((k, a, b))
        lo = min(min(a, b) for _, a, b in vals)
        hi = max(max(a, b) for _, a, b in vals)
        span = max(hi - lo, 0.3)
        for k, a, b in vals:
            ax.plot([k, k], [b, a], color="#d0d0d0", lw=5, solid_capstyle="butt", zorder=1)
            ax.scatter([k], [a], s=24, color=B.ORANGE, edgecolor=INK, linewidths=0.5, zorder=3)
            ax.scatter([k], [b], s=24, color=B.BLUE, edgecolor=INK, linewidths=0.5, zorder=3)
            dlt = b - a
            lab = "0.0" if abs(dlt) < 0.05 else f"{dlt:+.1f}".replace("-", "\u2212")
            if abs(dlt) > 0.3 * span:      # long bar: label on the bar
                ax.text(k, (a + b) / 2, lab, ha="center", va="center", fontsize=5.3, fontweight="bold", zorder=4,
                        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none"))
            else:                          # short bar: label beside it
                ax.text(k + 0.16, (a + b) / 2, lab, ha="left", va="center", fontsize=5.3, fontweight="bold", zorder=4)
        ax.set_xticks(range(len(ORDER)), ORDER, fontsize=5.8)
        ax.set_xlim(-0.5, len(ORDER) - 0.1)
        ax.set_ylim(lo - 0.1 * span, hi + 0.12 * span)
        ax.set_title(f"{d} {LABEL[t]}", fontsize=6.5, pad=3)
        ax.grid(axis="x", color=GRID, lw=0.4, ls="-")
        ax.spines[["top", "right"]].set_visible(True)
        ax.tick_params(axis="y", labelsize=5.8, pad=1)
        ax.tick_params(axis="x", pad=1.5)
        ax.yaxis.set_major_locator(mticker.MaxNLocator(4))
    for ax in axes[:, 0]:
        ax.set_ylabel("Test F1 (%)", fontsize=6.5)
    h = [Line2D([], [], marker="o", lw=0, color=B.ORANGE, markeredgecolor=INK, markeredgewidth=0.5, ms=4.8,
                label="conventional features"),
         Line2D([], [], marker="o", lw=0, color=B.BLUE, markeredgecolor=INK, markeredgewidth=0.5, ms=4.8,
                label="capture artefacts removed")]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 1.045), ncol=2, fontsize=6.3)
    fig.tight_layout(w_pad=0.6, h_pad=0.6)
    save(fig, out, "fig_shortcut")


def fig_robustness(S, out, EC=None, sigma=0.01):
    """J5 under 1% noise (bars), estimator repeat (black tick) and exact TreeSHAP (diamond)."""
    M = main_runs(S)
    fig, ax = plt.subplots(figsize=(W_IN, 1.85))
    w = 0.155
    for gi, (d, t) in enumerate(B.SETTINGS):
        for k, m in enumerate(ORDER):
            r = M[(M.dataset == d) & (M.task == t) & (M.model == m)]
            x = gi + (k - 2) * w
            bar(ax, x, r[f"jac_{sigma}"].mean(), m, w * 0.92, r[f"jac_{sigma}"].std())
            ax.plot([x - w * 0.44, x + w * 0.44], [r.jac_rep.mean()] * 2, color=INK, lw=1.3, zorder=5,
                    solid_capstyle="butt")
            if EC is not None:
                e = EC[(EC.dataset == d) & (EC.task == t) & (EC.model == m) & (EC.config == "exact_B8")]
                if len(e):
                    ax.scatter([x], [e.jac_noise.mean()], marker="D", s=11, color="white", edgecolor="#B0261E",
                               linewidths=0.9, zorder=6)
    ax.set_xticks(range(len(B.SETTINGS)), [f"{d}\n{LABEL[t]}" for d, t in B.SETTINGS], fontsize=6.2)
    ax.set_xlim(-0.5, len(B.SETTINGS) - 0.5)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Top-5 overlap $J_5$", fontsize=6.8)
    ax.yaxis.set_major_locator(mticker.FixedLocator([0, 0.25, 0.5, 0.75, 1.0]))
    h = model_handles(ORDER) + [Line2D([], [], color=INK, lw=1.3, label="estimator repeat")]
    if EC is not None:
        h.append(Line2D([], [], marker="D", lw=0, color="white", markeredgecolor="#B0261E", ms=4, label="exact TreeSHAP"))
    ax.legend(handles=h, ncol=len(h), loc="upper center", bbox_to_anchor=(0.5, 1.2), handlelength=1.2,
              columnspacing=0.8, fontsize=6.0)
    save(fig, out, "fig_robustness")


def fig_selection(S, W, out, deltas=(0, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20)):
    """(a) selected model vs. tolerance; (b) share of random weightings per model."""
    M = main_runs(S)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(W_IN, 1.95), gridspec_kw=dict(width_ratios=[1.25, 1]))
    for i, (d, t) in enumerate(B.SETTINGS):
        g = M[(M.dataset == d) & (M.task == t)]
        for j, dl in enumerate(deltas):
            picks = []
            for _, gs in g.groupby("seed"):
                ok = gs[gs.val_f1 >= gs.val_f1.max() - dl - 1e-9]
                picks.append(ok.loc[ok.qxai.idxmax(), "model"])
            m = pd.Series(picks).value_counts().index[0]
            a1.add_patch(Rectangle((j + 0.04, i + 0.06), 0.92, 0.88, fc=FAMILY[m], ec="white", lw=0.4, zorder=2))
            if HATCH[m]:
                a1.add_patch(Rectangle((j + 0.04, i + 0.06), 0.92, 0.88, fc="none", ec=INK, hatch=HATCH[m], lw=0, zorder=3))
            a1.text(j + 0.5, i + 0.5, m, ha="center", va="center", fontsize=4.6, fontweight="semibold", zorder=4,
                    bbox=dict(boxstyle="round,pad=0.05", fc="white", ec="none", alpha=0.9))
    k = list(deltas).index(0.5)
    a1.add_patch(Rectangle((k, 0), 1, len(B.SETTINGS), fill=False, ec=INK, lw=1.1, zorder=5))
    a1.set_xlim(0, len(deltas)), a1.set_ylim(len(B.SETTINGS), 0)
    a1.set_xticks(np.arange(len(deltas)) + 0.5, [str(x) for x in deltas], fontsize=5.6)
    a1.set_yticks(np.arange(len(B.SETTINGS)) + 0.5, [f"{d} {'det.' if t == 'binary' else 'type'}" for d, t in B.SETTINGS],
                  fontsize=5.8)
    a1.set_xlabel(r"F1 tolerance $\delta$ (points)", fontsize=6.5)
    a1.set_title("(a) constrained choice vs. tolerance", fontsize=6.6)
    a1.grid(False), a1.tick_params(length=0)
    for s in a1.spines.values():
        s.set_visible(False)
    x = np.arange(len(B.SETTINGS))
    for off, pol in ((-0.2, "constrained"), (0.2, "unconstrained")):
        for i, (d, t) in enumerate(B.SETTINGS):
            w = W[(W.dataset == d) & (W.task == t) & (W.policy == pol)].set_index("model").share
            bottom = 0.0
            for m in ORDER:
                v = 100 * float(w.get(m, 0.0))
                if v <= 0:
                    continue
                a2.bar(x[i] + off, v, 0.36, bottom=bottom, color=FAMILY[m], edgecolor="white", lw=0.5, zorder=2)
                if HATCH[m]:
                    a2.bar(x[i] + off, v, 0.36, bottom=bottom, color="none", edgecolor=INK, hatch=HATCH[m], lw=0, zorder=3)
                bottom += v
            a2.text(x[i] + off, 101.5, "C" if pol == "constrained" else "Q", ha="center", va="bottom", fontsize=5.2,
                    color="#555555")
    a2.set_xticks(x, [f"{ {'5G-NIDD': 'NIDD', '5GC-PFCP': 'PFCP', '5GAD': '5GAD'}[d]}\n{'det.' if t == 'binary' else 'type'}" for d, t in B.SETTINGS], fontsize=5.3)
    a2.set_ylim(0, 110), a2.set_yticks([0, 50, 100])
    a2.yaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))
    a2.tick_params(axis="y", labelsize=5.6)
    a2.set_title("(b) share of random weightings", fontsize=6.6)
    fig.legend(handles=model_handles(ORDER), ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.07),
               handlelength=1.2, columnspacing=0.8, fontsize=6.0)
    fig.tight_layout(w_pad=1.0)
    save(fig, out, "fig_selection")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="figures_lncs")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    style()
    S = pd.read_csv(os.path.join(a.results, "summary.csv"))
    ec = os.path.join(a.results, "estimator_check.csv")
    EC = pd.read_csv(ec) if os.path.exists(ec) else None
    fig_shortcut(S, a.out)
    fig_robustness(S, a.out, EC)
    W = pd.read_csv(os.path.join(a.results, "weight_shares.csv"))
    fig_selection(S, W, a.out)
    print("figures written to", a.out)


if __name__ == "__main__":
    main()
