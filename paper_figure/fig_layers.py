"""Plot regulator-ranking reproducibility and disease-identity discrimination.

Reads the retained analysis tables; plotting does not rerun the validation.
Writes paper_figure/output/fig_layers.{pdf,png}.
"""
import os
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = f"{HERE}/output"
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#8a8985"
SPLIT = "group-disjoint"

mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5,
                     "text.color": INK, "figure.facecolor": "white",
                     "axes.facecolor": "white", "pdf.fonttype": 42,
                     "svg.fonttype": "none"})


def arms(fn, ks):
    R = pd.read_csv(f"{ROOT}/paper_figure/data/{fn}")
    d = {}
    for arm in ("observed", "shuffled"):
        W = (R[(R.arm == arm) & (R.split == SPLIT)]
             .pivot_table(index="pair", columns="k", values="agreement")
             .dropna())
        d[arm] = ([W[k].median() for k in ks], len(W))
    return d


def style(ax, ticks):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(labelsize=6.6, colors=INK2, length=2.2)
    ax.set_xlabel("patient-group combinations used", fontsize=7.2)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks)
    ax.set_xticklabels(ticks)
    ax.minorticks_off()
    ax.set_xlim(0.9, 19)


def panel_letter(ax, s):
    ax.text(-0.3, 1.045, s, transform=ax.transAxes, fontsize=9.0,
            fontweight="bold", va="top", ha="left", color=INK)


def main():
    os.makedirs(OUT, exist_ok=True)
    ks = [1, 2, 4, 8, 16]
    A = arms("curve_controls_cond.csv", ks)
    obs, n = A["observed"]
    per, _ = A["shuffled"]

    E = pd.read_csv(f"{ROOT}/paper_figure/data/view_curve_cond.csv")
    E = E.sort_values("k")

    fig, (a1, a3, a2) = plt.subplots(1, 3, figsize=(7.2, 2.62),
                                     gridspec_kw=dict(width_ratios=[1.25, 0.8, 1.1]))
    fig.subplots_adjust(left=0.075, right=0.995, top=0.9, bottom=0.165,
                        wspace=0.5)

    a1.plot(ks, obs, color=BLUE, lw=1.7, marker="o", ms=4.0, mfc="white",
            mew=1.2, zorder=3, label="observed")
    a1.plot(ks, per, color=MUTED, lw=1.4, marker="s", ms=3.2, mfc="white",
            mew=1.0, ls=(0, (4, 2)), zorder=2, label="disease labels permuted")
    a1.fill_between(ks, per, obs, color=BLUE, alpha=0.10, lw=0)
    a1.set_ylim(0.10, 0.40)
    a1.set_ylabel("agreement between two halves\non the leading regulators",
                  fontsize=7.2, linespacing=1.3)
    a1.legend(loc="upper left", frameon=False, fontsize=6.9, handlelength=1.6,
              borderaxespad=0.1, labelspacing=0.3)
    style(a1, ks)
    panel_letter(a1, "A")

    # B: each pair's rise from one to sixteen combinations, observed vs permuted
    R = pd.read_csv(f"{ROOT}/paper_figure/data/curve_controls_cond.csv")
    R = R[R.split == SPLIT]
    W = {arm: R[R.arm == arm].pivot_table(index="pair", columns="k",
                                          values="agreement").dropna()
         for arm in ("observed", "shuffled")}
    c = W["observed"].index.intersection(W["shuffled"].index)
    d_obs = (W["observed"][16] - W["observed"][1]).loc[c]
    d_per = (W["shuffled"][16] - W["shuffled"][1]).loc[c]
    p = stats.wilcoxon(d_obs, d_per, alternative="greater").pvalue
    a3.axhline(0, color=MUTED, lw=0.8, ls=(0, (4, 3)), zorder=1)
    b = a3.boxplot([d_obs, d_per], positions=[0, 0.7], widths=0.42,
                   patch_artist=True, showfliers=False,
                   medianprops=dict(color=INK, lw=1.1),
                   whiskerprops=dict(color=INK2, lw=0.8),
                   capprops=dict(color=INK2, lw=0.8),
                   boxprops=dict(lw=0.8, edgecolor=INK2))
    for patch, col in zip(b["boxes"], (BLUE, "#b8b7b3")):
        patch.set_facecolor(col)
        patch.set_alpha(0.85)
    hi = max(np.percentile(d, 75) + 1.5 * (np.percentile(d, 75) - np.percentile(d, 25))
             for d in (d_obs, d_per))
    a3.plot([0, 0, 0.7, 0.7], [hi + 0.015, hi + 0.03, hi + 0.03, hi + 0.015],
            color=INK2, lw=0.8)
    e = int(np.floor(np.log10(p)))
    a3.text(0.35, hi + 0.04, f"p = {p / 10 ** e:.1f}e{e}", ha="center",
            va="bottom", fontsize=6.4, color=INK2)
    a3.set_xticks([0, 0.7])
    a3.set_xticklabels(["observed", "permuted"])
    a3.set_xlim(-0.45, 1.15)
    a3.set_ylim(None, hi + 0.1)
    a3.set_ylabel("change in agreement,\n1 to 16 combinations", fontsize=7.2,
                  linespacing=1.3)
    for sp in ("top", "right"):
        a3.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        a3.spines[sp].set_color(MUTED)
    a3.tick_params(labelsize=6.6, colors=INK2, length=2.2)
    panel_letter(a3, "B")

    a2.axhline(0.5, color=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=1)
    a2.text(1.05, 0.518, "no discrimination", fontsize=6.6, color=MUTED,
            va="bottom")
    a2.plot(E.k.values ** 2, E.disc, color=ORANGE, lw=1.7, marker="o", ms=4.0,
            mfc="white", mew=1.2, zorder=3)
    a2.set_ylim(0.45, 1.0)
    a2.set_ylabel("discrimination of related from\nunrelated diseases (AUC)",
                  fontsize=7.2, linespacing=1.3)
    style(a2, [1, 4, 9, 16])
    panel_letter(a2, "C")

    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}/fig_layers.{ext}", dpi=400, facecolor="white",
                    bbox_inches="tight")
    plt.close(fig)

    print(f"A: {n} pairs | observed " + " ".join(f"{v:.3f}" for v in obs))
    print(f"A: {n} pairs | permuted " + " ".join(f"{v:.3f}" for v in per))
    print(f"B: rise observed {d_obs.median():+.3f} permuted {d_per.median():+.3f} "
          f"paired Wilcoxon p={p:.2g} ({len(c)} pairs)")
    print("C: AUC " + " ".join(f"{v:.3f}" for v in E.disc))
    print(f"wrote {OUT}/fig_layers.pdf + .png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
