"""Supplementary figures for R2.

random_split   Why the halves are formed from disjoint patient groups.
    This is the same measurement as Figure 2A with the combinations split at
    random instead, which leaves the same patient groups on both sides. Both
    arms then rise, including the permuted one whose disease groupings are
    arbitrary — the whole of that rise is patient reuse. The separation between
    the arms is the same in both figures (+0.169 at sixteen combinations), so
    patient reuse inflates the levels without contributing to the difference,
    and only the strict split makes that visible. Drawing the strict panel here
    as well would repeat Figure 2A, so it is not.

pairwise_rise   The curve pair by pair rather than as a median, which a median
    could hide if it were a mixture of pairs that improve and pairs that do not.
"""
import os
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = f"{HERE}/output"
BLUE, ORANGE, INK, INK2, MUTED = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#8a8985"
KS = [1, 2, 4, 8, 16]
mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5,
                     "text.color": INK, "figure.facecolor": "white",
                     "axes.facecolor": "white", "pdf.fonttype": 42})


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(labelsize=6.6, colors=INK2, length=2.2)


def random_split():
    R = pd.read_csv(f"{ROOT}/paper_figure/data/curve_controls_cond.csv")

    def ser(arm, split):
        W = (R[(R.arm == arm) & (R.split == split)]
             .pivot_table(index="pair", columns="k", values="agreement").dropna())
        return [W[k].median() for k in KS], len(W)

    fig, axx = plt.subplots(figsize=(3.5, 2.7))
    fig.subplots_adjust(left=0.165, right=0.975, top=0.90, bottom=0.175)
    for a, split, title, letter in ((axx, "random",
                                     "halves split at random", ""),):
        o, n_o = ser("observed", split)
        s, _ = ser("shuffled", split)
        a.plot(KS, o, color=BLUE, lw=1.6, marker="o", ms=3.8, mfc="white",
               mew=1.2, zorder=3, label="observed")
        a.plot(KS, s, color=MUTED, lw=1.3, marker="s", ms=3.0, mfc="white",
               mew=1.0, ls=(0, (4, 2)), zorder=2,
               label="disease labels permuted")
        a.fill_between(KS, s, o, color=BLUE, alpha=0.10, lw=0)
        a.annotate("", xy=(16, o[-1]), xytext=(16, s[-1]),
                   arrowprops=dict(arrowstyle="<->", lw=0.7, color=INK2))
        a.text(14.2, (o[-1] + s[-1]) / 2, f"{o[-1] - s[-1]:+.3f}", ha="right",
               va="center", fontsize=6.4, color=INK2)
        a.set_xscale("log", base=2)
        a.set_xticks(KS); a.set_xticklabels(KS)
        a.set_xlim(0.9, 19); a.set_ylim(0.10, 0.68)
        a.set_xlabel("patient-group combinations used", fontsize=7.0)
        a.set_title(f"{title}   ({n_o} pairs)", loc="left", fontsize=7.0,
                    color=INK2, pad=3)
        style(a)
    axx.set_ylabel("agreement between two halves", fontsize=7.0)
    axx.legend(loc="upper left", frameon=False, fontsize=6.5,
               handlelength=1.6, borderaxespad=0.1, labelspacing=0.3)
    return fig


def pairwise_rise():
    R = pd.read_csv(f"{ROOT}/paper_figure/data/curve_controls_cond.csv")
    W = (R[(R.arm == "observed") & (R.split == "group-disjoint")]
         .pivot_table(index="pair", columns="k", values="agreement").dropna())
    fig, ax = plt.subplots(figsize=(3.0, 2.7))
    fig.subplots_adjust(left=0.19, right=0.97, top=0.96, bottom=0.175)
    lo, hi = 0.05, 0.75
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=0.7, ls=(0, (4, 3)), zorder=1)
    d = (W[16] - W[1])
    up = d > 0
    ax.scatter(W[1][~up], W[16][~up], s=2.6, facecolors=BLUE,
               edgecolors="none", alpha=0.28, zorder=2)
    ax.scatter(W[1][up], W[16][up], s=2.6, facecolors=ORANGE,
               edgecolors="none", alpha=0.28, zorder=3)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("1 combination", fontsize=7.0)
    ax.set_ylabel("16 combinations", fontsize=7.0)
    style(ax)
    return fig


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, fn in (("random_split", random_split),
                     ("pairwise_rise", pairwise_rise)):
        f = fn()
        for ext in ("pdf", "png"):
            f.savefig(f"{OUT}/{name}.{ext}", dpi=400, facecolor="white",
                      bbox_inches="tight")
        plt.close(f)
        print(f"wrote {OUT}/{name}.pdf")
    return 0


if __name__ == "__main__":
    sys.exit(main())
