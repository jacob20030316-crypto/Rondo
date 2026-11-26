"""Supplementary --- the aggregation curve carried to thirty-two combinations.

Figure 1A stops at sixteen because a half of thirty-two combinations requires a
disease pair with at least sixty-four, and only 431 pairs have that many. Those
pairs are not a subset of the 718 in the main figure so much as a different
population: pairs with many combinations draw on more patient strata and are
correspondingly less consistent, which is why the orange line sits below the
blue one at the same number of combinations. Both are given as the ratio of the
observed arm to the permuted one, so that unity denotes a read-out
indistinguishable from permuted disease labels. Neither has turned over.

    python supp_extended.py
"""
import os
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = f"{HERE}/output"
BLUE, ORANGE, INK, INK2, MUTED = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#8a8985"
SPLIT = "group-disjoint"
mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5,
                     "text.color": INK, "figure.facecolor": "white",
                     "axes.facecolor": "white", "pdf.fonttype": 42})


def ratio(fn, ks):
    R = pd.read_csv(f"{ROOT}/paper_figure/data/{fn}")
    out = {}
    for arm in ("observed", "shuffled"):
        W = (R[(R.arm == arm) & (R.split == SPLIT)]
             .pivot_table(index="pair", columns="k", values="agreement").dropna())
        out[arm] = ([W[k].median() for k in ks], len(W))
    o, n = out["observed"]
    s, _ = out["shuffled"]
    return [a / b for a, b in zip(o, s)], n


def main():
    os.makedirs(OUT, exist_ok=True)
    k1, k2 = [1, 2, 4, 8, 16], [1, 2, 4, 8, 16, 32]
    r1, n1 = ratio("curve_controls_cond.csv", k1)
    r2, n2 = ratio("curve_controls_k32_cond.csv", k2)

    fig, ax = plt.subplots(figsize=(3.35, 2.6))
    fig.subplots_adjust(left=0.185, right=0.985, top=0.975, bottom=0.175)
    ax.axhline(1.0, color=MUTED, lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax.text(1.05, 1.03, "indistinguishable from permuted labels", fontsize=6.1,
            color=MUTED, va="bottom")
    ax.plot(k1, r1, color=BLUE, lw=1.6, marker="o", ms=3.8, mfc="white",
            mew=1.2, zorder=3)
    ax.plot(k2, r2, color=ORANGE, lw=1.4, marker="s", ms=3.2, mfc="white",
            mew=1.1, zorder=2)
    ax.text(15, r1[-1] + 0.07, f"{n1} pairs\nwith 32 combinations or more",
            color=BLUE, fontsize=6.2, ha="right", va="bottom", linespacing=1.3)
    ax.text(36, 1.40, f"{n2} pairs\nwith 64 or more", color=ORANGE,
            fontsize=6.2, ha="right", va="center", linespacing=1.3)
    ax.set_xscale("log", base=2)
    ax.set_xticks(k2); ax.set_xticklabels(k2)
    ax.set_xlim(0.9, 40); ax.set_ylim(0.95, 2.35)
    ax.set_xlabel("patient-group combinations used", fontsize=7.0)
    ax.set_ylabel("agreement relative to\npermuted disease labels", fontsize=7.0,
                  linespacing=1.3)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(MUTED)
    ax.tick_params(labelsize=6.6, colors=INK2, length=2.2)

    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}/extended_aggregation.{ext}", dpi=400,
                    facecolor="white", bbox_inches="tight")
    print(f"{n1} pairs to 16: " + " ".join(f"{v:.2f}" for v in r1))
    print(f"{n2} pairs to 32: " + " ".join(f"{v:.2f}" for v in r2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
