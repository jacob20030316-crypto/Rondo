"""Plot the aggregation curve under changed selection parameters.

Each panel reruns curve_controls.py with one parameter moved from the value
used in the paper: the number of leading regulators compared between halves
(top-K, 100) or the background percentile a factor must reach to count as
supported (90th). Median agreement over pairs available at every level;
observed against permuted disease labels. The paired Wilcoxon test compares
each pair's rise from one to sixteen combinations between the two arms.
Writes paper_figure/output/fig_robustness.{pdf,png}.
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
BLUE = "#2a78d6"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#8a8985"
KS = [1, 2, 4, 8, 16]
RUNS = [("top-50", "paper_figure/data/curve_controls_top50_cond.csv"),
        ("top-100 (paper)", "paper_figure/data/curve_controls_cond.csv"),
        ("top-200", "paper_figure/data/curve_controls_top200_cond.csv"),
        ("80th percentile", "paper_figure/data/curve_controls_pctl80_cond.csv"),
        ("95th percentile", "paper_figure/data/curve_controls_pctl95_cond.csv")]

mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5,
                     "text.color": INK, "figure.facecolor": "white",
                     "axes.facecolor": "white", "pdf.fonttype": 42,
                     "svg.fonttype": "none"})


def p_text(p):
    e = int(np.floor(np.log10(max(p, 1e-300))))
    return f"p = {p / 10 ** e:.1f}e{e}" if e < -3 else f"p = {p:.3f}"


def main():
    os.makedirs(OUT, exist_ok=True)
    fig, axes = plt.subplots(1, len(RUNS), figsize=(7.4, 2.1), sharey=False)
    fig.subplots_adjust(left=0.07, right=0.995, top=0.8, bottom=0.2, wspace=0.38)
    for ax, (lab, fn) in zip(axes, RUNS):
        R = pd.read_csv(f"{ROOT}/{fn}")
        R = R[R.split == "group-disjoint"]
        W = {a: R[R.arm == a].pivot_table(index="pair", columns="k",
                                          values="agreement").dropna()
             for a in ("observed", "shuffled")}
        c = W["observed"].index.intersection(W["shuffled"].index)
        o, s = W["observed"].loc[c], W["shuffled"].loc[c]
        mo, ms = [o[k].median() for k in KS], [s[k].median() for k in KS]
        p = stats.wilcoxon(o[16] - o[1], s[16] - s[1], alternative="greater").pvalue
        ax.plot(KS, mo, color=BLUE, lw=1.5, marker="o", ms=3.2, mfc="white",
                mew=1.0, label="observed")
        ax.plot(KS, ms, color=MUTED, lw=1.2, marker="s", ms=2.8, mfc="white",
                mew=0.9, ls=(0, (4, 2)), label="labels permuted")
        ax.fill_between(KS, ms, mo, color=BLUE, alpha=0.10, lw=0)
        ax.set_xscale("log", base=2)
        ax.set_xticks(KS); ax.set_xticklabels(KS); ax.minorticks_off()
        ax.set_title(lab, fontsize=7.0, color=INK, pad=12)
        ax.text(0.5, 1.02, f"rise vs permuted: {p_text(p)}", transform=ax.transAxes,
                ha="center", va="bottom", fontsize=5.6, color=INK2)
        lo, hi = min(ms + mo), max(ms + mo)
        ax.set_ylim(lo - 0.15 * (hi - lo), hi + 0.15 * (hi - lo))
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(MUTED)
        ax.tick_params(labelsize=6.0, colors=INK2, length=2.0)
        print(f"{lab:<16} n={len(c)} observed " + " ".join(f"{v:.3f}" for v in mo)
              + " | permuted " + " ".join(f"{v:.3f}" for v in ms)
              + f" | rise obs {np.median(o[16] - o[1]):+.3f} perm "
              f"{np.median(s[16] - s[1]):+.3f} {p_text(p)}")
    axes[0].set_ylabel("agreement between halves", fontsize=7.0)
    fig.supxlabel("patient-group combinations used", fontsize=7.0, y=0.0)
    axes[0].legend(loc="upper left", frameon=False, fontsize=5.8, handlelength=1.5,
                   borderaxespad=0.1)
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}/fig_robustness.{ext}", dpi=400, facecolor="white",
                    bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT}/fig_robustness.pdf + .png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
