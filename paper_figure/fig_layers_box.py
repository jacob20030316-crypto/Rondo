"""Plot regulator-ranking agreement pair by pair, observed against permuted labels.

Box-plot companion to fig_layers panel A. Reads the retained curve-control table;
plotting does not rerun the validation. One-sided Mann-Whitney tests compare
the two arms at each aggregation level; a paired Wilcoxon test compares each
pair's rise from one to sixteen combinations between the arms.
Writes paper_figure/output/fig_layers_box.{pdf,png}, and each panel alone as
fig_layers_box_levels (A) and fig_layers_rise (B).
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
INK, INK2, MUTED, GREY = "#0b0b0b", "#52514e", "#8a8985", "#b8b7b3"
SPLIT = "group-disjoint"
KS = [1, 2, 4, 8, 16]

mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5,
                     "text.color": INK, "figure.facecolor": "white",
                     "axes.facecolor": "white", "pdf.fonttype": 42,
                     "svg.fonttype": "none"})


def arms():
    R = pd.read_csv(f"{ROOT}/paper_figure/data/curve_controls_cond.csv")
    R = R[R.split == SPLIT]
    W = {arm: R[R.arm == arm].pivot_table(index="pair", columns="k",
                                          values="agreement").dropna()
         for arm in ("observed", "shuffled")}
    common = W["observed"].index.intersection(W["shuffled"].index)
    return W["observed"].loc[common], W["shuffled"].loc[common]


def p_text(p):
    if p < 1e-300:
        return "p < 1e-300"
    e = int(np.floor(np.log10(p)))
    return f"p = {p / 10 ** e:.1f}e{e}" if e < -3 else f"p = {p:.3f}"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(labelsize=6.6, colors=INK2, length=2.2)


def box(ax, data, pos, color):
    b = ax.boxplot(data, positions=pos, widths=0.32, patch_artist=True,
                   showfliers=False, medianprops=dict(color=INK, lw=1.1),
                   whiskerprops=dict(color=INK2, lw=0.8),
                   capprops=dict(color=INK2, lw=0.8),
                   boxprops=dict(lw=0.8, edgecolor=INK2))
    for patch in b["boxes"]:
        patch.set_facecolor(color)
        patch.set_alpha(0.85)


def panel_letter(ax, s):
    return ax.text(-0.17, 1.045, s, transform=ax.transAxes, fontsize=9.0,
            fontweight="bold", va="top", ha="left", color=INK)


def main():
    os.makedirs(OUT, exist_ok=True)
    obs, per = arms()
    n = len(obs)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.75, 2.7),
                                 gridspec_kw=dict(width_ratios=[2.4, 1]))
    fig.subplots_adjust(left=0.085, right=0.995, top=0.9, bottom=0.165,
                        wspace=0.3)

    x = np.arange(len(KS))
    box(a1, [obs[k] for k in KS], x - 0.19, BLUE)
    box(a1, [per[k] for k in KS], x + 0.19, GREY)
    top = max(np.percentile(obs[k], 75) + 1.5 * (np.percentile(obs[k], 75)
              - np.percentile(obs[k], 25)) for k in KS)
    for i, k in enumerate(KS):
        p = stats.mannwhitneyu(obs[k], per[k], alternative="greater").pvalue
        print(f"k={k:>2}: observed {obs[k].median():.3f} | permuted "
              f"{per[k].median():.3f} | Mann-Whitney {p_text(p)}")
        a1.text(i, top + 0.02, p_text(p), ha="center", va="bottom",
                fontsize=6.0, color=INK2)
    a1.set_xticks(x)
    a1.set_xticklabels(KS)
    a1.set_xlabel("patient-group combinations used", fontsize=7.2)
    a1.set_ylabel("agreement between two halves\non the leading regulators",
                  fontsize=7.2, linespacing=1.3)
    a1.set_ylim(0, top + 0.09)
    a1.legend([plt.Rectangle((0, 0), 1, 1, fc=BLUE, ec=INK2, lw=0.8),
               plt.Rectangle((0, 0), 1, 1, fc=GREY, ec=INK2, lw=0.8)],
              ["observed", "disease labels permuted"], loc="upper left",
              bbox_to_anchor=(0, 1.13), ncol=2, frameon=False, fontsize=6.9,
              handlelength=1.2, borderaxespad=0.1)
    style(a1)
    letters = [panel_letter(a1, "A")]

    d_obs, d_per = obs[16] - obs[1], per[16] - per[1]
    p = stats.wilcoxon(d_obs, d_per, alternative="greater").pvalue
    print(f"rise 1->16: observed {d_obs.median():+.3f} | permuted "
          f"{d_per.median():+.3f} | paired Wilcoxon {p_text(p)} | {n} pairs")
    a2.axhline(0, color=MUTED, lw=0.8, ls=(0, (4, 3)), zorder=1)
    box(a2, [d_obs], [0], BLUE)
    box(a2, [d_per], [0.6], GREY)
    hi = max(np.percentile(d, 75) + 1.5 * (np.percentile(d, 75) - np.percentile(d, 25))
             for d in (d_obs, d_per))
    a2.plot([0, 0, 0.6, 0.6], [hi + 0.015, hi + 0.03, hi + 0.03, hi + 0.015],
            color=INK2, lw=0.8)
    a2.text(0.3, hi + 0.04, p_text(p), ha="center", va="bottom", fontsize=6.4,
            color=INK2)
    a2.set_xticks([0, 0.6])
    a2.set_xticklabels(["observed", "permuted"])
    a2.set_xlim(-0.4, 1.0)
    a2.set_ylim(None, hi + 0.1)
    a2.set_ylabel("change in agreement,\n1 to 16 combinations", fontsize=7.2,
                  linespacing=1.3)
    style(a2)
    letters.append(panel_letter(a2, "B"))

    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}/fig_layers_box.{ext}", dpi=400, facecolor="white",
                    bbox_inches="tight")
    # each panel on its own, without its letter: B in the main text, A in the supplement
    for t in letters:
        t.set_visible(False)
    for ext in ("pdf", "png"):
        for name, ax in (("fig_layers_box_levels", a1), ("fig_layers_rise", a2)):
            ext_box = ax.get_tightbbox(fig.canvas.get_renderer()).expanded(1.02, 1.04)
            fig.savefig(f"{OUT}/{name}.{ext}", dpi=400, facecolor="white",
                        bbox_inches=ext_box.transformed(fig.dpi_scale_trans.inverted()))
    plt.close(fig)
    print(f"wrote {OUT}/fig_layers_box, fig_layers_box_levels, fig_layers_rise .pdf + .png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
