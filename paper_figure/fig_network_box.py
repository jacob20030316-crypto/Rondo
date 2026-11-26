"""Plot what node similarity recovers without being told: anatomy and disease identity.

Distributions behind the two network-level numbers in the text. Reads the
retained similarity matrix; plotting does not rebuild the network.

  A  cross-disease patient-group pairs by anatomical relation: same tissue,
     different tissue in the same UBERON organ system, different systems
     (taxonomy.py reports the AUC of the last two tiers)
  B  the same disease in two cohorts that share no samples, against two
     different diseases, at the level of single patient-group pairs

One-sided Mann-Whitney tests; AUC = U / (n1 n2).
Writes paper_figure/output/fig_network_box.{pdf,png}.
"""
import os
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import config                                                    # noqa: E402

OUT = f"{HERE}/output"
METHOD = "M3_S3signed"
ONTO = os.path.join(config.TABLES, "tissue_ontology_ancestors.csv")
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, MUTED, GREY = "#0b0b0b", "#52514e", "#8a8985", "#b8b7b3"

mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5,
                     "text.color": INK, "figure.facecolor": "white",
                     "axes.facecolor": "white", "pdf.fonttype": 42,
                     "svg.fonttype": "none"})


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


def boxes(ax, data, colors):
    b = ax.boxplot(data, positions=range(len(data)), widths=0.5,
                   patch_artist=True, showfliers=False,
                   medianprops=dict(color=INK, lw=1.1),
                   whiskerprops=dict(color=INK2, lw=0.8),
                   capprops=dict(color=INK2, lw=0.8),
                   boxprops=dict(lw=0.8, edgecolor=INK2))
    for patch, c in zip(b["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.85)
    return max(np.percentile(d, 75) + 1.5 * (np.percentile(d, 75) - np.percentile(d, 25))
               for d in data)


def bracket(ax, x0, x1, y, text, h=0.012):
    ax.plot([x0, x0, x1, x1], [y, y + h, y + h, y], color=INK2, lw=0.8)
    ax.text((x0 + x1) / 2, y + h * 1.4, text, ha="center", va="bottom",
            fontsize=6.2, color=INK2)


def mwu(a, b):
    u = mannwhitneyu(a, b, alternative="greater")
    return u.statistic / (len(a) * len(b)), u.pvalue


def panel_letter(ax, s, x=-0.2):
    ax.text(x, 1.06, s, transform=ax.transAxes, fontsize=9.0,
            fontweight="bold", va="top", ha="left", color=INK)


def main():
    os.makedirs(OUT, exist_ok=True)
    S = np.load(f"{config.COLLECTRI_OUT}/S_{METHOD}_cond_core.npy")
    M = pd.read_csv(f"{config.COLLECTRI_OUT}/meta_cond.csv")
    T = pd.read_csv(config.COHORT_TISSUE).set_index(["disease", "cohort"])
    M["tissue"] = [T.tissue_class.get((d, c), "unknown")
                   for d, c in zip(M.disease, M.cohort)]
    O = pd.read_csv(ONTO).set_index("tissue_class")
    M["system"] = M.tissue.map(O.organ_system).fillna("unassigned")

    ov = config.sample_overlap(M.nid.values)
    iu = np.triu_indices(len(M), k=1)
    v = S[iu].astype(float)
    dz, co, tis, sysv = (M.disease.values, M.cohort.values, M.tissue.values,
                         M.system.values)
    a, b = iu
    indep = ~ov[iu]
    cross = (dz[a] != dz[b]) & indep
    known = (sysv[a] != "unassigned") & (sysv[b] != "unassigned")
    same_t = tis[a] == tis[b]
    same_s = sysv[a] == sysv[b]

    t1 = v[cross & known & same_t]
    t2 = v[cross & known & ~same_t & same_s]
    t3 = v[cross & known & ~same_s]
    pos = v[(dz[a] == dz[b]) & (co[a] != co[b]) & indep]
    neg = v[cross]
    neg_t = v[cross & same_t]

    fig = plt.figure(figsize=(6.2, 2.75))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.32,
                          left=0.075, right=0.97, top=0.9, bottom=0.27)
    a1, a2 = (fig.add_subplot(gs[0, i]) for i in range(2))

    # A ------------------------------------------------------------------
    hi = boxes(a1, [t1, t2, t3], [BLUE, ORANGE, GREY])
    auc23, p23 = mwu(t2, t3)
    bracket(a1, 1, 2, hi + 0.01, f"AUC {auc23:.3f}, {p_text(p23)}")
    a1.set_xticks(range(3))
    a1.set_xticklabels(["same\ntissue", "other tissue,\nsame system",
                        "other\nsystem"], fontsize=6.0)
    a1.set_ylabel("network similarity\n(cross-disease group pairs)",
                  fontsize=7.2, linespacing=1.3)
    a1.set_ylim(None, hi + 0.07)
    style(a1)
    panel_letter(a1, "A", -0.32)
    print(f"A: same tissue n={len(t1)} med {np.median(t1):+.4f} | "
          f"diff tissue same system n={len(t2)} med {np.median(t2):+.4f} | "
          f"diff system n={len(t3)} med {np.median(t3):+.4f} | "
          f"tier2>tier3 AUC {auc23:.3f} {p_text(p23)}")

    # B ------------------------------------------------------------------
    hi = boxes(a2, [pos, neg_t, neg], [BLUE, GREY, GREY])
    auc_all, p_all = mwu(pos, neg)
    auc_t, p_t = mwu(pos, neg_t)
    bracket(a2, 0, 2, hi + 0.24, f"AUC {auc_all:.3f}, {p_text(p_all)}", h=0.03)
    bracket(a2, 0, 1, hi + 0.04, f"AUC {auc_t:.3f}, {p_text(p_t)}", h=0.03)
    a2.set_xticks(range(3))
    a2.set_xticklabels(["same disease,\nother cohort", "other disease,\nsame tissue",
                        "other\ndisease"], fontsize=6.0)
    a2.set_ylim(None, hi + 0.42)
    a2.set_ylabel("network similarity\n(patient-group pairs)", fontsize=7.2,
                  linespacing=1.3)
    style(a2)
    panel_letter(a2, "B", -0.32)
    print(f"B: same disease other cohort n={len(pos)} med {np.median(pos):+.4f} | "
          f"other disease same tissue n={len(neg_t)} med {np.median(neg_t):+.4f} | "
          f"other disease n={len(neg)} med {np.median(neg):+.4f} | "
          f"vs all AUC {auc_all:.3f} {p_text(p_all)} | vs tissue-matched "
          f"AUC {auc_t:.3f} {p_text(p_t)}")

    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}/fig_network_box.{ext}", dpi=400, facecolor="white",
                    bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT}/fig_network_box.pdf + .png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
