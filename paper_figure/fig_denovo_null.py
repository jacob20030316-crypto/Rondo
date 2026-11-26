"""Plot the external checks of the de novo route against their permutation nulls.

  A, B  the fraction of shared targets that the curated table (A) or ReMap
        binding (B) assigns to the same factor, against 10,000 size-matched
        swaps of factor identity (the null of grn.tools.denovo.enrichment)
  C     ReMap enrichment of each regulon's targets absent from CollecTRI
        (observed / expected overlap over the ChEA3 gene universe, the measure
        behind the 1.13-fold median of chipseq_validation.csv), keeping only
        targets that at least k diseases' regulons carry; grey, the same number
        of the same regulon's other targets. Median with bootstrap 95% CI;
        paired one-sided Wilcoxon test

Recomputes the nulls from the retained regulons; takes a few minutes.
Writes paper_figure/output/fig_denovo_null.{pdf,png}.
"""
import collections
import glob
import os
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from grn import paths                                            # noqa: E402
from grn.tools.denovo import enrichment as en                    # noqa: E402

OUT = f"{HERE}/output"
BLUE = "#2a78d6"
INK, INK2, MUTED, GREY = "#0b0b0b", "#52514e", "#8a8985", "#b8b7b3"
N_PERM = 10000
UNIVERSE = 27990      # gene universe of the ChEA3 libraries, as in chipseq_validation

mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5,
                     "text.color": INK, "figure.facecolor": "white",
                     "axes.facecolor": "white", "pdf.fonttype": 42,
                     "svg.fonttype": "none"})


def null_draws(entries, ref, n_perm, seed=0):
    """Observed rate and the full size-matched null, as en.test computes them."""
    rng = np.random.default_rng(seed)
    usable = [(s, t) for s, t in entries if t in ref]
    sizes = {t: len(v) for t, v in ref.items()}
    pool = sorted(ref)
    ps = np.array([sizes[t] for t in pool], dtype=float)
    stand = {}
    for _, t in usable:
        n = sizes[t]
        lo, hi = n * (1 - en.SIZE_BAND), n * (1 + en.SIZE_BAND) / (1 - en.SIZE_BAND)
        idx = np.array([i for i in np.where((ps >= lo) & (ps <= hi))[0] if pool[i] != t])
        if len(idx) < 5:
            order = np.argsort(np.abs(np.log1p(ps) - np.log1p(n)))
            idx = np.array([i for i in order if pool[i] != t][:25])
        stand[t] = idx
    obs = en._rate(usable, ref, [t for _, t in usable])
    null = np.array([en._rate(usable, ref, [pool[rng.choice(stand[t])] for _, t in usable])
                     for _ in range(n_perm)])
    return obs, null


def targets(s):
    return frozenset(x.upper() for x in str(s).split("|") if x)


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(labelsize=6.6, colors=INK2, length=2.2)


def panel_letter(ax, s, x=-0.22):
    ax.text(x, 1.06, s, transform=ax.transAxes, fontsize=9.0,
            fontweight="bold", va="top", ha="left", color=INK)


def p_text(p, n):
    return f"p < {1 / (n + 1):.0e}".replace("e-0", "e-") if p <= 1 / (n + 1) + 1e-12 \
        else f"p = {p:.2g}"


def p_wil(p):
    e = int(np.floor(np.log10(max(p, 1e-300))))
    return f"p = {p / 10 ** e:.1f}e{e}" if e < -3 else f"p = {p:.3f}"


def main():
    os.makedirs(OUT, exist_ok=True)
    col, rem = en.collectri_targets(), en.remap_targets()
    S = en.carried()
    shared = [(targets(st), str(tf).upper()) for tf, st in zip(S.tf, S.shared_targets)]
    shared = [e for e in shared if e[0]]

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5),
                             gridspec_kw=dict(width_ratios=[1, 1, 1.25]))
    fig.subplots_adjust(left=0.07, right=0.99, top=0.88, bottom=0.27, wspace=0.5)
    for ax, (name, ref), letter in zip(axes[:2], (("curated table (CollecTRI)", col),
                                                  ("ChIP binding (ReMap)", rem)), "AB"):
        obs, null = null_draws(shared, ref, N_PERM)
        p = (1 + (null >= obs).sum()) / (1 + N_PERM)
        ax.hist(null, bins=40, color=GREY, edgecolor="white", linewidth=0.3)
        ax.axvline(obs, color=BLUE, lw=1.6)
        ax.set_xlim(0, max(obs * 1.15, null.max() * 1.1))
        ax.annotate(f"observed\n{obs / null.mean():.2f}-fold\n{p_text(p, N_PERM)}",
                    xy=(obs, ax.get_ylim()[1] * 0.97), xytext=(-5, 0),
                    textcoords="offset points", color=INK, fontsize=6.3,
                    va="top", ha="right")
        ax.set_xlabel(f"shared targets supported by\n{name}", fontsize=6.9,
                      linespacing=1.3)
        ax.set_ylabel("permutations" if letter == "A" else "", fontsize=7.0)
        style(ax)
        panel_letter(ax, letter)
        print(f"{letter}: {name} observed {obs:.4f} null mean {null.mean():.4f} "
              f"fold {obs / null.mean():.2f} {p_text(p, N_PERM)}")

    # C: novel interactions by how many diseases carry them, per regulon
    edges = collections.defaultdict(set)
    regulons = []
    for f in sorted(glob.glob(f"{paths.DENOVO_OUT}/*.regulons.tsv")):
        dis = os.path.basename(f).split("__")[0]
        R = pd.read_csv(f, sep="\t")
        for tf, tg in zip(R.tf.str.upper(), R.targets):
            g = sorted(targets(tg) - col.get(tf, frozenset()))
            if tf in rem and g:
                regulons.append((tf, g))
            for x in g:
                edges[(tf, x)].add(dis)

    def fold(genes, tf):
        """Observed over expected overlap with the factor's ReMap set."""
        return sum(x in rem[tf] for x in genes) / (len(genes) * len(rem[tf]) / UNIVERSE)

    def boot_ci(v):
        b = [np.median(rng.choice(v, len(v))) for _ in range(1000)]
        return np.percentile(b, 2.5), np.percentile(b, 97.5)

    rng = np.random.default_rng(0)
    allv = np.array([fold(g, tf) for tf, g in regulons])
    bars = [("all", np.median(allv), *boot_ci(allv), None, None, None, None)]
    print(f"C: all novel targets | {len(allv)} regulons | median fold {np.median(allv):.2f}")
    for k in (2, 3, 4):
        obs, ctl = [], []
        for tf, g in regulons:
            s = [x for x in g if len(edges[(tf, x)]) >= k]
            rest = [x for x in g if len(edges[(tf, x)]) < k]
            if not s or not rest:
                continue
            m = min(len(s), len(rest))
            obs.append(fold(s, tf))
            ctl.append(np.median([fold(rng.choice(rest, m, replace=False), tf)
                                  for _ in range(20)]))
        obs, ctl = np.array(obs), np.array(ctl)
        p = stats.wilcoxon(obs, ctl, alternative="greater").pvalue
        bars.append((f"≥{k}", np.median(obs), *boot_ci(obs), np.median(ctl),
                     *boot_ci(ctl), p))
        print(f"C: ≥{k} diseases | {len(obs)} regulons | shared median "
              f"{np.median(obs):.2f} | same-size non-shared median "
              f"{np.median(ctl):.2f} | paired Wilcoxon {p_wil(p)}")

    ax = axes[2]
    w = 0.36
    for i, (lab, m, lo, hi, mc, loc, hic, p) in enumerate(bars):
        xo = i if mc is None else i - w / 2
        ax.bar(xo, m, width=w, color=BLUE, edgecolor="white", linewidth=0.5)
        ax.errorbar(xo, m, yerr=[[m - lo], [hi - m]], fmt="none", ecolor=INK2,
                    elinewidth=0.8, capsize=2)
        if mc is not None:
            ax.bar(i + w / 2, mc, width=w, color=GREY, edgecolor="white",
                   linewidth=0.5)
            ax.errorbar(i + w / 2, mc, yerr=[[mc - loc], [hic - mc]], fmt="none",
                        ecolor=INK2, elinewidth=0.8, capsize=2)
            ax.text(i + w / 2, max(mc, 0) + 0.12, f"{mc:.1f}", ha="center",
                    va="bottom", fontsize=5.6, color=INK2)
            ax.text(i, hi + 0.35, p_wil(p), ha="center", va="bottom",
                    fontsize=5.6, color=INK2)
    ax.axhline(1, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    ax.set_xticks(range(len(bars)))
    ax.set_xticklabels(["all\nnovel", "≥2", "≥3", "≥4"])
    ax.set_xlabel("diseases whose regulons carry the interaction",
                  fontsize=6.9)
    ax.set_ylabel("ReMap enrichment\n(median fold per regulon)", fontsize=7.0,
                  linespacing=1.3)
    ax.set_ylim(0, max(b[3] for b in bars) * 1.3)
    ax.legend([plt.Rectangle((0, 0), 1, 1, fc=BLUE), plt.Rectangle((0, 0), 1, 1, fc=GREY)],
              ["shared targets", "other targets, same regulon"], loc="upper left",
              frameon=False, fontsize=5.8, handlelength=1.0, borderaxespad=0.1)
    style(ax)
    panel_letter(ax, "C", -0.3)

    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}/fig_denovo_null.{ext}", dpi=400, facecolor="white",
                    bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT}/fig_denovo_null.pdf + .png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
