"""R4 figure --- what two independently inferred networks turn out to share.

Cervical and head and neck carcinoma each had a regulatory network inferred
directly from expression, with no curated catalogue consulted. Thirteen factors
survive the comparison, and the figure shows the genes their two regulons hold
in common. Only the genes shared by at least two factors are drawn, since a
gene belonging to one factor alone says nothing about how the factors relate;
the count beside each factor gives how many such genes it carries.

Positions are fixed rather than found by a spring layout. The factors are
placed on a circle in the order of the modules the readings name, and each gene
sits at the centroid of the factors that share it, so a gene bridging two
modules lands between them and the interferon core, the immediate early module
and the separate cellular compartments fall out of the arithmetic.

    python fig_denovo.py
"""
import json
import os
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = f"{ROOT}/paper_figure/data/agent_input.jsonl"
OUT = f"{HERE}/output"
PAIR = "Cervical_Cancer||Head_and_Neck_Cancer"

BLUE, ORANGE, GREEN, INK, INK2, MUTED = ("#2a78d6", "#eb6834", "#1a9970",
                                         "#0b0b0b", "#52514e", "#8a8985")
# factors in module order, so that neighbours on the circle belong together
ORDER = [("STAT1", BLUE), ("STAT2", BLUE), ("IRF7", BLUE), ("IRF1", ORANGE),
         ("SPI1", GREEN), ("IKZF1", GREEN), ("GATA1", GREEN),
         ("FOS", MUTED), ("FOSB", MUTED), ("JUNB", MUTED),
         ("YY1", INK2), ("TAF1", INK2), ("HOXA10", INK2)]

mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.5, "text.color": INK,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "pdf.fonttype": 42, "svg.fonttype": "none",
})


def main():
    os.makedirs(OUT, exist_ok=True)
    rec = [r for r in map(json.loads, open(SRC)) if r["pair_id"] == PAIR][0]
    T = {f["symbol"]: set(f["shared_targets"]) for f in rec["factors"]}
    names = [n for n, _ in ORDER if n in T]
    col = dict(ORDER)

    a = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, len(names) + 1)[:-1]
    P = {n: np.array([np.cos(t), np.sin(t)]) for n, t in zip(names, a)}

    # genes carried by the same set of factors are one object, not many
    groups = {}
    for g in sorted(set().union(*T.values())):
        own = tuple(n for n in names if g in T[n])
        if len(own) >= 2:
            groups.setdefault(own, []).append(g)

    def place(own):
        return np.mean([P[n] for n in own], axis=0) * 0.55

    items = sorted(groups.items(), key=lambda kv: -len(kv[1]))
    pos = {own: place(own) for own, _ in items}
    # push blocks apart, and off the factor discs, until nothing collides
    for _ in range(600):
        moved = False
        ks = list(pos)
        for i in range(len(ks)):
            for j in range(i + 1, len(ks)):
                d = pos[ks[i]] - pos[ks[j]]
                r = np.hypot(*d)
                need = 0.125 * (np.sqrt(len(groups[ks[i]])) +
                                np.sqrt(len(groups[ks[j]])))
                if r < need:
                    u = d / (r + 1e-9) * (need - r) / 2
                    pos[ks[i]] = pos[ks[i]] + u
                    pos[ks[j]] = pos[ks[j]] - u
                    moved = True
            for n in names:                      # factor discs are fixed
                d = pos[ks[i]] - P[n]
                r = np.hypot(*d)
                need = 0.16 + 0.055 * np.sqrt(len(groups[ks[i]]))
                if r < need:
                    pos[ks[i]] = pos[ks[i]] + d / (r + 1e-9) * (need - r)
                    moved = True
        if not moved:
            break

    fig, ax = plt.subplots(figsize=(6.6, 5.0))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)

    for own, gs in items:
        c = pos[own]
        cross = len({col[n] for n in own}) > 1
        for n in own:
            ax.plot([P[n][0], c[0]], [P[n][1], c[1]], lw=0.5,
                    color=INK if cross else col[own[0]],
                    alpha=0.5 if cross else 0.3, zorder=1)
        txt = "\n".join(", ".join(gs[i:i + 3]) for i in range(0, len(gs), 3))
        ax.text(c[0], c[1], txt, fontsize=5.1, ha="center", va="center",
                color=INK if cross else INK2, linespacing=1.25, zorder=3,
                fontweight="bold" if cross else "normal",
                bbox=dict(boxstyle="round,pad=0.22", fc="white",
                          ec=INK if cross else MUTED, lw=0.5, alpha=0.95))

    for n in names:
        x, y = P[n]
        ax.scatter([x], [y], s=190, facecolors=col[n], edgecolors="white",
                   lw=1.2, zorder=4)
        own_only = len(T[n]) - sum(n in own for own in groups for _ in
                                   [0] if n in own)
        solo = len(T[n]) - sum(len(gs) for own, gs in groups.items()
                               if n in own)
        r = 1.16
        ha = "center" if abs(x) < 0.35 else ("left" if x > 0 else "right")
        ax.text(x * r, y * r + 0.035, f"{n}", fontsize=7.4, ha=ha,
                va="bottom", color=col[n], zorder=5)
        ax.text(x * r, y * r - 0.035, f"+{solo}", fontsize=5.6, ha=ha,
                va="top", color=MUTED, zorder=5)

    ax.text(0, -1.44, "Cervical carcinoma and head and neck carcinoma",
            fontsize=8.2, ha="center", va="center", color=INK)
    ax.set_xlim(-1.72, 1.72)
    ax.set_ylim(-1.52, 1.30)
    ax.set_aspect("equal")
    ax.axis("off")
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}/fig_denovo.{ext}", dpi=400, facecolor="white",
                    bbox_inches="tight")
    print(f"wrote {OUT}/fig_denovo.pdf")
    print(f"  {len(groups)} shared-gene groups, "
          f"{sum(1 for own in groups if len({col[n] for n in own}) > 1)} span modules")
    return 0


if __name__ == "__main__":
    sys.exit(main())
