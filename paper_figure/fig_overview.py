"""Supplementary Table S1 (the diseases and their traits) and the figure of the reported disease pairs."""
import collections
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.path import Path
from matplotlib.patches import PathPatch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "output")
os.makedirs(OUT, exist_ok=True)

groups = pd.read_csv(f"{ROOT}/Data/intermediate/groups.csv")
null = pd.read_csv(f"{ROOT}/Data/intermediate/permutation_test.csv")

TIS = {"head_neck": "head and neck", "uterus_endometrium": "endometrium",
       "soft_tissue": "connective tissue", "esophagus": "oesophagus",
       "vessel": "blood vessel", "colorectal": "colon and rectum"}

sig = null[null.q_joint < 0.05].copy()
sig["a"] = [p.split("||")[0] for p in sig.pair]
sig["b"] = [p.split("||")[1] for p in sig.pair]

deg = collections.Counter()
for a, b in zip(sig.a, sig.b):
    deg[a] += 1
    deg[b] += 1

# ---------------------------------------------------------------- per disease
rows = []
for d, g in groups.groupby("disease"):
    traits = sorted(set(g.trait))
    lead = [t for t in ("age", "sex") if t in traits]
    rows.append(dict(
        disease=d, groups=len(g),
        traits=", ".join(lead + [t for t in traits if t not in lead]),
        tissue=", ".join(TIS.get(x, x.replace("_", " ")) for x in sorted(set(g.tissue))),
        pairs=deg.get(d, 0)))
D = pd.DataFrame(rows).set_index("disease")

PRETTY = {
    "Acute_Myeloid_Leukemia": "Acute myeloid leukaemia",
    "Adrenocortical_Cancer": "Adrenocortical carcinoma",
    "Alzheimers_Disease": "Alzheimer's disease",
    "Autism_spectrum_disorder_(ASD)": "Autism spectrum disorder",
    "Chronic_obstructive_pulmonary_disease_(COPD)":
        "Chronic obstructive pulmonary disease",
    "Crohns_Disease": "Crohn's disease",
    "Esophageal_Cancer": "Oesophageal cancer",
    "Huntingtons_Disease": "Huntington's disease",
    "Irritable_bowel_syndrome_(IBS)": "Irritable bowel syndrome",
    "Kidney_Chromophobe": "Chromophobe renal cell carcinoma",
    "Kidney_Clear_Cell_Carcinoma": "Clear cell renal cell carcinoma",
    "Kidney_Papillary_Cell_Carcinoma": "Papillary renal cell carcinoma",
    "Large_B-cell_Lymphoma": "Large B-cell lymphoma",
    "Lower_Grade_Glioma": "Lower-grade glioma",
    "Glioma": "Glioma",
    "Endometrial_Cancer": "Endometrial cancer",
    "Obstructive_sleep_apnea": "Obstructive sleep apnoea",
    "Ocular_Melanomas": "Ocular melanoma",
    "Parkinsons_Disease": "Parkinson's disease",
    "Pheochromocytoma_and_Paraganglioma": "Phaeochromocytoma and paraganglioma",
    "Post-Traumatic_Stress_Disorder": "Post-traumatic stress disorder",
    "Sjögrens_Syndrome": "Sj\u00f6gren's syndrome",
    "Stomach_Cancer": "Gastric cancer",
    "COVID-19": "COVID-19",
}

# shorter forms, used on the ring only
SHORT = {"Chronic obstructive pulmonary disease": "COPD",
         "Lower-grade glioma and glioblastoma": "Glioma and glioblastoma",
         "Uterine corpus endometrial carcinoma": "Endometrial carcinoma",
         "Phaeochromocytoma and paraganglioma": "Phaeochromocytoma/paragang."}


def name(d):
    if d in PRETTY:
        return PRETTY[d]
    s = d.replace("_", " ").lower()
    return s[0].upper() + s[1:]


# --------------------------------------------------------------- Figure S2
N = D[D.pairs > 0].sort_values("pairs", ascending=False)
n = len(N)

# The ring order is chosen so the chords fall evenly rather than piling into
# one arc: the diseases are taken in order of how many pairs they enter and
# dealt around the circle with a stride coprime to n, which separates the
# heavily connected ones instead of letting them sit next to each other.
stride = max(2, round(n / 1.6180339887))
while np.gcd(stride, n) != 1:
    stride += 1
slot = {}
for i, d in enumerate(N.index):
    slot[d] = (i * stride) % n

R = 1.0
ang = {d: np.pi / 2 - 2 * np.pi * k / n for d, k in slot.items()}
pos = {d: (R * np.cos(t), R * np.sin(t)) for d, t in ang.items()}
nodes = list(N.index)

fig, ax = plt.subplots(figsize=(9.2, 9.2))
ax.set_aspect("equal")
ax.axis("off")

w = -np.log10(sig.q_joint.values)
lw = 0.25 + 1.45 * (w - w.min()) / (w.max() - w.min())

for (a_, b_, q, l) in zip(sig.a, sig.b, w, lw):
    ctrl = (np.array(pos[a_]) + np.array(pos[b_])) / 2 * 0.42
    f = (q - w.min()) / (w.max() - w.min())
    p = PathPatch(Path([pos[a_], tuple(ctrl), pos[b_]],
                       [Path.MOVETO, Path.CURVE3, Path.CURVE3]),
                  fc="none", ec="#3d4650", lw=l, alpha=0.15 + 0.40 * f,
                  zorder=1)
    ax.add_patch(p)

for d in nodes:
    x, y = pos[d]
    ax.scatter([x], [y], s=16 + 5.0 * D.pairs[d], c="#37506e",
               edgecolors="white", linewidths=0.7, zorder=3)

for d in nodes:
    t = ang[d]
    x, y = (R + 0.055) * np.cos(t), (R + 0.055) * np.sin(t)
    rot = np.rad2deg(t)
    ha = "left"
    if 90 < rot % 360 < 270:
        rot += 180
        ha = "right"
    ax.text(x, y, SHORT.get(name(d), name(d)), rotation=rot, ha=ha,
            va="center", rotation_mode="anchor", fontsize=8.4, color="#1a1a1a")

ax.set_xlim(-1.95, 1.95)
ax.set_ylim(-1.95, 1.95)
fig.subplots_adjust(0.005, 0.005, 0.995, 0.995)
fig.savefig(f"{OUT}/figS2.pdf")
fig.savefig(f"{OUT}/figS2.png", dpi=220)
print(f"figS2  {n} nodes  {len(sig)} edges  stride {stride}")

# ---------------------------------------------------------------- Table S1
esc = lambda s: (s.replace("&", r"\&").replace("_", r"\_")
                 .replace("%", r"\%").replace("\u00f6", r"\"o{}"))
HEAD = (r"Disease & Patient & Traits & Tissue sampled & Reported\\" "\n"
        r"& groups & & & pairs\\")
CAP = (r"\caption{Diseases included in the conditional network, ordered by the "
       r"number of reported pairs each enters. Shown for every disease are the "
       r"number of patient groups, the clinical traits that define them, the "
       r"material sampled, and the number of reported pairs. A dash in the last "
       r"column marks a disease that entered the network but no reported "
       r"pair.}\label{tab:diseases}\\")
L = ["% generated -- do not edit by hand",
     r"\begin{longtable}{@{}p{3.6cm} r p{6.6cm} p{2.6cm} r@{}}",
     CAP, r"\toprule", HEAD, r"\midrule", r"\endfirsthead",
     r"\multicolumn{5}{@{}l}{\itshape Table \thetable\ (continued)}\\[2pt]",
     r"\toprule", HEAD, r"\midrule", r"\endhead", r"\bottomrule", r"\endfoot"]
T = D.copy()
T["key"] = T.index.map(name)
T = T.sort_values(["pairs", "key"], ascending=[False, True])
for d, r in T.iterrows():
    L.append(f"{esc(name(d))} & {r.groups} & {esc(r.traits)} & {esc(r.tissue)} & "
             f"{r.pairs if r.pairs else '--'}\\\\")
L += [r"\end{longtable}"]
open(f"{OUT}/tableS1.tex", "w").write("\n".join(L) + "\n")
print(f"tableS1  {len(T)} diseases  {int(T.groups.sum())} groups")
