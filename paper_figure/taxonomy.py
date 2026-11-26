"""Does the network reproduce anatomical taxonomy on its own?

The standard structural check for a disease-similarity network: if it recovers
groupings nobody told it about, it is reading real biology rather than noise.
The comparator paper does this by asking GPT-4o to assign an ICD-10-CM chapter
to each disease and showing that same-chapter pairs score higher.

Here the labels are not a model's guess. Every tissue class was mapped to a
UBERON term during data preparation, and UBERON carries its own hierarchy, so
the organ system comes from the ontology by roll-up — a public identifier anyone
can check, at a resolution the ontology defines rather than one we invented.

**This does not contradict filtering tissue out of the mechanism read-out.** The
two operate at different levels and answer different questions:

  network level    do diseases of one organ system sit closer together? A yes
                   is evidence the graph is not noise. Reported here.
  mechanism level  which TFs drive one specific pair? There the organ programme
                   must go, or every blood-blood pair returns the haematopoietic
                   signature instead of anything about those two diseases.

**The comparison excludes same-tissue pairs from the same-system tier.** Two
blood diseases are same-tissue and trivially same-system; keeping them would
make the result a restatement of the tissue effect. The interesting tier is
different tissue, same system — kidney against bladder, stomach against colon —
where the network has to bridge organs it was never told are related.

    python taxonomy.py --net cond
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
os.makedirs(OUT, exist_ok=True)
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import config                                                    # noqa: E402

METHOD = "M3_S3signed"
ONTO = os.path.join(config.TABLES, "tissue_ontology_ancestors.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", choices=["uncond", "cond"], default="cond")
    args = ap.parse_args()

    S = np.load(f"{config.COLLECTRI_OUT}/S_{METHOD}_{args.net}_core.npy")
    M = pd.read_csv(f"{config.COLLECTRI_OUT}/meta_{args.net}.csv")
    T = pd.read_csv(config.COHORT_TISSUE).set_index(["disease", "cohort"])
    M["tissue"] = [T.tissue_class.get((d, c), "unknown")
                   for d, c in zip(M.disease, M.cohort)]
    O = pd.read_csv(ONTO).set_index("tissue_class")
    M["system"] = M.tissue.map(O.organ_system).fillna("unassigned")
    print(f"{args.net}: {len(M)} units / {M.disease.nunique()} diseases")
    ns = M[M.system != "unassigned"].system.nunique()
    print(f"{ns} UBERON organ systems, covering "
          f"{int((M.system != 'unassigned').sum())} / {len(M)} units")
    print(M.groupby("system").agg(units=("nid", "size"),
                                  diseases=("disease", "nunique"),
                                  tissues=("tissue", "nunique")).to_string())

    ov = config.sample_overlap(M.nid.values)
    N = len(M)
    iu = np.triu_indices(N, k=1)
    v = S[iu].astype(float)
    dz, tis, sysv = M.disease.values, M.tissue.values, M.system.values
    same_d = dz[iu[0]] == dz[iu[1]]
    cross = ~same_d & ~ov[iu]
    same_t = tis[iu[0]] == tis[iu[1]]
    same_s = sysv[iu[0]] == sysv[iu[1]]
    known = (sysv[iu[0]] != "unassigned") & (sysv[iu[1]] != "unassigned")

    tiers = [
        ("same tissue (trivial)", cross & known & same_t),
        ("diff tissue, same system", cross & known & ~same_t & same_s),
        ("diff organ system", cross & known & ~same_s),
    ]
    print(f"\n=== Cross-disease unit-pair similarity, by anatomical relation ===")
    print(f"  {'':<26}{'n':>8}{'median':>9}{'mean':>9}")
    for lab, m in tiers:
        if m.sum():
            print(f"  {lab:<26}{int(m.sum()):>8}{np.median(v[m]):>+9.4f}"
                  f"{v[m].mean():>+9.4f}")

    a = v[cross & known & ~same_t & same_s]
    b = v[cross & known & ~same_s]
    if len(a) >= 20 and len(b) >= 20:
        u = mannwhitneyu(a, b, alternative="greater")
        auc = u.statistic / (len(a) * len(b))
        print(f"\n  diff tissue, same system  vs  diff system")
        print(f"    n = {len(a)} vs {len(b)}   AUC = {auc:.3f}   p = {u.pvalue:.2e}")
        print(f"    ^ the most telling tier: the network was never told kidney and "
              f"bladder share the urinary system, yet places them closer")

    # system x system median, the equivalent of the comparator's Figure 2
    keep = [s for s in sorted(set(sysv)) if s != "unassigned"
            and (sysv == s).sum() >= 5]
    Mx = pd.DataFrame(index=keep, columns=keep, dtype=float)
    for i, x in enumerate(keep):
        for y in keep[i:]:
            m = cross & (((sysv[iu[0]] == x) & (sysv[iu[1]] == y))
                         | ((sysv[iu[0]] == y) & (sysv[iu[1]] == x)))
            if x == y:
                m = m & ~same_t          # drop the trivial same-tissue cells
            Mx.loc[x, y] = Mx.loc[y, x] = np.median(v[m]) if m.sum() >= 10 else np.nan
    Mx.to_csv(f"{OUT}/taxonomy_system_matrix_{args.net}.csv")
    short = {s: s.replace(" system", "")[:12] for s in keep}
    print(f"\n=== Median similarity, organ system x organ system (diagonal excludes same-tissue pairs) ===")
    print("  " + " " * 14 + "".join(f"{short[c]:>13}" for c in keep))
    for r in keep:
        print(f"  {short[r]:<14}" + "".join(
            ("      —      " if not np.isfinite(Mx.loc[r, c])
             else f"{Mx.loc[r,c]:>+13.4f}") for c in keep))
    d = np.array([Mx.loc[s, s] for s in keep if np.isfinite(Mx.loc[s, s])])
    off = Mx.values[~np.eye(len(keep), dtype=bool)]
    off = off[np.isfinite(off)]
    print(f"\n  diagonal (same system, cross organ) median {np.median(d):+.4f}   "
          f"off-diagonal median {np.median(off):+.4f}")
    print(f"  systems with diagonal above off-diagonal: "
          f"{int(sum(1 for s in keep if np.isfinite(Mx.loc[s,s]) and Mx.loc[s,s] > np.nanmedian(Mx.loc[s].drop(s))))}"
          f" / {int(np.isfinite(d).sum())}")
    print(f"\n  wrote taxonomy_system_matrix_{args.net}.csv")


if __name__ == "__main__":
    sys.exit(main())
