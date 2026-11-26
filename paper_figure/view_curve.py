"""What aggregating patient-group comparisons buys at the level of the network.

The thesis is that a disease's molecular identity is not one thing: it shifts
with the patients you happen to look at. If that is true, then reading a disease
through more patient groups should make the network measurably better — not
just less noisy in the abstract, but better at the one question with a known answer.

So: restrict every (disease, cohort) to k patient groups, rebuild the disease-level
aggregate from only those, and score the result. Sweep k.

  positives    the same disease seen through two independent cohorts, sharing
               no patients. It must score higher than two different diseases.
               Crossing cohorts means crossing batch, platform and population,
               which is exactly the difficulty the thesis is about.
  negatives    two different diseases, same block structure, no shared samples.

Three read-outs at each k:

  discrimination   AUC(positives vs negatives). Rises if patient groups are
                   independent readings of one signal; flat if each patient
                   group carries its own structure that averaging cannot
                   remove.
  anatomy          AUC(different tissue but same organ system vs different
                   system), among negatives. The network was never told kidney
                   and bladder are related.
  technical        R^2 of the aggregate on source match, sample size and gene
                   coverage. Should fall: the more patient groups, the less a
                   pair's score is explained by how its data was produced.

    python view_curve.py --net cond --draws 200
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
os.makedirs(OUT, exist_ok=True)
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import config                                                    # noqa: E402

METHOD = "M3_S3signed"
ONTO = os.path.join(config.TABLES, "tissue_ontology_ancestors.csv")

# The panel of (disease, cohort) entries is FIXED at those carrying at least
# kmax patient groups, and every k in the sweep is run on that same panel.
# Without this the curve is not interpretable: entries drop out as k rises, so
# a rising AUC could just as easily mean "diseases with many patient groups are
# easier to recognise" as "more patient groups help". Holding the panel fixed
# makes k the only thing that changes.


def auc(a, b):
    """P(a > b), ties at 0.5. Both are 1-D."""
    if len(a) < 5 or len(b) < 5:
        return np.nan
    allv = np.concatenate([a, b])
    r = pd.Series(allv).rank().values
    return (r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))


def load(net):
    S = np.load(f"{config.COLLECTRI_OUT}/S_{METHOD}_{net}_core.npy")
    M = pd.read_csv(f"{config.COLLECTRI_OUT}/meta_{net}.csv")
    T = pd.read_csv(config.COHORT_TISSUE).set_index(["disease", "cohort"])
    M["tissue"] = [T.tissue_class.get((d, c), "unknown")
                   for d, c in zip(M.disease, M.cohort)]
    O = pd.read_csv(ONTO).set_index("tissue_class")
    M["system"] = M.tissue.map(O.organ_system).fillna("unassigned")
    return S, M


def build_groups(M, min_units):
    """One group = one (disease, cohort), holding its patient-group networks."""
    G = []
    for (d, c), g in M.groupby(["disease", "cohort"]):
        if len(g) < min_units:
            continue
        G.append(dict(disease=d, cohort=c, idx=g.index.values,
                      tissue=g.tissue.iloc[0],
                      system=g.system.iloc[0], source=g.source.iloc[0],
                      n=float(np.median(g.n)),
                      cov=float(np.median(g.frac_edges_avail))))
    return G


def group_blocked(G, M):
    """Group x group: same disease, or any shared sample anywhere inside."""
    ov = config.sample_overlap(M.nid.values)
    n = len(G)
    B = np.zeros((n, n), dtype=bool)
    for i in range(n):
        for j in range(i + 1, n):
            same = G[i]["disease"] == G[j]["disease"]
            share = ov[np.ix_(G[i]["idx"], G[j]["idx"])].any()
            B[i, j] = B[j, i] = bool(share)
            if same:
                B[i, j] = B[j, i] = B[i, j]        # same-disease handled apart
    return B, ov


def sample_idx(rng, g, k):
    """k patient-group networks drawn from one (disease, cohort)."""
    idx = g["idx"]
    if len(idx) < k:
        return None
    return rng.choice(idx, k, replace=False)


def draw_scores(S, G, blocked, rng, k):
    """One draw: sample k patient groups per (disease, cohort), aggregate every
    pair of entries."""
    picks = [sample_idx(rng, g, k) for g in G]
    ok = np.array([p is not None for p in picks])
    if ok.sum() < 6:
        return None
    gi = np.where(ok)[0]
    U = np.stack([picks[i] for i in gi])                    # (G, k)
    # (G, G, k, k) -> median over the block, matching how edges.py aggregates
    Bk = S[U[:, None, :, None], U[None, :, None, :]]
    A = np.median(Bk.reshape(len(gi), len(gi), -1), axis=2)
    return gi, A


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", choices=["uncond", "cond"], default="cond")
    ap.add_argument("--draws", type=int, default=300)
    ap.add_argument("--kmax", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    KS = [k for k in (1, 2, 3, 4, 6, 8, 12) if k <= args.kmax]

    S, M = load(args.net)
    G = build_groups(M, min_units=args.kmax)
    blocked, _ = group_blocked(G, M)
    dz = np.array([g["disease"] for g in G])
    tis = np.array([g["tissue"] for g in G])
    sysv = np.array([g["system"] for g in G])
    src = np.array([g["source"] for g in G])
    lgn = np.log10([g["n"] for g in G])
    cov = np.array([g["cov"] for g in G])
    print(f"{args.net}: {len(M)} patient groups -> {len(G)} (disease, cohort) "
          f"sets / {len(set(dz))} diseases")
    rng = np.random.default_rng(args.seed)
    rows = []
    per_pair = {}
    for k in KS:
        accs = {"disc": [], "disc_t": [], "anat": [], "r2": []}
        pp = {}
        for _ in range(args.draws):
            r = draw_scores(S, G, blocked, rng, k)
            if r is None:
                continue
            gi, A = r
            n = len(gi)
            iu = np.triu_indices(n, 1)
            a, b = gi[iu[0]], gi[iu[1]]
            v = A[iu]
            blk = blocked[a, b]
            same_d = dz[a] == dz[b]
            pos = same_d & ~blk
            neg = ~same_d & ~blk
            if pos.sum() < 5 or neg.sum() < 20:
                continue
            accs["disc"].append(auc(v[pos], v[neg]))
            # each positive pair's own percentile against the tissue-matched
            # negatives, so the curve can be read pair by pair
            mt0 = neg & (tis[a] == tis[b])
            ref = v[mt0] if mt0.sum() >= 20 else v[neg]
            for q in np.where(pos)[0]:
                key = (dz[a[q]], G[a[q]]["cohort"], G[b[q]]["cohort"])
                pp.setdefault(key, []).append((ref < v[q]).mean())
            mt = neg & (tis[a] == tis[b])
            accs["disc_t"].append(auc(v[pos], v[mt]) if mt.sum() >= 5
                                  else np.nan)
            kn = neg & (sysv[a] != "unassigned") & (sysv[b] != "unassigned")
            s1 = kn & (tis[a] != tis[b]) & (sysv[a] == sysv[b])
            s0 = kn & (sysv[a] != sysv[b])
            accs["anat"].append(auc(v[s1], v[s0]))
            # technical: how much of a pair's score is explained by how the
            # two datasets were produced, rather than by which diseases
            Xn = np.c_[(src[a] == src[b]).astype(float)[neg],
                       np.abs(lgn[a] - lgn[b])[neg],
                       np.abs(cov[a] - cov[b])[neg],
                       np.ones(int(neg.sum()))]
            y = v[neg]
            beta, *_ = np.linalg.lstsq(Xn, y, rcond=None)
            ss = ((y - Xn @ beta) ** 2).sum()
            accs["r2"].append(1 - ss / max(((y - y.mean()) ** 2).sum(), 1e-12))
        if not accs["disc"]:
            continue
        for key, vals in pp.items():
            per_pair.setdefault(key, {})[k] = float(np.mean(vals))
        rows.append(dict(
            k=k, draws=len(accs["disc"]),
            disc=np.nanmean(accs["disc"]), disc_sd=np.nanstd(accs["disc"]),
            disc_tissue=np.nanmean(accs["disc_t"]),
            anatomy=np.nanmean(accs["anat"]),
            anatomy_sd=np.nanstd(accs["anat"]),
            tech_r2=np.nanmean(accs["r2"])))
    R = pd.DataFrame(rows)
    R.to_csv(f"{OUT}/view_curve_{args.net}.csv", index=False)
    print(f"\n  {'k':>3}{'disease AUC':>14}{'tissue-matched':>16}{'anatomy AUC':>14}{'technical R2':>14}")
    for _, r in R.iterrows():
        print(f"  {int(r.k):>3}{r.disc:>9.3f}+-{r.disc_sd:.3f}{r.disc_tissue:>16.3f}"
              f"{r.anatomy:>9.3f}+-{r.anatomy_sd:.3f}{r.tech_r2:>14.4f}")

    P = [dict(disease=key[0], cohort_a=key[1], cohort_b=key[2],
              **{f"k{kk}": vv for kk, vv in sorted(d.items())})
         for key, d in per_pair.items()]
    P = pd.DataFrame(P).sort_values(f"k{KS[-1]}", ascending=False)
    P.to_csv(f"{OUT}/view_curve_pairs_{args.net}.csv", index=False)
    print(f"\nwrote view_curve_{args.net}.csv")


if __name__ == "__main__":
    sys.exit(main())
