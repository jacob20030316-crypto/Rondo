"""The aggregation curve and the two controls it needs before it can carry a claim.

Split-half agreement of the top-100 regulators rises as more patient-group
combinations are aggregated. Two objections apply to that comparison, and this
script answers both by running the same sweep under two changes, separately
and together.

**Control A --- patients are reused across halves.** A disease pair's
combinations are a product of two sets of patient groups, so one group appears
in many combinations, and splitting the combinations at random puts the same
group, hence the same patients, on both sides. Any agreement so measured is
partly agreement of a group with itself. The group-disjoint split partitions
each disease's groups first and forms the two halves from disjoint group sets,
so the two answers share no patient-group unit.

**Control B --- aggregation stabilises any ranking.** Split-half agreement of a
noisy ranking rises with the number of observations averaged whether or not the
ranking means anything, so a rising curve is not by itself evidence. The
shuffled arm permutes disease labels within source x tissue strata, exactly as
the edge calibration does, and runs the identical sweep. The gap between the
observed and shuffled curves, not the height of the observed one, is what the
claim rests on.

    python curve_controls.py --net cond --draws 50 --shuffles 3
"""
import argparse
import importlib.util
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

from grn.tools.scaffold import mechanism as mech                 # noqa: E402

KS = [1, 2, 4, 8, 16]
TOPK = 100
MIN_COMBINATIONS = 32
MAX_COMBINATIONS = 96
BG_N = 3000
ALIAS_SAFE = True


def rank_top(Cf, sup, cols, topk):
    """The read-out's own order: recurrence first, median cosine breaking ties."""
    o = np.lexsort((np.median(Cf[:, cols], axis=1), sup[:, cols].mean(axis=1)))
    return set(o[-topk:])


def agree_random(Cf, sup, k, rng, draws, ga, gb):
    n = Cf.shape[1]
    if n < 2 * k:
        return np.nan
    out = []
    for _ in range(draws):
        s = rng.permutation(n)
        out.append(len(rank_top(Cf, sup, s[:k], TOPK) &
                       rank_top(Cf, sup, s[k:2 * k], TOPK)) / TOPK)
    return float(np.mean(out))


def agree_group_disjoint(Cf, sup, k, rng, draws, ga, gb):
    """Halves drawn from disjoint patient groups on both sides.

    Each disease's groups are split in two; half one uses combinations whose
    both members come from the first part, half two from the second. The two
    halves therefore share no patient-group unit.
    """
    ua, ub = np.unique(ga), np.unique(gb)
    if len(ua) < 2 or len(ub) < 2:
        return np.nan
    out = []
    for _ in range(draws):
        pa, pb = rng.permutation(ua), rng.permutation(ub)
        a1, a2 = pa[:len(ua) // 2], pa[len(ua) // 2:]
        b1, b2 = pb[:len(ub) // 2], pb[len(ub) // 2:]
        m1 = np.where(np.isin(ga, a1) & np.isin(gb, b1))[0]
        m2 = np.where(np.isin(ga, a2) & np.isin(gb, b2))[0]
        if len(m1) < k or len(m2) < k:
            continue
        c1 = rng.choice(m1, k, replace=False)
        c2 = rng.choice(m2, k, replace=False)
        out.append(len(rank_top(Cf, sup, c1, TOPK) &
                       rank_top(Cf, sup, c2, TOPK)) / TOPK)
    return float(np.mean(out)) if len(out) >= max(5, draws // 10) else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", choices=["uncond", "cond"], default="cond")
    ap.add_argument("--draws", type=int, default=50)
    ap.add_argument("--shuffles", type=int, default=3)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--ks", default="1,2,4,8,16")
    ap.add_argument("--min-combinations", type=int, default=MIN_COMBINATIONS)
    ap.add_argument("--max-combinations", type=int, default=MAX_COMBINATIONS)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    ks = [int(x) for x in args.ks.split(",")]

    _W, M, _E, tfs, _cols, Z, _tg = mech.build(args.net)
    keep = np.array([i for i, z in enumerate(Z) if z is not None])
    Zk = [Z[i] for i in keep]
    print(f"{args.net}: {len(M)} units / {len(keep)} TFs", flush=True)

    ov = config.sample_overlap(M.nid.values)
    dz = M.disease.values
    tis = M.tissue_class.values
    src = (M.source.astype(str) + "|" + M.tissue_class.astype(str)).values
    rng = np.random.default_rng(args.seed)
    alias = mech.same_patient_diseases(M, ov) if ALIAS_SAFE else set()

    bi, bj = mech.sample_pairs(M, ov, np.random.default_rng(0), 5000)
    bg_global = mech.tf_cos(Z, bi, bj)[keep]
    hi_cache = {}

    def hi_for(ta, tb):
        tkey = "|".join(sorted((ta, tb)))
        if tkey not in hi_cache:
            p, q = mech.sample_pairs(M, ov, np.random.default_rng(1), BG_N,
                                     tissue_pair=tkey)
            bg = mech.tf_cos(Z, p, q)[keep] if len(p) >= 200 else bg_global
            hi_cache[tkey] = np.nanpercentile(bg, mech.HIGH_PCTL, axis=1)
        return hi_cache[tkey]

    def build_pairs(labels, cap_rng):
        by = {d: np.where(labels == d)[0] for d in pd.unique(labels)}
        ds = sorted(by)
        out = []
        for x in range(len(ds)):
            for y in range(x + 1, len(ds)):
                nm = f"{ds[x]}||{ds[y]}"
                if nm in alias:
                    continue
                ia, ib = by[ds[x]], by[ds[y]]
                aa, bb = np.meshgrid(ia, ib, indexing="ij")
                aa, bb = aa.ravel(), bb.ravel()
                good = ~ov[aa, bb]
                if good.sum() < args.min_combinations:
                    continue
                aa, bb = aa[good], bb[good]
                if len(aa) > args.max_combinations:
                    t = cap_rng.choice(len(aa), args.max_combinations, replace=False)
                    aa, bb = aa[t], bb[t]
                out.append((nm, aa, bb))
        return out

    def sweep(pairs, arm, rows):
        for nm, aa, bb in pairs:
            C = np.empty((len(aa), len(Zk)), dtype=np.float32)
            for t, z in enumerate(Zk):
                C[:, t] = np.einsum("ij,ij->i", z[aa], z[bb])
            C = C.T
            hi = hi_for(tis[aa[0]], tis[bb[0]])
            ok = np.isfinite(C).all(axis=1) & np.isfinite(hi)
            if ok.sum() < TOPK + 10:
                continue
            Cf = C[ok]
            sup = (Cf >= hi[ok][:, None]).astype(np.float32)
            for k in ks:
                for split, fn in (("random", agree_random),
                                  ("group-disjoint", agree_group_disjoint)):
                    v = fn(Cf, sup, k, rng, args.draws, aa, bb)
                    if np.isfinite(v):
                        rows.append(dict(arm=arm, split=split, k=k, pair=nm,
                                         agreement=v))

    rows = []
    obs = build_pairs(dz, np.random.default_rng(3))
    print(f"observed disease pairs {len(obs)} (combinations >={args.min_combinations}, alias pairs excluded)", flush=True)
    sweep(obs, "observed", rows)
    print(f"  observed done, {len(rows)} rows so far", flush=True)

    for it in range(args.shuffles):
        perm = np.arange(len(M))
        for s_ in np.unique(src):
            m_ = np.where(src == s_)[0]
            perm[m_] = rng.permutation(m_)
        sweep(build_pairs(dz[perm], rng), "shuffled", rows)
        print(f"  shuffle {it + 1}/{args.shuffles}, {len(rows)} rows so far", flush=True)

    R = pd.DataFrame(rows)
    R.to_csv(f"{OUT}/curve_controls{args.tag}_{args.net}.csv", index=False)
    S = (R.groupby(["arm", "split", "k"]).agreement
         .agg(n="size", median="median",
              q25=lambda x: x.quantile(.25), q75=lambda x: x.quantile(.75))
         .reset_index())
    print("\n=== Four curves ===")
    print(f"{'arm':<10}{'split':<16}{'k':>4}{'pairs':>7}{'median':>9}")
    for _, r in S.iterrows():
        print(f"{r.arm:<10}{r.split:<16}{int(r.k):>4}{int(r['n']):>7}"
              f"{r['median']:>9.3f}")
    print(f"\nwrote {OUT}/curve_controls_{args.net}.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
