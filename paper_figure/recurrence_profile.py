"""Full recurrence profile of a disease pair, for the R3 figure.

The read-out reports twelve factors per pair. A reader shown only those twelve
cannot tell whether they stand apart from the rest or whether twelve is simply
where the list was cut, and cannot see the 0.10 that recurrence is measured
against. This computes the recurrence of every estimable factor for a pair,
together with the two things that determine which twelve are reported: whether
a factor is ordinary for the tissues involved, and where the cut falls.

Selection follows Agent/mechanism_stories/export_input.py exactly, so the
counts here reproduce the ones the manuscript quotes.

    python recurrence_profile.py
"""
import importlib.util
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import config
from grn.tools.scaffold import mechanism as mech

TOP_TFS, BG_MIN, BG_N = 12, 200, 3000
PAIRS = ["Cardiovascular_Disease||Chronic_obstructive_pulmonary_disease_(COPD)",
         "Parkinsons_Disease||Stomach_Cancer",
         "Alzheimers_Disease||Ocular_Melanomas"]


def main():
    _W, M, _E, tfs, _cols, Z, targets = mech.build("cond")
    keep = np.array([i for i, z in enumerate(Z) if z is not None])
    tfs = np.asarray(tfs)[keep]
    ntg = np.array([len(targets[i]) for i in keep])
    Zk = [Z[i] for i in keep]
    ov = config.sample_overlap(M.nid.values)
    dz, tis = M.disease.values, M.tissue_class.values
    print(f"{len(M)} units, {len(Zk)} estimable factors", flush=True)

    bi, bj = mech.sample_pairs(M, ov, np.random.default_rng(0), 5000)
    bg_global = mech.tf_cos(Z, bi, bj)
    hi_cache, tp_cache = {}, {}

    def hi_for(ta, tb):
        k = "|".join(sorted((ta, tb)))
        if k not in hi_cache:
            p, q = mech.sample_pairs(M, ov, np.random.default_rng(1), BG_N,
                                     tissue_pair=k)
            hi_cache[k] = (np.nanpercentile(mech.tf_cos(Z, p, q)[keep],
                                            mech.HIGH_PCTL, axis=1)
                           if len(p) >= BG_MIN else None)
        return hi_cache[k]

    out = []
    for name in PAIRS:
        da, db = name.split("||")
        ia, ib = np.where(dz == da)[0], np.where(dz == db)[0]
        aa, bb = np.meshgrid(ia, ib, indexing="ij")
        aa, bb = aa.ravel(), bb.ravel()
        m = ~ov[aa, bb]
        aa, bb = aa[m], bb[m]
        cols, kc = [], []
        for i, (x, y) in enumerate(zip(aa, bb)):
            h = hi_for(tis[x], tis[y])
            if h is not None:
                cols.append(h); kc.append(i)
        aa, bb = aa[np.asarray(kc)], bb[np.asarray(kc)]
        HI = np.column_stack(cols)

        C = np.empty((len(aa), len(Zk)), dtype=np.float32)
        for t, z in enumerate(Zk):
            C[:, t] = np.einsum("ij,ij->i", z[aa], z[bb])
        C = C.T
        ok = np.isfinite(C).all(axis=1) & np.isfinite(HI).all(axis=1)
        recur = np.where(ok, (C >= HI).astype(np.float32).mean(axis=1), np.nan)

        prog = np.zeros(len(Zk), bool)
        for tc in {tis[aa[0]], tis[bb[0]]}:
            ck = (tc, frozenset((da, db)))
            if ck not in tp_cache:
                tp_cache[ck] = mech.tissue_program(
                    Z, M, ov, bg_global, np.random.default_rng(2), tc,
                    exclude=(da, db), min_diseases=3)[0]
            g = tp_cache[ck]
            if g is not None:
                prog |= np.nan_to_num(np.asarray(g)[keep]) >= 0.90

        sel = np.where(ok & ~prog)[0]
        top = sorted(sel, key=lambda t: (-recur[t], -np.nanmedian(C[t])))[:TOP_TFS]
        rank = {t: r + 1 for r, t in enumerate(top)}
        out.append(pd.DataFrame(dict(
            pair=name, tf=tfs, recurrence=recur, n_targets=ntg,
            n_combinations=len(aa), estimable=ok, tissue_generic=prog,
            reported_rank=[rank.get(t, 0) for t in range(len(Zk))])))
        print(f"{name}: {len(aa)} combinations, {ok.sum()} estimable, "
              f"{prog.sum()} tissue-generic, top12 recurrence "
              f"{recur[top].min():.2f}-{recur[top].max():.2f}", flush=True)

    D = pd.concat(out, ignore_index=True)
    D.to_csv(f"{HERE}/recurrence_profile.csv", index=False)
    print(f"\nwrote {HERE}/recurrence_profile.csv  ({len(D)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
