"""Select one clinical stratification trait per disease cohort.

The agent identifies the disease cases, then selects one recorded variable,
based on clinical relevance and data quality, and defines mutually exclusive levels. Existing
expression preprocessing is reused. Clinical rules are applied by units.py.
"""
import json
import os

import pandas as pd

from grn import paths
from grn.agents import llm
from grn.tools.curation import characteristics as ch

PROMPT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      "prompts", "axes.md")
OUT_DIR = os.path.join(paths.CURATION_OUT, "axes")

REASONS = {"expression_derived", "post_sampling", "technical",
           "no_contrast", "sample_property", "too_few", "not_selected"}


POLICY = "single_trait"
TABLE = "condition_axes.csv"
REJECTED_TABLE = "condition_axes_rejected.csv"


def validate_decision(obj):
    """Also validate cached decisions before collecting them."""
    llm.check_keys(obj, ["selection_policy", "disease", "cohort", "disease_group",
                         "axes", "rejected", "patient_id_variable"])
    if obj["selection_policy"] != POLICY:
        raise llm.LLMError(f"selection_policy must be {POLICY}")
    if not isinstance(obj["axes"], list) or len(obj["axes"]) > 1:
        raise llm.LLMError("select at most one stratification trait per cohort")
    llm.check_keys(obj["disease_group"], ["variable", "values", "note"])
    dg = obj["disease_group"]
    if bool(dg["variable"]) != bool(dg["values"]):
        raise llm.LLMError("case selection needs both a variable and its raw values")
    for a in obj["axes"]:
        llm.check_keys(a, ["axis", "variable", "kind", "levels", "why"])
        if a["axis"] == "disease_group":
            raise llm.LLMError("disease_group is reserved for case selection")
        if a["kind"] not in {"categorical", "ordinal", "numeric_binned"}:
            raise llm.LLMError("unsupported trait kind")
        if len(a["levels"]) < 2:
            raise llm.LLMError("the selected trait needs at least two levels")
        names, values = set(), set()
        for lv in a["levels"]:
            llm.check_keys(lv, ["level", "values", "bounds", "n"])
            if lv["level"] in names:
                raise llm.LLMError("level labels must be unique")
            names.add(lv["level"])
            if a["kind"] == "numeric_binned":
                from grn.tools.curation.units import _bounds
                try:
                    _bounds(lv["bounds"])
                except ValueError as e:
                    raise llm.LLMError(str(e)) from e
            else:
                v = set(map(str, lv["values"]))
                if not v or values & v:
                    raise llm.LLMError("categorical levels must have disjoint raw values")
                values.update(v)
    return obj


def validator(packet, floor):
    given = {v["variable"] for v in packet["variables"]}

    def check(obj):
        validate_decision(obj)
        if str(obj["cohort"]) != str(packet["cohort"]):
            raise llm.LLMError(f"cohort should be {packet['cohort']!r}")
        llm.check_keys(obj["disease_group"], ["variable", "values", "note"])

        for var in (obj["patient_id_variable"], obj["disease_group"]["variable"]):
            if var and var not in given:
                raise llm.LLMError(f"unrecorded clinical variable: {var}")
        seen = []
        for a in obj["axes"]:
            llm.check_keys(a, ["axis", "variable", "kind", "levels", "why"])
            if a["variable"] not in given:
                raise llm.LLMError(
                    f"axes names a variable that was not recorded: {a['variable']}")
            seen.append(a["variable"])
            if a["kind"] not in ("categorical", "ordinal", "numeric_binned"):
                raise llm.LLMError(f"kind must be categorical, ordinal or "
                                   f"numeric_binned, got {a['kind']!r}")
            if len(a["levels"]) < 2:
                raise llm.LLMError(
                    f"axis {a['axis']!r} has fewer than two levels; a variable "
                    f"that cannot divide the patients belongs in rejected")
            for lv in a["levels"]:
                llm.check_keys(lv, ["level", "values", "bounds", "n"])
                if a["kind"] != "numeric_binned" and not lv["values"]:
                    raise llm.LLMError(
                        f"level {lv['level']!r} of {a['axis']!r} lists no raw "
                        f"values, so it cannot be applied to the samples")
        for r in obj["rejected"]:
            llm.check_keys(r, ["variable", "reason"])
            if r["variable"] not in given:
                raise llm.LLMError(
                    f"rejected names a variable that was not recorded: "
                    f"{r['variable']}")
            if r["reason"] not in REASONS:
                raise llm.LLMError(f"reason must be one of {sorted(REASONS)}")
            seen.append(r["variable"])

        if len(seen) != len(set(seen)):
            raise llm.LLMError("each variable must occur exactly once in axes or rejected")
        missing = given - set(seen)
        if missing:
            raise llm.LLMError(
                "every recorded variable must appear in axes or rejected; "
                f"missing: {', '.join(sorted(missing)[:6])}")
        obj["disease"] = packet["disease"]
        return obj
    return check


def collect(out_dir=OUT_DIR, floor=30):
    """Gather the per-cohort decisions into the two tables the pipeline reads."""
    import glob
    ax_rows, rj_rows = [], []
    for p in sorted(glob.glob(os.path.join(out_dir, "*.json"))):
        if os.path.basename(p) == "failures.jsonl":
            continue
        with open(p, encoding="utf-8") as fh:
            d = validate_decision(json.load(fh))
        for a in d["axes"]:
            for lv in a["levels"]:
                # No floor here. The agent's counts are over the whole cohort,
                # and the group that actually results is the disease group cut
                # by this level, which is only known once the rule is applied.
                # Unit building applies the floor to the real counts.
                ax_rows.append({
                    "disease": d["disease"], "cohort": d["cohort"],
                    "axis": a["axis"], "variable": a["variable"],
                    "kind": a["kind"], "level": lv["level"],
                    "values": "|".join(map(str, lv["values"])),
                    "bounds": lv.get("bounds", ""), "n_expected": int(lv["n"]),
                    "why": a["why"],
                    "patient_id_variable": d["patient_id_variable"]})
        for r in d["rejected"]:
            rj_rows.append({"disease": d["disease"], "cohort": d["cohort"],
                            "variable": r["variable"], "reason": r["reason"]})
        g = d["disease_group"]
        ax_rows.append({
            "disease": d["disease"], "cohort": d["cohort"],
            "axis": "disease_group", "variable": g["variable"],
            "kind": "categorical", "level": "cases",
            "values": "|".join(map(str, g["values"])), "bounds": "",
            "n_expected": 0, "why": g.get("note", ""),
            "patient_id_variable": d["patient_id_variable"]})
    if not ax_rows:
        raise SystemExit(f"no axis decisions in {out_dir}")
    A = pd.DataFrame(ax_rows)
    R = pd.DataFrame(rj_rows, columns=["disease", "cohort", "variable", "reason"])
    paths.write_table(A, paths.out(TABLE), min_rows=1)
    paths.write_table(R, paths.out(REJECTED_TABLE), min_rows=0)
    real = A[A.axis != "disease_group"]
    print(f"\n  {real.axis.nunique()} distinct axes over "
          f"{real.groupby(['disease', 'cohort']).ngroups} cohorts, "
          f"{len(real)} candidate levels")
    print(f"  {len(R)} variables rejected")
    print("\n=== why variables were rejected ===")
    print(R.reason.value_counts().to_string())
    return A, R


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--floor", type=int, default=30,
                    help="samples a level needs to define a patient group")
    ap.add_argument("--only", nargs="+", metavar="DISEASE__COHORT")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--model", default=llm.role_model("CURATION"))
    ap.add_argument("--backend", default=llm.role_backend("CURATION"))
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--collect-only", action="store_true")
    args = ap.parse_args(argv)

    if args.collect_only:
        collect(args.out_dir, args.floor)
        return 0

    paths.require_raw_geo()
    V = paths.verdicts(usable_only=True)
    items = [(r.disease, r.cohort) for _, r in V.iterrows()]
    if args.only:
        want = set(args.only)
        items = [i for i in items if f"{i[0]}__{i[1]}" in want]
    if args.limit:
        items = items[:args.limit]
    print(f"{len(items)} cohorts admitted for the disease group")

    prompt = open(PROMPT, encoding="utf-8").read()
    packets = {}

    def packet_of(item):
        disease, cohort = item
        if item not in packets:
            packets[item] = ch.variables_for(disease, cohort)
        return packets[item]

    def prompt_of(item):
        p = packet_of(item)
        if p is None:
            raise llm.LLMError("no recorded characteristics for this cohort")
        return (prompt.replace("the floor is given below",
                               f"the floor is {args.floor} samples")
                + f"\n\nA level needs at least {args.floor} samples.\n\n---\n\n"
                + ch.describe(p, max_variables=len(p["variables"])))

    def validate_of(item):
        return validator(packet_of(item), args.floor)

    ok = [i for i in items if packet_of(i) is not None]
    skipped = len(items) - len(ok)
    if skipped:
        print(f"  {skipped} cohorts have no characteristics recorded and are "
              f"left with their disease group undivided")

    llm.run_batch(ok, key_of=lambda i: f"{i[0]}__{i[1]}",
                  prompt_of=prompt_of, validate_of=validate_of,
                  out_dir=args.out_dir, label="cohort",
                  model=args.model, backend=args.backend, jobs=args.jobs,
                  redo=args.redo)
    print()
    collect(args.out_dir, args.floor)
    return 0


def run(**kw):
    argv = []
    for k, v in kw.items():
        flag = "--" + k.replace("_", "-")
        if isinstance(v, bool):
            if v:
                argv.append(flag)
        else:
            argv += [flag, str(v)]
    return main(argv)


if __name__ == "__main__":
    import sys
    sys.exit(main())
