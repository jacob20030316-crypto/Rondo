"""What a cohort recorded about its patients, as the submitters wrote it.

This reads and counts; it does not judge. Which of these variables can divide
patients into comparable groups is a question about what the variable means,
and it is answered by the axis agent, which reads what this returns.

Two repositories, two shapes. A GEO series matrix carries a handful of
`!Sample_characteristics_ch1` rows, each a key and one value per sample, and
what the key means is whatever the submitter decided. TCGA carries a clinical
matrix of several hundred columns with stable names, most of them empty for any
given project.

Both are reduced to the same thing: a variable, its levels, and how many
samples fall in each.
"""
import glob
import gzip
import os
import re
from collections import Counter

import pandas as pd

from grn import paths as config

MAX_LEVELS = 12          # beyond this a variable is free text, not a partition
PREVIEW_LEVELS = 8       # how many levels to show the agent per variable


def _split(line):
    return [p.strip().strip('"') for p in line.rstrip("\n").split("\t")]


def geo_sample_characteristics(disease, cohort):
    """Read each matrix with its own sample IDs; merge repeated sample records."""
    records = {}
    files = sorted(glob.glob(os.path.join(config.RAW_GEO, disease, cohort,
                                          "*series_matrix.txt.gz")))
    for fp in files:
        ids, rows = [], []
        with gzip.open(fp, "rt", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.startswith("!Sample_geo_accession"):
                    ids = _split(line)[1:]
                elif line.startswith("!Sample_characteristics_ch1"):
                    rows.append(_split(line)[1:])
                elif line.startswith("!series_matrix_table_begin"):
                    break
        for sid in ids:
            records.setdefault(sid, {})
        for values in rows:
            if len(values) != len(ids):
                raise ValueError(f"{fp}: characteristics/sample count mismatch")
            for sid, raw in zip(ids, values):
                key, sep, value = raw.partition(":")
                if not sep:
                    continue
                key, value = key.strip().lower(), value.strip()
                if value in {"", "NA", "na", "--"}:
                    continue
                old = records[sid].get(key)
                if old is not None and old != value:
                    raise ValueError(f"{cohort}: conflicting {key!r} for sample {sid}")
                records[sid][key] = value
    return records


def geo_variables(disease, cohort, samples=None):
    """Recorded variables, retaining alignment across all series matrices."""
    records = geo_sample_characteristics(disease, cohort)
    if not records:
        return None
    if samples is not None:
        allowed = set(samples)
        records = {s: v for s, v in records.items() if s in allowed}
    variables = {}
    for rec in records.values():
        for key, value in rec.items():
            variables.setdefault(key, Counter())[value] += 1
    out = []
    for key, counts in variables.items():
        numeric = pd.to_numeric(pd.Series(list(counts)), errors="coerce").notna().all()
        out.append({"variable": key, "n_levels": len(counts),
                    "levels": counts.most_common(None if numeric else PREVIEW_LEVELS),
                    "n_annotated": sum(counts.values())})
    return {"disease": disease, "cohort": cohort, "source": "GEO",
            "n_samples": len(records), "variables": out}


def tcga_variables(disease, samples=None):
    """The clinical columns of one TCGA project, restricted to given samples."""
    from grn.tools.curation.tcga import clinical_matrix, tcga_dir_for
    dirs = sorted(glob.glob(os.path.join(config.RAW_TCGA, "*")))
    d = tcga_dir_for(dirs, disease)
    if d is None:
        return None
    C = clinical_matrix(d)
    if C is None or not len(C):
        return None
    if samples is not None:
        C = C[C.index.astype(str).isin(set(samples))]
    out = []
    for col in C.columns:
        v = C[col].astype(str).str.strip()
        v = v[~v.isin(["", "nan", "[Not Available]", "[Unknown]",
                       "[Not Applicable]", "[Discrepancy]",
                       "[Not Evaluated]", "[Completed]"])]
        if not len(v):
            continue
        counts = Counter(v)
        numeric = pd.to_numeric(v, errors="coerce").notna().mean() >= 0.8
        if len(counts) > 60 and not numeric:  # retain continuous age measurements
            continue
        out.append({"variable": col, "n_levels": len(counts),
                    "levels": counts.most_common(None if numeric else PREVIEW_LEVELS),
                    "n_annotated": int(len(v))})
    return {"disease": disease, "cohort": "TCGA", "source": "TCGA",
            "n_samples": int(len(C)), "variables": out}


def variables_for(disease, cohort, samples=None):
    """Whichever repository this cohort came from."""
    if str(cohort).upper() == "TCGA":
        return tcga_variables(disease, samples)
    return geo_variables(disease, cohort, samples)


def describe(packet, max_variables=60):
    """The packet as the agent reads it."""
    lines = [f"disease: {packet['disease']}",
             f"cohort: {packet['cohort']}  ({packet['source']})",
             f"patients in the disease group: {packet['n_samples']}",
             "",
             "Counts below are over every sample in the cohort, including any "
             "that are not patients of this disease. The disease group is "
             "taken first and the selected trait is applied inside it, so treat the "
             "counts as indicative of relative size rather than as the size of "
             "the groups that will result.",
             "", "variables recorded, with how many samples fall in each level:"]
    for v in packet["variables"][:max_variables]:
        shown = "; ".join(f"{lv} = {n}" for lv, n in v["levels"])
        more = "" if v["n_levels"] <= len(v["levels"]) else \
            f"  (+{v['n_levels'] - len(v['levels'])} more levels)"
        lines.append(f"  {v['variable']}")
        lines.append(f"      {shown}{more}")
    if len(packet["variables"]) > max_variables:
        lines.append(f"  (+{len(packet['variables']) - max_variables} more variables)")
    return "\n".join(lines)
