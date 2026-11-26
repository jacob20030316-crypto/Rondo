"""List the cohorts preprocessing produced, one row per cohort.

Preprocessing writes one expression matrix per cohort, `<disease>/<cohort>.csv`
with samples in rows, and records what it did in `<disease>/cohort_info.json`.
This gathers both into `cohort_inventory.csv`, the table the admission agent's
packets are built from: which cohorts exist, how many samples and genes each
matrix holds, and what the preprocessing step noted about it.

Nothing is judged here. Whether a cohort holds cases of its disease is decided
by the admission agent, and how its patients divide by the trait selection
agent. The fields a preprocessing run did not record are left empty.

    python -m grn.tools.curation.inventory
"""
import argparse
import csv
import glob
import json
import os
import re
import sys

import pandas as pd

from grn import paths as config

COLUMNS = ["disease", "cohort", "source", "n_samples", "n_genes", "trait_col",
           "has_age", "has_gender", "is_usable", "is_trait_available",
           "trait_is_control", "count_0", "count_1", "mapping_note", "note",
           "path"]


def matrix_shape(path):
    """Samples and genes of one matrix, without loading it."""
    with open(path, encoding="utf-8", newline="") as fh:
        n_genes = len(next(csv.reader(fh))) - 1
        n_samples = sum(1 for _ in fh)
    return n_samples, n_genes


def has_field(columns, pattern):
    return any(re.search(pattern, str(c), re.I) for c in columns)


def build():
    rows = []
    for ddir in sorted(glob.glob(os.path.join(config.MATRICES, "*"))):
        if not os.path.isdir(ddir):
            continue
        disease = os.path.basename(ddir)
        info = {}
        ip = os.path.join(ddir, "cohort_info.json")
        if os.path.isfile(ip):
            with open(ip, encoding="utf-8") as fh:
                info = json.load(fh)
        for path in sorted(glob.glob(os.path.join(ddir, "*.csv"))):
            cohort = os.path.basename(path)[:-len(".csv")]
            rec = info.get(cohort, {})
            try:
                n_samples, n_genes = matrix_shape(path)
            except Exception as e:
                print(f"  ! {disease}/{cohort}: {e}", flush=True)
                continue
            clinical = rec.get("clinical_columns", [])
            rows.append(dict(
                disease=disease, cohort=cohort,
                source="TCGA" if cohort.upper() == "TCGA" else "GEO",
                n_samples=n_samples, n_genes=n_genes,
                trait_col=rec.get("trait_col"),
                has_age=rec.get("has_age", has_field(clinical, r"\bage\b")),
                has_gender=rec.get("has_gender",
                                   has_field(clinical, r"gender|\bsex\b")),
                is_usable=rec.get("is_usable"),
                is_trait_available=rec.get("is_trait_available"),
                trait_is_control=rec.get("trait_is_control"),
                count_0=rec.get("count_0"), count_1=rec.get("count_1"),
                mapping_note=rec.get("mapping_note"),
                note=rec.get("note"), path=path))
    return pd.DataFrame(rows, columns=COLUMNS)


def main(argv=None):
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args(argv)
    I = build()
    out = config.out("cohort_inventory.csv")
    config.write_table(I, out)
    print(f"{len(I)} cohorts / {I.disease.nunique()} diseases "
          f"({int((I.source == 'TCGA').sum())} TCGA) -> {out}")
    return 0


def run(**kw):
    """Entry point for the pipeline runner."""
    return main([])


if __name__ == "__main__":
    sys.exit(main())
