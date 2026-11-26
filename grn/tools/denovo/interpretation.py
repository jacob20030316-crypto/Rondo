"""Export the final carried de novo factors for evidence and interpretation."""
import json
import os
import pandas as pd
from grn import paths


def records_from_factors(frame):
    """Use the final within-pair FDR selection, not the exploratory top-pair list."""
    required = {'pair', 'tf', 'carried', 'q_within', 'jaccard_median',
                'shared_targets', 'n_shared_targets', 'n_unit_pairs'}
    if not required.issubset(frame.columns):
        raise ValueError(f"missing final factor fields: {sorted(required-set(frame.columns))}")
    carried = frame.carried.astype(str).str.lower()
    if not carried.isin(['true', 'false']).all():
        raise ValueError('carried must contain booleans')
    out = []
    for pair, group in frame[carried == 'true'].groupby('pair', sort=True):
        a, b = pair.split('||')
        factors = []
        for _, row in group.sort_values(['q_within', 'tf']).iterrows():
            targets = [] if pd.isna(row.shared_targets) else str(row.shared_targets).split('|')
            factors.append(dict(tf=row.tf, target_jaccard=float(row.jaccard_median),
                q_within=float(row.q_within), n_shared_targets=int(row.n_shared_targets),
                targets=targets, target_list_complete=len(targets)==int(row.n_shared_targets)))
        out.append(dict(route='denovo', pair=pair, disease_a=a, disease_b=b,
            n_unit_pairs=int(group.n_unit_pairs.max()), tfs=factors,
            note='Final carried factors from the within-pair FDR test. Targets are shared inferred targets; supplied lists may be truncated. No recurrence or regulatory direction is inferred from target overlap.'))
    return out


def run(**kw):
    frame = pd.read_csv(os.path.join(paths.DENOVO_OUT, 'denovo_pair_factors_all.csv'))
    records = records_from_factors(frame)
    path = os.path.join(paths.DENOVO_OUT, 'denovo_interpretation_input.jsonl')
    with open(path, 'w') as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+'\n')
    print(f'wrote {path} ({len(records)} disease pairs)')
    return 0
