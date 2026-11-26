# Analyses and figures

The statistical analyses reported in the paper, the scripts that draw its
figures, and the values they plot (`data/`). Output is written to
`paper_figure/output/`.

## Analyses

These read the networks the pipeline builds (set `GRN_DATA` as for `run.py`).

| Script | Reported result |
|---|---|
| `taxonomy.py` | Similarity by tissue and UBERON organ system (AUC 0.743) |
| `view_curve.py` | Discrimination of disease identity as comparisons are aggregated |
| `curve_controls.py` | Ranking agreement under observed and permuted disease labels, from one to sixteen and to thirty-two combinations |

## Figures

| Script | Figure | Reads |
|---|---|---|
| `fig_overview.py` | Reported disease pairs; Supplementary Table S1 | `Data/intermediate/` |
| `fig_layers.py`, `fig_layers_box.py` | Ranking agreement and disease identity under aggregation | `data/` |
| `supp_extended.py`, `supp_r2.py` | Extended aggregation curve; agreement pair by pair | `data/` |
| `fig_robustness.py` | Agreement under other list lengths and support thresholds | `data/` |
| `fig_denovo.py` | Regulons shared by cervical and head and neck carcinoma | `data/` |
| `fig_network_box.py` | Node similarity by anatomy and disease identity | pipeline outputs |
| `fig_denovo_null.py` | External support for de novo regulons | pipeline outputs |
| `recurrence_profile.py` | Recurrence of the leading factors of the case pairs | pipeline outputs |
