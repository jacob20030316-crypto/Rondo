# Cohort preprocessing

A preprocessing agent team turns each GEO or TCGA cohort into a samples-by-genes
expression matrix and a clinical table. A planning agent chooses each step, a
data engineer or a domain expert writes the code, and the code is executed,
reviewed and revised.

```bash
python main.py --data-root /path/to/raw --version v1 --model gpt-4.1 \
    --parallel-mode cohorts --max-workers 8
```

Outputs are written to `output/<version>/preprocess/<disease>/`: `<cohort>.csv`
(expression), `clinical_data/<cohort>.csv`, `code/<cohort>.py` (the generated
code) and `cohort_info.json`. Case admission and trait selection happen
afterwards, in `python run.py curate`.
