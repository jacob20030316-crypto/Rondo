# Rondo

Rondo is a multi-agent framework that turns public transcriptomic cohorts into
hypotheses about regulators shared between diseases. Agents preprocess each
cohort and divide its patients into subgroups by one clinical trait. A gene
regulatory network is estimated for every subgroup, the networks of different
diseases are compared, and the regulators that recur across subgroup
comparisons are interpreted against external evidence.

## Contents

```
run.py          entry point
preprocess/     preprocessing agent team
grn/            curation, network construction, evidence and interpretation
scripts/        de novo regulon inference
paper_figure/   analyses and figures of the paper
Data/           reported regulators, interpretations and summary tables
```

## Data

The raw GEO and TCGA cohorts are available
[here](https://drive.google.com/drive/folders/1GLVwB3fkEd-sYcZfp2kKnSrzIlNElf-X?usp=sharing).
The results reported in the paper are in `Data/`; see `Data/README.md`.

## Usage

```bash
conda env create -f environment.yml && conda activate grn
pip install -r preprocess/requirements.txt

export GRN_RAW=/path/to/raw      # the downloaded GEO/ and TCGA/ folders
export GRN_LLM=openai            # or anthropic, with the matching API key

cd preprocess && python main.py --data-root $GRN_RAW --version v1 --model gpt-4.1 && cd ..
export GRN_INPUT=$PWD/preprocess/output/v1/preprocess

python run.py curate             # admission, trait selection, patient groups
python run.py scaffold           # curated-scaffold route
python scripts/infer_denovo.py   # de novo regulons
python run.py denovo             # de novo route
python run.py interpret          # evidence and interpretation
```

`python run.py plan` lists every stage and `python run.py paths` lists the
reference files the pipeline expects.

## License

MIT
