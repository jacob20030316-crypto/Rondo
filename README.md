# Rondo

Code for "Large-scale agentic analysis identifies recurrent regulators linking
diseases across patient subgroups."

Rondo preprocesses public transcriptomic cohorts, divides the patients of each
cohort by one clinical trait, estimates a gene regulatory network for every
patient group, compares the networks of different diseases, and interprets the
regulators that recur across patient-group comparisons.

## Structure

```
run.py              entry point of the pipeline
preprocess/         Stage 1: preprocessing agent team (expression matrices, clinical records)
grn/
  agents/           admission, trait selection, tissue, network, assistant and biologist agents
  tools/curation/   cohort inventory, clinical variables, patient groups
  tools/scaffold/   curated-scaffold route (CollecTRI)
  tools/denovo/     de novo route (GRNBoost2, pySCENIC)
  tools/evidence.py Open Targets, Europe PMC and ReMap evidence
  pipeline.py       phases and stages;  runner.py  checkpoints;  paths.py  inputs and outputs
scripts/            de novo regulon inference
paper_figure/       statistical analyses, figure scripts and the values behind the figures
Data/               reported regulators, mechanistic interpretations and intermediate tables
```

## Setup

```bash
conda env create -f environment.yml && conda activate grn
pip install -r preprocess/requirements.txt        # preprocessing only

export GRN_RAW=/path/to/raw      # holds GEO/ and TCGA/
export GRN_DATA=/path/to/Data    # outputs (default: ./Data)
```

The cohorts are available
[here](https://drive.google.com/drive/folders/1kxHOyW5wNnY3Rk15xwLaM7ZZS01wGzRO?usp=drive_link).
The pipeline also reads CollecTRI, the pySCENIC motif databases, UBERON, Open
Targets and the ChEA3 ReMap library from `Data/03_resources` and
`Data/04_external`; `python run.py paths` lists every expected file and whether
it is present.

Models are set through `GRN_LLM` (`openai` or `anthropic`), `GRN_LLM_MODEL` and
the matching API key. A role can be given its own with `GRN_LLM_<ROLE>` and
`GRN_LLM_MODEL_<ROLE>`, where the role is `CURATION`, `NETWORK`, `ASSISTANT` or
`BIOLOGIST`. In the paper, Stage 1 used GPT-4.1, the assistant agent GPT-5.6,
and the network-of-networks and biologist agents Claude Opus 5. Preprocessing
reads its keys from `preprocess/.env` (see `preprocess/env.example`).

## Run

```bash
# 1. Preprocess the cohorts
cd preprocess
python main.py --data-root $GRN_RAW --version v1 --model gpt-4.1 \
    --parallel-mode cohorts --max-workers 8
cd ..
export GRN_INPUT=$PWD/preprocess/output/v1/preprocess

# 2. Admit cohorts, select one trait per cohort, build patient groups
python run.py curate

# 3. Curated-scaffold route
python run.py scaffold --net cond
python run.py scaffold --net uncond

# 4. De novo route
python scripts/infer_denovo.py
python run.py denovo

# 5. Evidence and interpretation
python run.py interpret
```

`python run.py plan` lists every stage, and `python run.py status` shows what
has been built. Completed stages are skipped on a later run; `--force` rebuilds
them.

## Data

`Data/` holds what the pipeline reported and the summary tables of the
curated-scaffold route; `Data/README.md` describes every file.

## License

MIT; see `LICENSE`.
