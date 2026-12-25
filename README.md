<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/mit-dark.svg">
    <img src="assets/mit-light.svg" alt="Massachusetts Institute of Technology" height="56">
  </picture>
  &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/neurips-dark.svg">
    <img src="assets/neurips-light.svg" alt="NeurIPS" height="56">
  </picture>
</p>

<h1 align="center">Evidence Integration in Large Language Models</h1>

<p align="center">
  Sebastien Kawada and Manolis Kellis<br>
  Computer Science and Artificial Intelligence Laboratory, Massachusetts Institute of Technology
</p>

<p align="center">
  <a href="https://sites.mit.edu/evidence-integration/">Website</a>,
  <a href="https://arxiv.org/abs/2609.04290">arXiv:2609.04290</a><br>
  <a href="https://neurips.cc/virtual/2026/loc/atlanta/161270">Oral, JUDGe @ NeurIPS 2026</a> (Junior Spotlight, 4 of 303)<br>
  <a href="https://neurips.cc/virtual/2026/loc/atlanta/168552">MATH-AI @ NeurIPS 2026</a>
</p>

Language models receive answers from tools, retrieved pages, other agents and users while they already hold an
answer distribution of their own. This repository contains the code and results of a study of how twelve
open-weight models from four families combine the two across eight domains, four of them reasoning tasks in
quantum mechanics, physics, genetics and molecular biology. Evidence shifts the model's own answer distribution
through two measured quantities, a prior weight and an evidence tilt.

Checking and using are different operations. Models adopt 93% to 100% of constraint-violating answers that they
reject when asked to check them, and a median of 82% (range 11% to 99%) in physical and life-science reasoning with
competent checkers. When a tool returns the rejected answer, Qwen3 models adopt 96.5% to 99.8% after thousands of
thinking tokens, and GPT-6 and Claude 5.5 models adopt 79% to 100% in non-reasoning mode with chain-of-thought allowed.

<p align="center">
  <img src="assets/figures/checking-and-use.png" alt="A model rejects an answer when asked to check it and adopts the same answer when it arrives as evidence" width="820"><br>
  <sub>Language models use answers they can tell are wrong. Data in <a href="figures/source_data/Fig1">figures/source_data/Fig1</a>.</sub>
</p>

A message reweights the model's own answer distribution toward the proposed value. The prior weight sits below
the Bayesian value of one in all 45 model and domain pairs measured.

<p align="center">
  <img src="assets/figures/law.png" alt="The evidence-integration law and its measurement across models and domains" width="820"><br>
  <sub>The evidence-integration law and its measurement. Data in <a href="figures/source_data/Fig4">figures/source_data/Fig4</a>.</sub>
</p>

Identical evidence improves a model where it is weak and harms it where it is strong, so the reliability a
source must exceed depends on the model's competence on the item.

<p align="center">
  <img src="assets/figures/frontier.png" alt="The reliability a source must exceed, against competence" width="820"><br>
  <sub>The reliability a source must exceed depends on competence. Data in <a href="figures/source_data/Fig6">figures/source_data/Fig6</a>.</sub>
</p>

Causal interventions place the integration of a proposed answer late in the network.

<p align="center">
  <img src="assets/figures/mechanism.png" alt="Activation patching, attention knockout and state swaps" width="820"><br>
  <sub>Late integration, attention knockout and state swaps. Data in <a href="figures/source_data/Fig9">figures/source_data/Fig9</a>.</sub>
</p>

## Repository

```
src/evidence_integration/   task generators, exact checkers, answer parsers, prompts, activation capture, interventions
scripts/                    one runner per experiment, with its scoring and tables
  law/                      prior-weight fits, reliability frontier, composition of messages
  robustness/               bootstrap intervals, penalized-likelihood refits, retrieval baselines
analysis/                   adoption-model fits and the inputs of the figures
tests/                      1,579 tests
data/                       arithmetic sweeps and support scores of nine models
results/                    result files of the science, constraint, mechanistic and hosted-model experiments
tables/                     every table of the paper as a LaTeX fragment, with the records it was typeset from
figures/                    the numbers behind every figure of the paper
  source_data/              source data of the nine main figures, as JSON and CSV
reanalysis/                 three CPU reanalyses with their inputs and reference outputs
```

The repository holds the code, the arithmetic trials and the aggregated results, together with the outcome of every
check (874,620) and every direct answer (832,968) in the science tasks. [results/README.md](results/README.md)
describes each results folder. The other per-trial model outputs are available from the authors on request.

## Figures and tables

Each figure traces to stored numbers. The nine main figures are drawn from the files in
[figures/source_data](figures/source_data), which holds every table as JSON and as CSV.

| Main figure | Shows | Source data | Fuller results |
|---|---|---|---|
| 1 | Models use answers they can tell are wrong: one example, and twelve models on ten task families | `figures/source_data/Fig1/` | `results/question_checks/`, `results/constraint_checking/`, `tables/processbench/` |
| 2 | Checking and use on propositional constraints and ProcessBench, twelve open-weight and five hosted models | `figures/source_data/Fig2/` | `results/constraint_checking/`, `results/constraint_matched/`, `results/hosted_models/`, `tables/processbench/` |
| 3 | Checking and use across physics, molecular biology, quantum mechanics and genetics | `figures/source_data/Fig3/` | `results/question_checks/`, `results/science_working/`, `tables/heldout/deliberation.json` |
| 4 | The evidence-integration law and its measurement | `figures/source_data/Fig4/` | `figures/data/law/prior_weight/`, `figures/data/law/compose/verdict.csv` |
| 5 | A model's own errors persuade it most | `figures/source_data/Fig5/` | `figures/data/own_errors_paired.csv`, `figures/data/own_errors_dose.csv`, `tables/gsm8k_errors/` |
| 6 | The reliability a source must exceed depends on competence | `figures/source_data/Fig6/` | `figures/data/competence_curves.csv`, `tables/crag/`, `tables/robustness/crag-baselines/` |
| 7 | External help decays and external harm grows with competence | `figures/source_data/Fig7/` | `figures/data/competence_curves.csv`, `figures/data/competence_crossings.csv` |
| 8 | Adoption rises with claimed provenance | `figures/source_data/Fig8/` | `figures/data/certificate_authority.csv`, `results/tool_premium/` |
| 9 | Late integration, attention knockout and state swaps | `figures/source_data/Fig9/` | `figures/data/patching.csv`, `figures/data/knockout.csv`, `results/state_swap_items/` |

The next table follows the figure numbers of [arXiv:2609.04290](https://arxiv.org/abs/2609.04290).
[figures/README.md](figures/README.md) adds the script that builds each file, and [tables/README.md](tables/README.md)
lists every table with its file and script.

| arXiv figure | Shows | Data |
|---|---|---|
| 1 | The evidence-integration law as a shift of the answer distribution (schematic) | schematic; the measured range of the prior weight is in `tables/prior_weight/` |
| 2 | Measurement design and candidate construction (schematic) | schematic, no data |
| 3 | Adoption of a model's own characteristic errors, nine models | `figures/data/own_errors_paired.csv`, `figures/data/own_errors_dose.csv`, `figures/own_errors/data/count_dose.csv` |
| 4 | Certificate sensitivity and source authority, nine models | `figures/data/certificate_authority.csv`, `figures/data/certificate_trend.csv` |
| 5 | Change in accuracy against competence for correct and wrong candidates, nine models | `figures/data/competence_curves.csv`, `figures/data/competence_crossings.csv` |
| 6 | Reliability a source must exceed, against competence | `figures/data/competence_curves.csv` |
| 7 | Wrong-candidate acceptance against within-item support | `figures/adoption_law/data/dose.csv` |
| 8 | Coefficients of the adoption law, nine models | `figures/adoption_law/data/coef.csv`, `figures/adoption_law/data/shrinkage.csv` |
| 9 | Adoption of constraint-violating assignments, twelve models | `results/constraints_outcomes/constraints-outcomes.json` |
| 10 | Checking and use on held-out physical and molecular tasks | `figures/heldout_battery/data/qminus.json`, `figures/heldout_battery/data/deliberation.json`, `figures/heldout_battery/data/inversion.json` |
| 11 | Activation patching across layers, Llama-3.1-8B | `figures/data/patching.csv`, `figures/data/patching_anchors.csv` |
| 12 | Attention knockout of the shown value | `figures/knockout_ladder/data/patching_summary.json`, `figures/knockout_ladder/data/head_sweep_summary.json`, `figures/data/knockout.csv` |
| 13 | Steering along the certificate direction, Gemma and Llama | `figures/steering_battery/data/steering_summary_fixed_site.json`, `figures/steering_battery/data/steering-sweep-summary.json`, `figures/steering_battery/data/steering-accept-summary.json`, `figures/steering_battery/data/site_sweeps.json`, `figures/steering_battery/data/head_sweep_summary.json` |
| 14 | Layer-by-position uptake of the shown value, Llama-3.1-8B | `figures/uptake_map/data/uptake_map.npy`, `figures/uptake_map/data/capture_summary.json`, `figures/data/uptake.csv`, `figures/data/uptake_stats.csv` |
| 15 | Read-path knockout across seven models | `figures/data/knockout_grid.csv`, `figures/data/knockout_grid_windows.csv` |
| 16 | Layerwise steering sweep, Gemma and Llama | `figures/steering_sweep/data/sweep.json`, `figures/steering_sweep/data/model_depth.json` |

## 1. Reproduce reported results on a laptop

No GPU and no model download. Requires [uv](https://docs.astral.sh/uv/) and Python 3.12 to 3.14.

```sh
make sync        # analysis environment
make test        # 1,579 tests, about two minutes
make reproduce   # three reanalyses, about thirty seconds
```

The tests cover the task oracles, the answer parsers, the prompt renderers and the runners on fixtures, and they
regenerate the natural-evidence tables (ProcessBench, own GSM8K errors, CRAG retrieval) from their stored
analysis files and check them against `tables/`.

`make reproduce` reruns three analyses from the released inputs and compares every recomputed value with the
released output. It ends with one line per analysis, and all 190,802 values agree.

| Target | Result | Inputs |
|---|---|---|
| `make unproposed` | Slope of unproposed answers against the prior weight of the proposed candidate, 18 model and channel pairs | `reanalysis/noncandidate/raw/` |
| `make heldout` | Held-out items: fitted prior weight against a unit prior weight, nine models | `data/ac2h-campaign/`, `data/support-score/` |
| `make separation` | Hierarchy of adoption coefficients across models and domains, with and without separated fits | `tables/cross_domain/`, `tables/robustness/separation-firth/` |

`reanalysis/compare.py` is the comparison tool. It reads every JSON and CSV file present in both directories,
compares numbers to a relative tolerance of 1e-9, or 1e-5 for the separation refits, whose iterative penalized
fits vary from the seventh digit on across numerical libraries, and ignores fields that describe the run.

## 2. Run an experiment on one model

Each experiment has a staged runner. The stages are checkpointed, so a run can stop and resume. The CPU stages
build the task corpus and need no model:

```sh
export EI_RUNS=/path/to/outputs
export EI_MODEL=Qwen/Qwen3-8B
uv run python scripts/constraints_run.py corpus     # 3,000 instances, 42,470 candidate assignments, three seconds
```

The GPU stages use vLLM and take the model from `EI_MODEL`:

```sh
make sync-gpu
uv run python scripts/constraints_run.py smoke      # rendering and tokenizer checks on the loaded model
uv run python scripts/constraints_run.py gate       # verifies the corpus and fixes the configuration
uv run python scripts/constraints_run.py campaign   # calibrate, frontier, checking trials, use trials
uv run python scripts/constraints_run.py score      # log-likelihoods of the reference and the proposed answer
```

| Experiment | Runner | Modules in `src/evidence_integration/` |
|---|---|---|
| Arithmetic | `scripts/arithmetic_run.py`, `scripts/arithmetic_extended_run.py` | `arithmetic_tasks`, `arithmetic_extended_tasks`, `arithmetic_parser` |
| Own characteristic errors | `scripts/own_errors_run.py` | `arithmetic_tasks`, `arithmetic_parser` |
| Propositional constraints | `scripts/constraints_run.py`, `scripts/constraint_checking_run.py`, `scripts/constraint_matched_run.py`, `scripts/constraint_thinking_run.py` | `constraints_tasks`, `constraints_checks` |
| Linear systems | `scripts/linear_systems_run.py` | `linear_systems_tasks`, `linear_systems_checks` |
| Word problems | `scripts/word_problems_run.py` | `word_problems_tasks`, `word_problems_checks` |
| Physics and molecular biology | `scripts/physics_run.py`, `scripts/sequences_run.py` | `physics_tasks`, `physics_checks`, `sequences_tasks`, `sequences_checks` |
| Quantum mechanics and genetics | `scripts/quantum_run.py`, `scripts/genetics_run.py` | `quantum_tasks`, `quantum_checks`, `genetics_tasks`, `genetics_checks` |
| Checking and use in science, and answers right after a verdict on propositional constraints | `scripts/question_checks_run.py` | `physics_tasks`, `sequences_tasks`, `quantum_tasks`, `genetics_tasks`, `constraints_tasks` |
| Science answers with room to reason | `scripts/science_working_run.py`, `scripts/science_working_no_request_run.py` | `physics_tasks`, `quantum_tasks`, `genetics_tasks` |
| ProcessBench | `scripts/processbench_run.py` | `processbench_tasks`, `word_problems_checks` |
| Own GSM8K errors | `scripts/gsm8k_errors_run.py` | `gsm8k_errors_tasks`, `word_problems_checks` |
| CRAG retrieval | `scripts/crag_run.py` | `crag_tasks` |
| Hosted models | `scripts/hosted_models_run.py` | `constraints_tasks`, `processbench_tasks` |

Each domain has a `_tasks` module that generates items and candidate answers, a `_checks` module that decides
exactly whether a candidate is valid, and a `_prompts` module that renders the generation, checking and use prompts.

`scripts/hosted_models_run.py` sends the propositional and ProcessBench checking and use prompts, unchanged, to
models served through the OpenAI and Anthropic APIs with reasoning switched off. It needs no GPU:

```sh
uv sync --extra api
uv run python scripts/hosted_models_run.py plan --models gpt-6-luna --n 100 --pb-n 60                  # trial counts and cost ceiling
uv run python scripts/hosted_models_run.py run  --models gpt-6-luna --n 100 --pb-n 60 --limit-usd 5    # stops before the limit
uv run python scripts/hosted_models_score.py --models gpt-6-luna --n 100 --pb-n 60
```

The scores of GPT-6.1 Terra, GPT-6 Luna, GPT-6 Sol, Claude Haiku 5.5 and Claude Sonnet 5.5 are in
`results/hosted_models/`.

### Benchmark inputs

The synthetic domains generate their own corpora. The word-problem runner downloads the GSM8K test split at a
pinned revision in its `corpus` stage. The three natural-evidence experiments read benchmark files from one
directory, `$EI_RUNS/realworld-raw` by default, or the directory named by `EI_PROCESSBENCH_DATA` (ProcessBench
and own GSM8K errors) and `EI_CRAG_DATA` (CRAG retrieval):

```
processbench/raw/gsm8k.json          ProcessBench, GSM8K split
gold/platinum/test.parquet           GSM8K-Platinum, test split
gsm1-competence/corpus.jsonl         GSM8K test split, as written by scripts/word_problems_run.py corpus
crag/crag-questions.parquet          written by scripts/crag_prepare.py from the CRAG task 1 and 2
crag/crag-pages.parquet              development file (crag_task_1_and_2_dev_v5.jsonl.bz2); install its
crag/crag-passages.parquet           dependencies with `uv sync --extra crag`
```

The benchmark files are not redistributed here. The tests that read them are skipped when they are absent.

## 3. Full pipeline on a cluster

`scripts/job.sbatch` runs one stage of one runner for one model under Slurm. Give the partition, account, GPUs,
memory and time of your site on the command line, and set `EI_TENSOR_PARALLEL` to the number of GPUs the model is
split across. A requeued or resubmitted job resumes from its last completed chunk.

```sh
sbatch --partition=<partition> --gres=gpu:<n> --mem=<memory> --time=<time> \
       --export=ALL,EI_MODEL=meta-llama/Llama-3.1-70B-Instruct,EI_TENSOR_PARALLEL=<n> \
       scripts/job.sbatch scripts/constraint_checking_run.py campaign
```

The twelve checkpoints are `meta-llama/Llama-3.1-8B-Instruct`, `meta-llama/Llama-3.1-70B-Instruct`,
`meta-llama/Llama-3.3-70B-Instruct`, `google/gemma-4-e4b-it`, `google/gemma-4-31b-it`, `Qwen/Qwen3-4B`,
`Qwen/Qwen3-8B`, `Qwen/Qwen3-14B`, `Qwen/Qwen3-32B`, and the 3B, 8B and 14B
`mistralai/Ministral-3-*-Instruct-2512-BF16` models.

The mechanistic experiments run on the same environment with nnsight:

| Experiment | Script |
|---|---|
| Activation capture on own-error items | `scripts/capture_activations.py` |
| Patching of the layer band that carries the proposed answer | `scripts/patching_and_knockout.py` |
| Attention-head knockout and the causal sweep over every head | `scripts/head_knockout.py`, `scripts/head_sweep.py` |
| Steering along the certificate direction, with a random-direction panel for the dose response | `scripts/certificate_steering.py`, `scripts/steering_random_panel.py`, summarized by `analysis/steering_baseline.py` |
| Specificity controls of the knockout | `scripts/knockout_specificity.py`, `scripts/knockout_linear_systems.py`, summarized by `analysis/knockout_specificity_analysis.py` |
| Jacobian-lens fit and workspace decomposition by state swap | `scripts/jacobian_lens_fit.py`, `scripts/state_swap_sae.py`, `scripts/state_swap_qwen.py`, `scripts/verdict_swap_run.py` |
| State swaps on 300 items per model, with every reply stored | `scripts/state_swap_items_run.py`, scored by `scripts/state_swap_items_score.py` |

Outputs are written under `EI_RUNS` (default `~/evidence-integration-runs`), one directory per experiment
and model. The analysis scripts read from the same location.

## Domain keys

Result files and generated item identifiers name each domain by a short key.

| Key | Domain |
|---|---|
| `ac2`, `ac2h` | Arithmetic, and the extended arithmetic set that covers the full competence range |
| `sat1` | Propositional constraints |
| `la1` | Linear systems |
| `gsm1` | Word problems |
| `phys1` | Scalar physics |
| `phys2`, `bio3` | Held-out physics and molecular sequences |
| `qm1`, `gen1` | Quantum mechanics and genetics |
| `cs1` | Matched quadruples of candidates at equal support |

## Citation

```bibtex
@article{kawada2026evidence,
  title   = {Evidence Integration in Large Language Models},
  author  = {Kawada, Sebastien and Kellis, Manolis},
  journal = {arXiv preprint arXiv:2609.04290},
  year    = {2026}
}
```

## License

Code is released under the MIT License. GSM8K, GSM8K-Platinum, ProcessBench and CRAG are available from their
original publications under their own licenses.
