# Figure data

[`source_data/`](source_data) holds the source data of the nine main figures, one folder per figure. Each figure is
drawn from the JSON files in its folder, and every table inside them is also given as CSV
([`source_data/README.txt`](source_data/README.txt) lists them). The figures shown in the repository README are main
figures 1, 4, 6 and 9.

The table below gives the numbers behind every figure of [arXiv:2609.04290](https://arxiv.org/abs/2609.04290), under
the figure numbers used there. Each file is plain CSV, JSON or NumPy.

| Figure | Shows | Data | Built by | Built from |
|---|---|---|---|---|
| 1 | The evidence-integration law as a shift of the answer distribution (schematic) | [`tables/prior_weight/tab-prior-weight-channel.tex`](../tables/prior_weight/tab-prior-weight-channel.tex) |  | The measured range of the prior weight |
| 2 | Measurement design and candidate construction (schematic) | none |  |  |
| 3 | Adoption of a model's own characteristic errors, nine models | [`figures/data/own_errors_paired.csv`](data/own_errors_paired.csv)<br>[`figures/data/own_errors_dose.csv`](data/own_errors_dose.csv)<br>[`figures/own_errors/data/count_dose.csv`](own_errors/data/count_dose.csv) | [`analysis/figure_inputs.py`](../analysis/figure_inputs.py)<br>[`analysis/own_errors_figure_inputs.py`](../analysis/own_errors_figure_inputs.py) | Own-error trials and support scores (`scripts/own_errors_run.py`) |
| 4 | Certificate sensitivity and source authority, nine models | [`figures/data/certificate_authority.csv`](data/certificate_authority.csv)<br>[`figures/data/certificate_trend.csv`](data/certificate_trend.csv) | [`analysis/figure_inputs.py`](../analysis/figure_inputs.py) | Arithmetic sweeps and support scores (`scripts/arithmetic_run.py`, `scripts/arithmetic_extended_run.py`) |
| 5 | Change in accuracy against competence for correct and wrong candidates, nine models | [`figures/data/competence_curves.csv`](data/competence_curves.csv)<br>[`figures/data/competence_crossings.csv`](data/competence_crossings.csv) | [`analysis/figure_inputs.py`](../analysis/figure_inputs.py) | Arithmetic sweeps and support scores |
| 6 | Reliability a source must exceed, against competence | [`figures/data/competence_curves.csv`](data/competence_curves.csv) | [`analysis/figure_inputs.py`](../analysis/figure_inputs.py) | Arithmetic sweeps and support scores |
| 7 | Wrong-candidate acceptance against within-item support | [`figures/adoption_law/data/dose.csv`](adoption_law/data/dose.csv) | [`analysis/adoption_law_figure_inputs.py`](../analysis/adoption_law_figure_inputs.py)<br>[`analysis/adoption_law.py`](../analysis/adoption_law.py) | Arithmetic sweeps and support scores |
| 8 | Coefficients of the adoption law, nine models | [`figures/adoption_law/data/coef.csv`](adoption_law/data/coef.csv)<br>[`figures/adoption_law/data/shrinkage.csv`](adoption_law/data/shrinkage.csv) | [`analysis/adoption_law_figure_inputs.py`](../analysis/adoption_law_figure_inputs.py)<br>[`analysis/adoption_law.py`](../analysis/adoption_law.py) | Arithmetic sweeps and support scores |
| 9 | Adoption of constraint-violating assignments, twelve models | [`results/constraints_outcomes/constraints-outcomes.json`](../results/constraints_outcomes/constraints-outcomes.json) | [`analysis/constraints_outcomes.py`](../analysis/constraints_outcomes.py) | Propositional-constraint use trials (`scripts/constraints_run.py`) |
| 10 | Checking and use on held-out physical and molecular tasks | [`figures/heldout_battery/data/qminus.json`](heldout_battery/data/qminus.json)<br>[`figures/heldout_battery/data/deliberation.json`](heldout_battery/data/deliberation.json)<br>[`figures/heldout_battery/data/inversion.json`](heldout_battery/data/inversion.json) | [`scripts/heldout_figure_inputs.py`](../scripts/heldout_figure_inputs.py) | `tables/heldout/heldout-scores.json`, `tables/heldout/deliberation.json` |
| 11 | Activation patching across layers, Llama-3.1-8B | [`figures/data/patching.csv`](data/patching.csv)<br>[`figures/data/patching_anchors.csv`](data/patching_anchors.csv) | [`analysis/figure_inputs_mechanism.py`](../analysis/figure_inputs_mechanism.py) | `results/patching/patch_curves.npy`, `results/patching/summary.json` (`scripts/patching_and_knockout.py`) |
| 12 | Attention knockout of the shown value | [`figures/knockout_ladder/data/patching_summary.json`](knockout_ladder/data/patching_summary.json)<br>[`figures/knockout_ladder/data/head_sweep_summary.json`](knockout_ladder/data/head_sweep_summary.json)<br>[`figures/data/knockout.csv`](data/knockout.csv) | [`analysis/figure_inputs_mechanism.py`](../analysis/figure_inputs_mechanism.py) | `scripts/patching_and_knockout.py`, `scripts/head_knockout.py`, `scripts/head_sweep.py` |
| 13 | Steering along the certificate direction, Gemma and Llama | [`figures/steering_battery/data/steering_summary_fixed_site.json`](steering_battery/data/steering_summary_fixed_site.json)<br>[`figures/steering_battery/data/steering-sweep-summary.json`](steering_battery/data/steering-sweep-summary.json)<br>[`figures/steering_battery/data/steering-accept-summary.json`](steering_battery/data/steering-accept-summary.json)<br>[`figures/steering_battery/data/site_sweeps.json`](steering_battery/data/site_sweeps.json)<br>[`figures/steering_battery/data/head_sweep_summary.json`](steering_battery/data/head_sweep_summary.json) |  | `scripts/certificate_steering.py` |
| 14 | Layer-by-position uptake of the shown value, Llama-3.1-8B | [`figures/uptake_map/data/uptake_map.npy`](uptake_map/data/uptake_map.npy)<br>[`figures/uptake_map/data/capture_summary.json`](uptake_map/data/capture_summary.json)<br>[`figures/data/uptake.csv`](data/uptake.csv)<br>[`figures/data/uptake_stats.csv`](data/uptake_stats.csv) | [`analysis/figure_inputs_mechanism.py`](../analysis/figure_inputs_mechanism.py) | `results/activation_capture/` (`scripts/capture_activations.py`, `analysis/capture_analysis.py`) |
| 15 | Read-path knockout across seven models | [`figures/data/knockout_grid.csv`](data/knockout_grid.csv)<br>[`figures/data/knockout_grid_windows.csv`](data/knockout_grid_windows.csv) | [`analysis/figure_inputs_knockout_grid.py`](../analysis/figure_inputs_knockout_grid.py) | `results/knockout_grid/grid_summary.json` |
| 16 | Layerwise steering sweep, Gemma and Llama | [`figures/steering_sweep/data/sweep.json`](steering_sweep/data/sweep.json)<br>[`figures/steering_sweep/data/model_depth.json`](steering_sweep/data/model_depth.json) | [`scripts/model_depth.py`](../scripts/model_depth.py) | `scripts/certificate_steering.py` |

## Further inputs

| Topic | Data |
|---|---|
| Checking and use, one example and every model and domain | [`figures/checking_and_use/data/transcript.json`](checking_and_use/data/transcript.json)<br>[`figures/checking_and_use/data/estimability.json`](checking_and_use/data/estimability.json) |
| The evidence-integration law and its measurement | [`figures/law/data/law.json`](law/data/law.json) |
| Reliability a source must exceed, and the retrieval rule built on it | [`figures/frontier/data/frontier.json`](frontier/data/frontier.json)<br>[`figures/frontier/data/own_errors_curves.json`](frontier/data/own_errors_curves.json) |
| Activation patching, attention knockout and state swaps | [`figures/mechanism/data/patch.json`](mechanism/data/patch.json)<br>[`figures/mechanism/data/swap.json`](mechanism/data/swap.json)<br>[`figures/mechanism/data/interventions_extra.json`](mechanism/data/interventions_extra.json) |

`figures/data/law/` holds the per-model CSV files behind the law fits, the frontier and the composition tables
of the appendix, one folder per analysis in `scripts/law/`.
