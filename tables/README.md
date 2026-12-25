# Tables

Every table of [arXiv:2609.04290](https://arxiv.org/abs/2609.04290) with the file that holds its numbers and the script that produces it. Table numbers
are those of the paper. Each folder holds one analysis: the table as typeset and, where the analysis
writes them, the JSON or CSV records it was typeset from.

| Table | Reports | Held in | Produced by |
|---|---|---|---|
| 1 | Certificates by domain (definitions) | none |  |
| 2 | Summary of every model, one row per model | [`tables/model-summary.tex`](model-summary.tex)<br>[`figures/data/model_summary.json`](../figures/data/model_summary.json) |  |
| 3 | Fitted competence crossings per model | [`figures/data/competence_crossings.csv`](../figures/data/competence_crossings.csv) | [`analysis/figure_inputs.py`](../analysis/figure_inputs.py) |
| 4 | Cost of checking against generating, by domain (definitions) | none |  |
| 5 | Propositional constraints: checking, and adoption after rejection | [`tables/constraint_checking/tab-constraint_checking.tex`](constraint_checking/tab-constraint_checking.tex)<br>[`results/constraint_checking`](../results/constraint_checking) | [`scripts/constraint_checking_table.py`](../scripts/constraint_checking_table.py)<br>[`scripts/constraint_checking_score.py`](../scripts/constraint_checking_score.py) |
| 6 | State swaps between adopting and non-adopting runs | [`results/verdict_swap/summary.json`](../results/verdict_swap/summary.json)<br>[`results/state_swap_qwen/summary.json`](../results/state_swap_qwen/summary.json) | [`scripts/verdict_swap_run.py`](../scripts/verdict_swap_run.py)<br>[`scripts/state_swap_qwen.py`](../scripts/state_swap_qwen.py) |
| 7 | Notation | none |  |
| 8 | Checkpoints behind the model names | none |  |
| 9 | Certificate conditions of the arithmetic ladder | [`tables/certificate_conditions/tab-certificate-conditions.tex`](certificate_conditions/tab-certificate-conditions.tex) | [`scripts/law/certificate_conditions.py`](../scripts/law/certificate_conditions.py) |
| 10 | Propositional-constraint outcomes per model | [`results/constraints_outcomes/constraints-outcomes.json`](../results/constraints_outcomes/constraints-outcomes.json) | [`analysis/constraints_outcomes.py`](../analysis/constraints_outcomes.py) |
| 11 | Balanced checking competence per model and domain | [`tables/balanced_checking/tab-balanced-checking.tex`](balanced_checking/tab-balanced-checking.tex) | [`scripts/law/balanced_checking.py`](../scripts/law/balanced_checking.py) |
| 12 | Item intercept of the adoption logit against landscape entropy | [`tables/renyi/tab-renyi.tex`](renyi/tab-renyi.tex) | [`scripts/law/renyi_baseline.py`](../scripts/law/renyi_baseline.py) |
| 13 | Controls for the state-swap decomposition | [`tables/state_swap_controls/tab-state-swap-controls-full.tex`](state_swap_controls/tab-state-swap-controls-full.tex) | [`scripts/law/state_swap_controls.py`](../scripts/law/state_swap_controls.py)<br>[`scripts/law/state_swap_controls_table.py`](../scripts/law/state_swap_controls_table.py) |
| 14 | Sparse-autoencoder and single-layer swap arms | [`results/state_swap_sae/summary.json`](../results/state_swap_sae/summary.json) | [`scripts/state_swap_sae.py`](../scripts/state_swap_sae.py) |
| 15 | Prior weight per model and domain | [`tables/prior_weight/tab-prior-weight-domains.tex`](prior_weight/tab-prior-weight-domains.tex) | [`scripts/law/prior_weight_margins.py`](../scripts/law/prior_weight_margins.py) |
| 16 | Hierarchy of adoption coefficients across models and domains | [`tables/hierarchy/tab-hierarchy.tex`](hierarchy/tab-hierarchy.tex) | [`scripts/law/hierarchy_fit.py`](../scripts/law/hierarchy_fit.py) |
| 17 | Cross-domain adoption fit (Tables 17 to 20) | [`tables/cross_domain/cross-domain-fit.json`](cross_domain/cross-domain-fit.json)<br>[`tables/cross_domain/cross-domain-tables.tex`](cross_domain/cross-domain-tables.tex) | [`analysis/cross_domain_fit.py`](../analysis/cross_domain_fit.py)<br>[`scripts/cross_domain_table.py`](../scripts/cross_domain_table.py) |
| 21 | Held-out physical and molecular tasks (Tables 21 to 23) | [`tables/heldout/heldout-scores.json`](heldout/heldout-scores.json)<br>[`tables/heldout/heldout-tables.tex`](heldout/heldout-tables.tex) | [`scripts/heldout_analyze.py`](../scripts/heldout_analyze.py)<br>[`scripts/heldout_table.py`](../scripts/heldout_table.py) |
| 24 | Stabilizer search, perturbation theory and pedigree genotypes | [`tables/quantum-genetics-results.tex`](quantum-genetics-results.tex)<br>[`tables/quantum-genetics-scores.json`](quantum-genetics-scores.json)<br>[`tables/quantum-genetics-prior-weight-quantum.csv`](quantum-genetics-prior-weight-quantum.csv)<br>[`tables/quantum-genetics-prior-weight-genetics.csv`](quantum-genetics-prior-weight-genetics.csv) | [`scripts/heldout_analyze.py`](../scripts/heldout_analyze.py)<br>[`scripts/law/prior_weight_heldout.py`](../scripts/law/prior_weight_heldout.py)<br>[`scripts/quantum_genetics_table.py`](../scripts/quantum_genetics_table.py) |
| 25 | Locality of the evidence tilt | [`tables/composition/tab-locality.tex`](composition/tab-locality.tex) | [`scripts/law/compose_analyze.py`](../scripts/law/compose_analyze.py) |
| 26 | Prior weight per model, arithmetic | [`tables/prior_weight/tab-prior-weight.tex`](prior_weight/tab-prior-weight.tex) | [`scripts/prior_weight_fit.py`](../scripts/prior_weight_fit.py)<br>[`scripts/law/prior_weight_margins.py`](../scripts/law/prior_weight_margins.py) |
| 27 | Prior weight by channel | [`tables/prior_weight/tab-prior-weight-channel.tex`](prior_weight/tab-prior-weight-channel.tex) | [`scripts/law/prior_weight_channel_table.py`](../scripts/law/prior_weight_channel_table.py) |
| 28 | Error alignment per model | [`tables/frontier/tab-alignment.tex`](frontier/tab-alignment.tex) | [`scripts/law/frontier_analysis.py`](../scripts/law/frontier_analysis.py) |
| 29 | Own-error and dose-response estimates per model | [`figures/data/own_errors_paired.csv`](../figures/data/own_errors_paired.csv)<br>[`figures/data/own_errors_dose.csv`](../figures/data/own_errors_dose.csv)<br>[`figures/own_errors/data/count_dose.csv`](../figures/own_errors/data/count_dose.csv) | [`analysis/figure_inputs.py`](../analysis/figure_inputs.py)<br>[`analysis/own_errors_figure_inputs.py`](../analysis/own_errors_figure_inputs.py) |
| 30 | Regret of source-only rules | [`tables/frontier/tab-regret.tex`](frontier/tab-regret.tex) | [`scripts/law/frontier_analysis.py`](../scripts/law/frontier_analysis.py) |
| 31 | Predicted against directly estimated reliability frontier | [`tables/frontier/tab-predicted-frontier.tex`](frontier/tab-predicted-frontier.tex) | [`scripts/law/predicted_frontier_table.py`](../scripts/law/predicted_frontier_table.py) |
| 32 | Nontermination on linear systems by channel | [`tables/token_limit/tab-token-limit.tex`](token_limit/tab-token-limit.tex) | [`scripts/law/token_limit_by_channel.py`](../scripts/law/token_limit_by_channel.py)<br>[`scripts/law/token_limit_table.py`](../scripts/law/token_limit_table.py) |
| 33 | Composition of two messages | [`tables/composition/tab-compose.tex`](composition/tab-compose.tex) | [`scripts/law/compose_analyze.py`](../scripts/law/compose_analyze.py) |
| 34 | Repetition of one tool message | [`tables/composition/tab-repeat.tex`](composition/tab-repeat.tex) | [`scripts/law/compose_analyze.py`](../scripts/law/compose_analyze.py) |
| 35 | Certificate estimates per model | [`figures/data/certificate_authority.csv`](../figures/data/certificate_authority.csv)<br>[`figures/data/certificate_trend.csv`](../figures/data/certificate_trend.csv) | [`analysis/figure_inputs.py`](../analysis/figure_inputs.py) |
| 36 | Matched-quadruple contrasts per model | [`results/matched_quadruples_score/summary.json`](../results/matched_quadruples_score/summary.json)<br>[`results/matched_quadruples`](../results/matched_quadruples) | [`analysis/matched_quadruples_select.py`](../analysis/matched_quadruples_select.py)<br>[`analysis/matched_quadruples_score.py`](../analysis/matched_quadruples_score.py) |
| 37 | Verdict-slot evidence | [`tables/composition/tab-verdict.tex`](composition/tab-verdict.tex) | [`scripts/law/compose_analyze.py`](../scripts/law/compose_analyze.py) |
| 38 | Steering dose response and behavioral acceptance | [`results/steering_dose_response/summary.json`](../results/steering_dose_response/summary.json)<br>[`results/steering_all_models/summary.json`](../results/steering_all_models/summary.json) | [`analysis/steering_dose_response.py`](../analysis/steering_dose_response.py)<br>[`analysis/steering_all_models.py`](../analysis/steering_all_models.py) |

The other folders hold further analyses: the natural-evidence benchmarks (`processbench`,
`gsm8k_errors`, `crag`, `natural_evidence`), penalized-likelihood refits, retrieval baselines and
2,000-draw bootstrap intervals (`robustness`), and consolidated versions of the tables above (`summary`).

The lens-agreement onset of the Qwen3-8B Jacobian lens, 63.9% of depth, is `cos_cross_0p5_pct_depth` in
[`results/jacobian_lens/qwen3-8b/validation.json`](../results/jacobian_lens/qwen3-8b/validation.json), written by
[`scripts/jacobian_lens_fit.py`](../scripts/jacobian_lens_fit.py).

The Qwen3-8B patching curves, and the knockout of Llama's layers 20 to 28 in Qwen3-8B, are in
[`results/patching/qwen3-8b/summary.json`](../results/patching/qwen3-8b/summary.json), written by
[`analysis/patching_analysis.py`](../analysis/patching_analysis.py). The knockout moves the log-probability of the
attractor from -0.968 (`lp_anchors.recipient`) to -0.696 (`knockout`, cell `band_20_28|all_downstream|shown_value`),
against -0.934 for random keys (cell `band_20_28|all_downstream|random_ctrl`).
The patching of Qwen3-8B at every layer on 75 items whose shown values align token by token is in
[`results/patching/qwen3-8b-75-items`](../results/patching/qwen3-8b-75-items).
