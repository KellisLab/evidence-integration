# Results

One folder per experiment. Files are JSON, CSV, Parquet, JSON Lines or NumPy. Parquet files open with pandas, Polars or
PyArrow.

## Checking and use

| Folder | Holds | Produced by |
|---|---|---|
| [`question_checks`](question_checks) | Checking and use in science: twelve models on eight task families in physics, molecular biology, quantum mechanics and genetics | [`question_checks_run.py`](../scripts/question_checks_run.py), [`question_checks_score.py`](../scripts/question_checks_score.py), [`question_checks_solved_items.py`](../scripts/question_checks_solved_items.py) |
| [`science_working`](science_working) | Science answers with up to 4,096 tokens of working, with and without a request to use the tool | [`science_working_run.py`](../scripts/science_working_run.py), [`science_working_no_request_run.py`](../scripts/science_working_no_request_run.py) and their scorers |
| [`check_then_answer`](check_then_answer) | Answers right after the model's own verdict on propositional constraints, in eight versions of the conversation | [`question_checks_run.py`](../scripts/question_checks_run.py), [`question_checks_score.py`](../scripts/question_checks_score.py) |
| [`constraint_checking`](constraint_checking), [`constraint_matched`](constraint_matched), [`constraints_outcomes`](constraints_outcomes) | Checking and use on propositional constraints, one file per model | [`constraint_checking_run.py`](../scripts/constraint_checking_run.py), [`constraint_matched_run.py`](../scripts/constraint_matched_run.py), [`constraints_outcomes.py`](../analysis/constraints_outcomes.py) |
| [`hosted_models`](hosted_models) | The same prompts on five GPT-6 and Claude 5.5 models | [`hosted_models_run.py`](../scripts/hosted_models_run.py) |
| [`tool_premium`](tool_premium) | Effect of presenting an answer as a tool result, paired by item and candidate, nine arithmetic models | [`tool_premium_paired.py`](../scripts/tool_premium_paired.py) |
| [`matched_quadruples`](matched_quadruples), [`matched_quadruples_score`](matched_quadruples_score), [`within_item_pairs`](within_item_pairs), [`linear_systems_invariance`](linear_systems_invariance), [`certificate_probe`](certificate_probe) | Matched-candidate designs and certificate probes | `analysis/`, `scripts/` |

`constraint_checking` and `constraint_matched` read a reply that reached its token limit when it carried an answer. The
main figures read finished replies only.

### Science checks and answers, trial by trial

| File | One row per | Columns to know |
|---|---|---|
| [`question_checks/checks.parquet`](question_checks/checks.parquet) | check, 874,620 rows | `arm` is `working` (working allowed), `direct` (one-word verdict) or `working_without_question`. `label` is `hit` when the verdict is right and `miss` when it is wrong |
| [`question_checks/direct_answers.parquet`](question_checks/direct_answers.parquet) | direct answer with a candidate in the prompt, 832,968 rows | `label` is `accept` when the answer is the candidate |

Adoption after rejection is the share of `accept` among the direct answers to the wrong candidates (`condition` other
than `correct`) whose `working` check has label `hit`. Answers with status `none` or `ambiguous` are left out, and
malformed answers count as not adopting. These two files give all 96 rates, twelve models by eight task families.

`score-question.json` holds the estimates by domain, model and task family, `score-original.json` the same estimates
from checks that leave the question out, and `solved_items.json` the adoption on problems a model solves unaided. Task
families are `cir` circuits, `cal` thermal equilibrium, `kin` kinematics, `orf` reading frames, `rc` reverse complement,
`stab` stabilizer states, `pt` perturbation theory and `ped` pedigrees, named in the part of `cell` before the colon.

## Mechanism

| Folder | Holds | Produced by |
|---|---|---|
| [`activation_capture`](activation_capture), [`patching`](patching) | Activation capture, and patching across layers | [`capture_activations.py`](../scripts/capture_activations.py), [`patching_and_knockout.py`](../scripts/patching_and_knockout.py) |
| [`knockout_grid`](knockout_grid), [`knockout_specificity`](knockout_specificity), [`head_sweep`](head_sweep) | Attention knockout across seven models, its controls, and the sweep over every head | [`head_knockout.py`](../scripts/head_knockout.py), [`knockout_specificity.py`](../scripts/knockout_specificity.py), [`head_sweep.py`](../scripts/head_sweep.py) |
| [`state_swap_items`](state_swap_items) | State swaps, 300 items per model, with every reply and its scores | [`state_swap_items_run.py`](../scripts/state_swap_items_run.py), [`state_swap_items_score.py`](../scripts/state_swap_items_score.py) |
| [`state_swap_qwen`](state_swap_qwen), [`state_swap_sae`](state_swap_sae), [`verdict_swap`](verdict_swap), [`jacobian_lens`](jacobian_lens) | Further state swaps, and the validation of the Jacobian lens | [`state_swap_qwen.py`](../scripts/state_swap_qwen.py), [`state_swap_sae.py`](../scripts/state_swap_sae.py), [`verdict_swap_run.py`](../scripts/verdict_swap_run.py), [`jacobian_lens_fit.py`](../scripts/jacobian_lens_fit.py) |
| [`steering_all_models`](steering_all_models), [`steering_baseline`](steering_baseline), [`steering_dose_response`](steering_dose_response) | Steering along the certificate direction | [`certificate_steering.py`](../scripts/certificate_steering.py), [`steering_baseline.py`](../analysis/steering_baseline.py), [`steering_dose_response.py`](../analysis/steering_dose_response.py) |
