# Extractor conformance fixtures, version 1

Named test cases for the answer forms reported in https://github.com/stanford-crfm/helm/issues/4398. Each line of a
class file is one published instance from the public HELM outputs (gs://crfm-helm-public) whose output states an
answer in a form that the scenario's metric does not score as stated. `test_extractor_fixtures.py` in the parent
folder runs HELM's own metric functions over every case.

## Classes

| Class | Leaderboard (release) | Metric | Form | Cases |
|---|---|---|---|---|
| `boxed_letter` | Capabilities (v1.15.0), MMLU-Pro | `extract_answer` | the output ends with `\boxed{X}` | 512 |
| `answer_is_variants` | Capabilities (v1.15.0), MMLU-Pro | `extract_answer` | "the answer is" followed by a colon, a line break or bold markup before the letter | 142 |
| `answer_colon` | Capabilities (v1.15.0), MMLU-Pro | `extract_answer` | "Answer: X" | 10 |
| `last_vs_first_statement` | Capabilities (v1.15.0), MMLU-Pro | `extract_answer` | the first "answer is X" is read while the output ends on one firm statement of a different option (70 cases where that final option is correct, 13 where it is wrong and the published score is 1) | 83 |
| `trailing_zero_number` | Lite (v1.13.0), GSM8K | `final_number_exact_match` | the final number is the reference with trailing zeros ("57.00" for 57) | 797 |
| `answer_then_continues` | Lite (v1.13.0), GSM8K | `final_number_exact_match` | "The answer is N." with N equal to the reference, then more text whose last number is read | 119 |
| `comma_read_as_number` | Lite (v1.13.0), GSM8K | `final_number_exact_match` | the last match of the number pattern is a lone comma (the case in issue 4337) | 30 |
| `trailing_punctuation` | Classic (v0.4.0) multiple choice; SEA-HELM (v1.2.0) NLR and LINDSEA | `exact_match` | the option letter or label followed at once by a mark: "C.", "A,", "C:", "A (" and a few others | 6,043 (Classic 390, SEA-HELM 5,653) |
| `label_then_line_break` | SEA-HELM (v1.2.0) LINDSEA | `exact_match` | the label, a line break, then more text | 87 |
| `label_then_explanation` | Lite (v1.13.0), LegalBench | `quasi_exact_match` | the label followed by a comma, period or colon and an explanation | 2,761 |

10,584 cases in all. `extract_answer` is scored as `GPQAChainOfThoughtMetric` scores it: 1 if the extracted letter is
the correct option.

## Fields

| Field | Meaning |
|---|---|
| `case` | class name and a four digit number |
| `leaderboard`, `release` | the HELM project in the bucket and the leaderboard release the run is listed in |
| `suite`, `run` | the run's folder: `gs://crfm-helm-public/{leaderboard}/benchmark_output/runs/{suite}/{run}/` |
| `instance_id`, `train_trial_index` | the instance in that run's `display_predictions.json` (unperturbed) |
| `metric` | the metric whose score is published for the instance |
| `reference` | the correct answer as the metric compares it: the option letter (MMLU-Pro, Classic), the final number of the reference solution (GSM8K), the reference text (LegalBench, SEA-HELM) |
| `output` | the published output, cut as `output_cut` says |
| `output_cut` | `full`: the whole output. `tail`: the last 300 characters. `head`: the first 120 characters. `windows_and_tail`: short windows around each place the metric or the stated answer reads, then the last 300 characters, joined by ` [...] ` |
| `published_score` | the score published for the instance |
| `stated_answer` | the answer the output states |
| `score_as_stated` | the score when the stated answer is read |

Every cut keeps the metric's verdict: the metric gives the same score on `output` as on the full published output,
and `output` contains the stated answer. The full output is in the run's `display_predictions.json`; one
Capabilities run (Gemini 1.5 Pro 002) has no `display_predictions.json` in the bucket, and its outputs come from
`scenario_state.json` and its scores from `per_instance_stats.json`.

## Scope

Cases come from the published runs behind issue 4398. Outputs that offer two options, hedge, reconsider or are cut
mid statement are not included, and GSM8K outputs that go on to correct or re-derive their answer after stating it
are left out. The issue's run setting, output budget and instance set items have no output form to test and are not
part of this set.

## Updating

When a metric change makes a class score as stated, remove the class from `OPEN_CLASSES` in
`test_extractor_fixtures.py`. When a new release is scored, a new version of this set can add its cases under the
same class names.
