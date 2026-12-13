# Evaluation

`metrics.py` evaluates close-VQA predictions using the Python standard library. Run it from the repository root after the batch runner produces `predictions.csv`:

```bash
python eval/metrics.py \
  --predictions outputs/evaluation/predictions.csv \
  --out outputs/evaluation/report.json
```

The CSV must contain `gold`, `pred`, and either `public_vqa_id` or `ID`. Optional `Broad`, `Narrow`, and `focus` columns produce grouped metrics. Other columns, including a precomputed `correct` column, are ignored. Example:

```csv
public_vqa_id,gold,pred,correct,focus
0001,A,A,0,histologic_type
0002,B,UNKNOWN,1,growth_pattern
0003,B,A,1,growth_pattern
```

For this example, accuracy is `1/3` and coverage is `2/3`. The `correct` values do not affect the result: correctness is recomputed from `gold` and `pred`.

Labels are trimmed and converted to uppercase, then compared exactly. Numeric labels and question identifiers remain strings; `01` and `1` remain distinct. A nonempty `public_vqa_id` takes precedence over `ID`. Empty identifiers, duplicate identifiers, empty or abstention gold labels, malformed rows, and a zero-row input fail with an error.

Valid prediction labels are the union of labels in `gold` and any labels passed through `--labels`. If a valid answer option does not occur in the evaluation subset's gold labels, declare it explicitly:

```bash
python eval/metrics.py \
  --predictions outputs/evaluation/predictions.csv \
  --out outputs/evaluation/report.json \
  --labels A B C D
```

For numeric MCQ options, use, for example, `--labels 1 2 3 4`. An empty prediction, `UNKNOWN` (also `ABSTAIN`, `UNANSWERED`, `NONE`, `NULL`, `N/A`, or `NA`), or a label outside the valid set counts as incorrect and reduces coverage. Free-form answers such as `Answer: A` are invalid; the runner must export the parsed option label.

The JSON report contains counts, coverage, overall accuracy (`overall_acc`, also `acc`), macro-F1, balanced accuracy (`balanced_acc`), per-class support/TP/FP/FN/precision/recall/F1, prediction status counts, and `answered_only` metrics. All rates use the range `[0, 1]`. Macro-F1 and balanced accuracy average only labels with positive gold support in the evaluated set. Abstentions contribute false negatives to their gold class. Declared labels with zero support still appear in `per_class` and can contribute false positives, but are excluded from the macro average. With no valid predictions, `answered_only.n` is zero and its aggregate metrics are `null`.

`answered_only` and grouped metrics apply the same supported-class averaging rule to their own subsets. Overall metrics always include every input row.

This evaluator scores exact close-VQA labels. Open-ended VQA needs an explicit, separately documented scoring protocol; `scripts/score_lung_agent_open_vqa.py` additionally depends on an external `open_vqa_eval.py` benchmark module and an API judge.
