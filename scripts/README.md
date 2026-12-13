# Batch inference and optional evaluation adapters

Run close VQA one question at a time with the agent's own answer:

```bash
python scripts/run_morph_lung_vqa_agent.py \
  --vqa-csv data/questions.csv \
  --manifest-csv data/slides.csv \
  --template-config configs/real.local.yaml \
  --out-root outputs/benchmark \
  --agent-query-mode question --prediction-source agent --stage all
```

The runner reuses a Stage 1 database per slide and writes `run_index.json`,
`predictions.csv`, `report.json`, `generated_configs/`, and `agent_outputs/`.
Use [eval/metrics.py](../eval/metrics.py) to recompute close-VQA metrics from
`predictions.csv`. A synthetic dry run is shown in the main README.

`--agent-query-mode open --stage agent` runs free-text questions. The optional
`--prediction-source evidence-judge` performs another model call and changes
the evaluation protocol; it is not the default close-VQA path.

`score_lung_agent_open_vqa.py` is a legacy open-VQA evaluation adapter. It
requires an external `--benchmark-root` containing `open_vqa_eval.py`, which
is not supplied in this repository. It is not a standalone implementation
of the paper's open-VQA metrics. `audit_specimen_type.py` is an optional
dataset audit utility; see its `--help` before use.
