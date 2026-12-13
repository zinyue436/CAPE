# CAPE: Dual-Prior Indexing and Adaptive Evidence Acquisition for Lung Whole-Slide Image Question Answering

**Coverage-Aware Pathology Exploration (CAPE)** builds a reusable index of a lung whole-slide image (WSI), then retrieves and inspects relevant regions to answer questions with traceable visual evidence.

## Quick Start (Offline Demo)

From the repository root, run the following with Python 3.10 or later.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python cape.py run-demo --config configs/default.yaml
```

The demo uses synthetic inputs and runs on CPU without a slide, model weights, or an API key. Look for `database.json`, `answer.json`, and `evidence_bank.json` under `outputs/DEMO_V2/`.

## Overview

![Comparison of WSI question-answering approaches](assets/overview.png)

- **Stage 1 — Build a two-tier index.** CAPE captions a small set of primary regions and uses tissue-context and morphology priors to retain complementary regions in a searchable candidate bank without offline captions. Both tiers link to 20× crops and 40× patches.
- **Stage 2 — Gather evidence for each question.** The agent browses the slide, searches both tiers, and inspects selected regions at higher magnification. It records supporting observations and their locations in the evidence bank. See the [method notes](docs/method.md).

## 1. Installation for Real Slides

Install the native OpenSlide library and a PyTorch build suited to your hardware, then install the additional dependencies. See [model setup](models/README.md) for CONCH and MUSK.

```bash
python -m pip install -r requirements-real.txt
```

## 2. Data Preparation

```bash
cp configs/real.yaml configs/real.local.yaml
```

Set the slide path, model paths, and devices in `configs/real.local.yaml`. Supply API credentials through environment variables. During real-slide runs, the configured VLM endpoint receives selected images and related metadata. See the [configuration guide](configs/README.md).

```bash
python data_preparation_script/build_database.py --config configs/real.local.yaml
```

## 3. Inference

```bash
python cape.py ask \
  --config configs/real.local.yaml \
  --database outputs/SLIDE_001/static_database/database.json \
  --query "What is the predominant growth pattern? Cite the supporting regions." \
  --query-mode open
```

Adjust the database path if you changed the case ID or output directory. For multiple-choice questions, include the options in the query and use `--query-mode question`. See the [batch inference guide](scripts/README.md).

## 4. Evaluation

LuPathQA contains 1,208 closed-ended and 787 open-ended questions on lung pathology WSIs. To score closed-ended predictions from a batch run:

```bash
python eval/metrics.py \
  --predictions outputs/benchmark/predictions.csv \
  --out outputs/benchmark/metrics.json \
  --labels A B C D
```

See the [evaluation guide](eval/README.md) for the scoring protocol. The [open-ended adapter](scripts/README.md) requires external evaluation code.

## Paper and Citation

Paper link and BibTeX to be added.

## License

License to be added.
