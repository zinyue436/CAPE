# Model setup

CAPE uses pretrained models for ROI selection, concept retrieval, and visual
observations. The model adapters remain in `lung_wsi_agent_v2/models/` and
`lung_wsi_agent_v2/stage1/`. This directory documents model setup; CAPE does not
train these models, and model weights are not included in the repository.

## Local files

Acquire the model files and source code under their respective access terms.
A suggested local layout is:

```text
checkpoints/
├── conch.bin
├── musk.safetensors
└── tokenizer.spm
third_party/
└── MUSK/
```

Set the paths explicitly in a local configuration copied from the real-slide
example:

```yaml
runtime:
  concept_scorer: conch
  roi_selector: musk_conch
  conch:
    checkpoint_path: checkpoints/conch.bin
    device: cuda:0
  musk:
    checkpoint_path: checkpoints/musk.safetensors
    tokenizer_path: checkpoints/tokenizer.spm
    source_root: third_party/MUSK
    device: cuda:0
```

Paths are resolved from the working directory. Run commands from the repository
root, or use absolute paths in your local configuration.

## CONCH

Install CONCH from its external source, including its own dependencies. The
runtime imports `conch.open_clip_custom`; installing CAPE's `real` extra alone
does not supply this package or its checkpoint. The configured model name is
`conch_ViT-B-16`.

CONCH provides concept similarities and retrieval cues. These scores guide
navigation and are not visual confirmation of a diagnosis.

## MUSK

Install the dependencies required by the external MUSK implementation and obtain
its compatible model checkpoint and SentencePiece tokenizer. `source_root` must
identify either a checkout containing `MUSK/modeling.py` and `MUSK/utils.py`
(lowercase `musk/` is also supported), or the package directory itself.

MUSK ranks tissue/QC-filtered ROI candidates by suspiciousness. CAPE retains
spatially diverse representative regions from this ranking.

## Vision-language model

Set `runtime.vlm.model` and `runtime.vlm.base_url` for your compatible endpoint.
For the guided planner, also set `stage2.planner_model` and
`stage2.planner_base_url`. Supply credentials through `OPENAI_API_KEY` or
`DASHSCOPE_API_KEY`; leave API-key fields unset in shared configuration files.

The visual model captions selected regions in Stage 1 and can inspect images
for a specific question in Stage 2. The planner chooses among validated actions
and may submit a supported final decision.

## Optional cell features

Install `python -m pip install -e '.[cells]'` and set
`runtime.cell_feature_extractor: stardist` to attach nuclei morphometrics to
primary-ROI 40x patches. StarDist uses its `2D_versatile_he` pretrained model by
default. This feature is optional and is disabled in the standard configuration.
