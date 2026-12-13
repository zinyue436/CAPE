# Data preparation

Run commands from the repository root. CAPE builds masks, ROI/crop indexes,
captions and retrieval metadata together; no separate CLAM patch export is
required for this implementation.

```bash
cp configs/real.yaml configs/real.local.yaml
# Set checkpoint/source paths and an API endpoint in the local config.
python data_preparation_script/build_database.py \
  --config configs/real.local.yaml \
  --wsi data/slides/slide_001.svs \
  --case-id SLIDE_001 --slide-id SLIDE_001 \
  --output-dir outputs
```

The database is written to `outputs/SLIDE_001/static_database/database.json`.
Use the same slide ID and WSI path in the config when asking later questions.
For a real build the CLI checks that OpenSlide can open the WSI before indexing.
For an offline interface demo, use `--config configs/default.yaml` instead.

Configure model assets as described in [models/README.md](../models/README.md).
Keep real slides and generated image/database files outside the Git index.
