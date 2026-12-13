# Database inspection

The reusable reader and indexing code lives in `lung_wsi_agent_v2/wsi/` and
`lung_wsi_agent_v2/stage1/`. Inspect an exported database before inference:

```bash
python data_processing/validate_database.py \
  --database outputs/SLIDE_001/static_database/database.json
```

This validates the serialized schema/version and prints region counts and QC.
It does not certify model predictions or verify every referenced image. For
real experiments, check the QC comments for reader fallback and ensure the
source WSI and referenced paths still exist. Databases store local paths;
moving only `database.json` does not move its images or make it portable.
