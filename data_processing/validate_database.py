#!/usr/bin/env python3
"""Inspect a Stage 1 database's schema, version and WSI QC status."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lung_wsi_agent_v2.schemas import WSIStaticDatabase


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True)
    args = parser.parse_args()
    database = WSIStaticDatabase.load_json(args.database)
    if database.db_version != "0.2.0":
        parser.error("Historical database schema: rebuild Stage 1 with this version of CAPE.")
    registry = database.slide_registry
    print(json.dumps({
        "db_version": database.db_version,
        "case_id": database.case_id,
        "slide_id": database.slide_id,
        "captioned_regions": len(database.region_caption_index),
        "inspection_units": len(database.patch_crop_inspection_index),
        "qc": registry.qc.model_dump(mode="json"),
        "qc_notes": registry.qc_notes,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
