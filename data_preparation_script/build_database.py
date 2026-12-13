#!/usr/bin/env python3
"""Build CAPE's reusable Stage 1 database from a WSI or mock configuration."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lung_wsi_agent_v2.main import main


if __name__ == "__main__":
    raise SystemExit(main(["build-db", *sys.argv[1:]]))
