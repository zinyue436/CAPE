"""Lazy tile read helpers for level-0 coordinate indexing."""

from __future__ import annotations

import logging
from typing import Any, Mapping

from PIL import Image

from lung_wsi_agent_v2.config import MagnificationLevelConfig

logger = logging.getLogger(__name__)

ASSUMED_OBJECTIVE_POWER = 40.0


def compute_level0_tile_size(reader: Any, level_config: MagnificationLevelConfig) -> int:
    """Resolve the level-0 crop edge length for one magnification level."""
    if level_config.level0_tile_size is not None:
        return max(1, int(level_config.level0_tile_size))

    objective_power = getattr(reader, "objective_power", None)
    if objective_power is None:
        mpp_x = getattr(reader, "mpp_x", None)
        objective_power = 10.0 / float(mpp_x) if mpp_x is not None else ASSUMED_OBJECTIVE_POWER

    return max(
        1,
        round(level_config.tile_size * float(objective_power) / float(level_config.target_magnification)),
    )


def read_tile_image(reader: Any, row: Mapping[str, Any]) -> Image.Image:
    """Read one tile from the WSI and optionally resize to model input size."""
    image = reader.read_region(
        x=int(row["x"]),
        y=int(row["y"]),
        level=int(row.get("openslide_level", 0)),
        width=int(row["width"]),
        height=int(row["height"]),
    ).convert("RGB")
    output_width = int(row.get("output_width", row["width"]))
    output_height = int(row.get("output_height", row["height"]))
    if image.size != (output_width, output_height):
        image = image.resize((output_width, output_height), Image.Resampling.LANCZOS)
    return image
