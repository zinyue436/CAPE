"""Multi-resolution WSI tile indexing for v2."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from PIL import Image

from lung_wsi_agent_v2.config import AppConfig, MagnificationLevelConfig
from lung_wsi_agent_v2.wsi.tile_image import compute_level0_tile_size, read_tile_image

logger = logging.getLogger(__name__)

LEVEL_NAMES = ("low", "mid", "high")
OUTPUT_COLUMNS = [
    "tile_id",
    "case_id",
    "level_name",
    "openslide_level",
    "target_magnification",
    "estimated_magnification",
    "x",
    "y",
    "width",
    "height",
    "output_width",
    "output_height",
    "downsample",
    "image_path",
    "tissue_ratio",
    "artifact_ratio",
    "keep_tile",
]
FIVE_GB = 5 * 1024**3


def build_tissue_mask(thumbnail: Image.Image, config: AppConfig) -> np.ndarray:
    """Build and save a binary tissue mask from a WSI thumbnail."""
    hsv = np.asarray(thumbnail.convert("HSV"))
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    mask = (saturation > config.runtime.tissue_saturation_threshold) & (
        value < config.runtime.tissue_value_threshold
    )
    binary_mask = (mask.astype(np.uint8) * 255)
    output_path = config.static_database_dir / "tissue_mask.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(binary_mask, mode="L").save(output_path)
    return binary_mask


class MultiResolutionTileIndexer:
    """Build a multi-resolution tile index with optional tile extraction."""

    def __init__(
        self,
        reader: Any,
        config: AppConfig,
        tissue_mask: Optional[np.ndarray] = None,
        artifact_mask: Optional[np.ndarray] = None,
    ) -> None:
        self.reader = reader
        self.config = config
        self.tissue_mask = tissue_mask
        self.artifact_mask = artifact_mask
        self.output_dir = Path(config.output_dir)
        self.tile_index_path: Optional[Path] = None

    def build_index(self, case_id: str) -> pd.DataFrame:
        """Build and save a multi-resolution tile index."""
        if self.config.runtime.tile_read_mode == "level0_resized":
            rows = self._build_level0_resized_rows(case_id)
        else:
            rows = self._build_pyramid_rows(case_id)

        tile_index = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
        if self.config.runtime.save_tiles:
            tile_index = self._save_tiles(tile_index=tile_index, case_id=case_id)

        case_output_dir = self.config.static_database_dir
        case_output_dir.mkdir(parents=True, exist_ok=True)
        self.tile_index_path = case_output_dir / "tile_index.csv"
        tile_index.to_csv(self.tile_index_path, index=False)
        return tile_index

    def _build_level0_resized_rows(self, case_id: str) -> list[dict[str, Any]]:
        """Index tiles on a level-0 grid; read and resize lazily."""
        slide_width, slide_height = self.reader.slide_dimensions
        objective_power = self.reader.objective_power
        estimated_mag_level0 = float(objective_power) if objective_power is not None else None
        rows: list[dict[str, Any]] = []

        for level_name in LEVEL_NAMES:
            level_config = self._level_config(level_name)
            level0_tile_size = compute_level0_tile_size(self.reader, level_config)
            step = self._tile_step(level0_tile_size)
            output_size = int(level_config.tile_size)
            for y in range(0, slide_height, step):
                for x in range(0, slide_width, step):
                    width = min(level0_tile_size, slide_width - x)
                    height = min(level0_tile_size, slide_height - y)
                    if width <= 0 or height <= 0:
                        continue
                    tissue_ratio = self._tile_tissue_ratio(x=x, y=y, width=width, height=height, downsample=1.0)
                    artifact_ratio = self._tile_artifact_ratio(x=x, y=y, width=width, height=height, downsample=1.0)
                    rows.append(
                        {
                            "tile_id": f"{case_id}_{level_name}_{x}_{y}",
                            "case_id": case_id,
                            "level_name": level_name,
                            "openslide_level": 0,
                            "target_magnification": float(level_config.target_magnification),
                            "estimated_magnification": float(
                                estimated_mag_level0
                                if estimated_mag_level0 is not None
                                else level_config.target_magnification
                            ),
                            "x": int(x),
                            "y": int(y),
                            "width": int(width),
                            "height": int(height),
                            "output_width": output_size,
                            "output_height": output_size,
                            "downsample": 1.0,
                            "image_path": None,
                            "tissue_ratio": float(tissue_ratio),
                            "artifact_ratio": float(artifact_ratio),
                            "keep_tile": self._keep_tile(tissue_ratio=tissue_ratio, artifact_ratio=artifact_ratio),
                        }
                    )
        return rows

    def _build_pyramid_rows(self, case_id: str) -> list[dict[str, Any]]:
        """Index tiles on selected OpenSlide pyramid levels."""
        rows: list[dict[str, Any]] = []
        for level_name in LEVEL_NAMES:
            level_config = self._level_config(level_name)
            openslide_level, estimated_mag, downsample = self._select_openslide_level(
                level_name=level_name,
                target_magnification=float(level_config.target_magnification),
            )
            level_width, level_height = self.reader.level_dimensions[openslide_level]
            tile_size = int(level_config.tile_size)
            step = self._tile_step(tile_size)
            for y_level in range(0, level_height, step):
                for x_level in range(0, level_width, step):
                    width = min(tile_size, level_width - x_level)
                    height = min(tile_size, level_height - y_level)
                    if width <= 0 or height <= 0:
                        continue
                    x_level0 = int(round(x_level * downsample))
                    y_level0 = int(round(y_level * downsample))
                    tissue_ratio = self._tile_tissue_ratio(
                        x=x_level0,
                        y=y_level0,
                        width=width,
                        height=height,
                        downsample=downsample,
                    )
                    artifact_ratio = self._tile_artifact_ratio(
                        x=x_level0,
                        y=y_level0,
                        width=width,
                        height=height,
                        downsample=downsample,
                    )
                    rows.append(
                        {
                            "tile_id": f"{case_id}_{level_name}_{x_level0}_{y_level0}",
                            "case_id": case_id,
                            "level_name": level_name,
                            "openslide_level": openslide_level,
                            "target_magnification": float(level_config.target_magnification),
                            "estimated_magnification": float(estimated_mag),
                            "x": x_level0,
                            "y": y_level0,
                            "width": width,
                            "height": height,
                            "output_width": width,
                            "output_height": height,
                            "downsample": float(downsample),
                            "image_path": None,
                            "tissue_ratio": float(tissue_ratio),
                            "artifact_ratio": float(artifact_ratio),
                            "keep_tile": self._keep_tile(tissue_ratio=tissue_ratio, artifact_ratio=artifact_ratio),
                        }
                    )
        return rows

    def _level_config(self, level_name: str) -> MagnificationLevelConfig:
        """Return config for one level."""
        return self.config.magnification_levels[level_name]

    def _tile_step(self, tile_size: int) -> int:
        """Return tile stride."""
        overlap = int(self.config.runtime.tile_overlap)
        if overlap >= tile_size:
            return tile_size
        return max(1, tile_size - overlap)

    def _select_openslide_level(self, level_name: str, target_magnification: float) -> tuple[int, float, float]:
        """Select the closest OpenSlide level for a target magnification."""
        downsamples = [float(value) for value in self.reader.level_downsamples]
        level_count = int(self.reader.level_count)
        objective_power = self.reader.objective_power
        if objective_power is not None:
            estimated_magnifications = [float(objective_power) / downsample for downsample in downsamples]
            openslide_level = min(
                range(level_count),
                key=lambda index: abs(estimated_magnifications[index] - target_magnification),
            )
            estimated_magnification = estimated_magnifications[openslide_level]
        else:
            target_downsample = {"low": 4.0, "mid": 2.0, "high": 1.0}[level_name]
            openslide_level = min(range(level_count), key=lambda index: abs(downsamples[index] - target_downsample))
            estimated_magnification = 40.0 / downsamples[openslide_level]
        return openslide_level, float(estimated_magnification), float(downsamples[openslide_level])

    def _tile_tissue_ratio(self, x: int, y: int, width: int, height: int, downsample: float) -> float:
        """Compute tissue fraction in projected thumbnail coordinates."""
        return self._tile_mask_ratio(
            mask=self.tissue_mask,
            x=x,
            y=y,
            width=width,
            height=height,
            downsample=downsample,
            default=1.0,
        )

    def _tile_artifact_ratio(self, x: int, y: int, width: int, height: int, downsample: float) -> float:
        """Compute artifact fraction in projected thumbnail coordinates."""
        return self._tile_mask_ratio(
            mask=self.artifact_mask,
            x=x,
            y=y,
            width=width,
            height=height,
            downsample=downsample,
            default=0.0,
        )

    def _tile_mask_ratio(
        self,
        *,
        mask: Optional[np.ndarray],
        x: int,
        y: int,
        width: int,
        height: int,
        downsample: float,
        default: float,
    ) -> float:
        """Compute fraction of a thumbnail-space mask covered by one tile."""
        if mask is None:
            return default
        if mask.ndim == 3:
            mask = mask[:, :, 0]
        mask_height, mask_width = mask.shape[:2]
        slide_width, slide_height = self.reader.slide_dimensions
        scale_x = mask_width / slide_width
        scale_y = mask_height / slide_height
        x1 = x + int(round(width * downsample))
        y1 = y + int(round(height * downsample))
        mask_x0 = max(0, min(mask_width, int(np.floor(x * scale_x))))
        mask_y0 = max(0, min(mask_height, int(np.floor(y * scale_y))))
        mask_x1 = max(0, min(mask_width, int(np.ceil(x1 * scale_x))))
        mask_y1 = max(0, min(mask_height, int(np.ceil(y1 * scale_y))))
        if mask_x1 <= mask_x0 or mask_y1 <= mask_y0:
            return 0.0
        region = mask[mask_y0:mask_y1, mask_x0:mask_x1]
        if region.size == 0:
            return 0.0
        return float(np.mean(region > 0))

    def _keep_tile(self, *, tissue_ratio: float, artifact_ratio: float) -> bool:
        """Return whether a tile is tissue-rich and below the artifact threshold."""
        return bool(tissue_ratio > self.config.runtime.min_tissue_ratio and artifact_ratio <= self.config.runtime.max_artifact_ratio)

    def _save_tiles(self, tile_index: pd.DataFrame, case_id: str) -> pd.DataFrame:
        """Save kept tiles if configured."""
        kept_tiles = tile_index[tile_index["keep_tile"]].copy()
        estimate = self._estimate_png_bytes(kept_tiles)
        if estimate > FIVE_GB and not self.config.runtime.confirm_save_tiles:
            return tile_index
        for index, row in kept_tiles.iterrows():
            level_name = str(row["level_name"])
            tile_dir = self.config.static_database_dir / "tiles" / level_name
            tile_dir.mkdir(parents=True, exist_ok=True)
            image_path = tile_dir / f"{row['tile_id']}.png"
            read_tile_image(self.reader, row).save(image_path)
            tile_index.at[index, "image_path"] = str(image_path)
        return tile_index

    def _estimate_png_bytes(self, tile_index: pd.DataFrame) -> float:
        """Estimate tile PNG disk usage."""
        if tile_index.empty:
            return 0.0
        widths = tile_index.get("output_width", tile_index["width"]).astype(float)
        heights = tile_index.get("output_height", tile_index["height"]).astype(float)
        raw_rgb_bytes = (widths * heights * 3.0).sum()
        return float(raw_rgb_bytes * 0.35)
