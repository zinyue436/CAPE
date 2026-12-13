"""Structured local cell-feature extraction for inspection units."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image

from lung_wsi_agent_v2.config import AppConfig
from lung_wsi_agent_v2.schemas import VisualUnit
from lung_wsi_agent_v2.wsi.reader import WSIReader


class CellFeatureExtractor(Protocol):
    """Protocol for structured, non-text local feature extraction."""

    def extract_features(self, unit: VisualUnit, config: AppConfig) -> dict[str, float]:
        """Return numeric features for one crop/patch inspection unit."""


class NoOpCellFeatureExtractor:
    """Default extractor used when no cell-level model is configured."""

    def extract_features(self, unit: VisualUnit, config: AppConfig) -> dict[str, float]:
        """Return no cell-level features."""
        return {}


class StarDistCellFeatureExtractor:
    """40x StarDist nuclei morphometrics, stored as numeric feature fields only."""

    def __init__(self, config: AppConfig) -> None:
        self.model_name = config.runtime.stardist.model_name
        self.downsample_factor = config.runtime.stardist.downsample_factor
        self.gpu = config.runtime.stardist.gpu
        self.fail_open = config.runtime.fail_open
        self._model = None
        self._reader_cache: dict[str, WSIReader] = {}

    def extract_features(self, unit: VisualUnit, config: AppConfig) -> dict[str, float]:
        """Return StarDist features for 40x patch units; 20x crops are intentionally skipped."""
        if unit.unit_type != "patch" or float(unit.magnification) < 30.0:
            return {}
        try:
            image = self._load_unit_image(unit, config)
            return self._features_from_image(image)
        except Exception:
            if not self.fail_open:
                raise
            return {
                "stardist_segmentation_success": 0.0,
                "stardist_downsample_factor": float(self.downsample_factor),
            }

    def _load_unit_image(self, unit: VisualUnit, config: AppConfig) -> Image.Image:
        """Load an inspection unit image from a saved tile or lazy crop pointer."""
        if unit.image_path and Path(unit.image_path).is_file():
            return Image.open(unit.image_path).convert("RGB")
        if unit.lazy_crop is None:
            raise RuntimeError(f"StarDist feature extraction needs image_path or lazy_crop for {unit.unit_id}")

        pointer = unit.lazy_crop
        reader = self._reader_cache.get(pointer.wsi_path)
        if reader is None:
            reader = WSIReader(pointer.wsi_path, force_mock=bool(config.mock_mode))
            self._reader_cache[pointer.wsi_path] = reader
        bbox = pointer.level0_bbox
        level = int(pointer.openslide_level)
        downsample = float(reader.level_downsamples[level]) if reader.level_downsamples else 1.0
        width = max(1, int(round(bbox.width / downsample)))
        height = max(1, int(round(bbox.height / downsample)))
        image = reader.read_region(bbox.x, bbox.y, level, width, height).convert("RGB")
        if pointer.output_size and image.size != (pointer.output_size, pointer.output_size):
            image = image.resize((pointer.output_size, pointer.output_size), Image.Resampling.LANCZOS)
        return image

    def _features_from_image(self, image: Image.Image) -> dict[str, float]:
        """Run StarDist and compute the same numeric proxies used in the old 40x path."""
        labels = self._predict_labels(image)
        return self._features_from_labels(labels)

    def _predict_labels(self, image: Image.Image) -> np.ndarray:
        """Run pretrained StarDist on a 2x-downsampled 40x image."""
        from csbdeep.utils import normalize  # type: ignore

        rgb = np.asarray(image.convert("RGB"))
        height, width = rgb.shape[:2]
        ds = max(1, int(self.downsample_factor))
        model_height = max(1, height // ds)
        model_width = max(1, width // ds)
        if ds > 1:
            model_image = Image.fromarray(rgb).resize((model_width, model_height), Image.Resampling.BILINEAR)
            rgb = np.asarray(model_image)
        labels, _ = self._load_model().predict_instances(normalize(rgb, 1, 99.8, axis=(0, 1)))
        return labels.astype(np.int32)

    def _load_model(self):
        """Load the optional StarDist pretrained model lazily."""
        if self._model is not None:
            return self._model
        if self.gpu is not None:
            os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(self.gpu))
        from stardist.models import StarDist2D  # type: ignore

        self._model = StarDist2D.from_pretrained(self.model_name)
        return self._model

    def _features_from_labels(self, labels: np.ndarray) -> dict[str, float]:
        """Compute nuclei-count, area, variation, and review-priority proxies."""
        from skimage.measure import regionprops  # type: ignore

        props = regionprops(labels)
        nuclei_count = len(props)
        base = {
            "stardist_segmentation_success": 1.0,
            "stardist_downsample_factor": float(self.downsample_factor),
            "stardist_model_2d_versatile_he": 1.0 if self.model_name == "2D_versatile_he" else 0.0,
            "stardist_nuclei_count": float(nuclei_count),
        }
        if nuclei_count == 0:
            base.update(
                {
                    "stardist_mean_nucleus_area_px": 0.0,
                    "stardist_nuclear_area_cv": 0.0,
                    "stardist_nuclear_area_fraction": 0.0,
                    "stardist_large_nucleus_count_proxy": 0.0,
                    "stardist_tile_review_priority_score": 0.0,
                    "stardist_nuclear_variation_score": 0.0,
                    "stardist_nuclear_variation_level_code": 0.0,
                }
            )
            return base

        areas = np.asarray([prop.area for prop in props], dtype=float)
        median_area = float(np.median(areas))
        area_cv = float(areas.std() / (areas.mean() + 1e-6))
        nuclear_area_fraction = float(areas.sum() / max(1.0, float(labels.shape[0] * labels.shape[1])))
        large_nuclei = int((areas > 2.5 * median_area).sum()) if median_area > 0 else 0
        priority_score = float(np.clip(area_cv * 0.5 + (large_nuclei / max(1, nuclei_count)) * 2.0, 0.0, 1.0))

        base.update(
            {
                "stardist_mean_nucleus_area_px": round(float(areas.mean()), 6),
                "stardist_nuclear_area_cv": round(area_cv, 6),
                "stardist_nuclear_area_fraction": round(nuclear_area_fraction, 6),
                "stardist_large_nucleus_count_proxy": float(large_nuclei),
                "stardist_tile_review_priority_score": round(priority_score, 6),
                "stardist_nuclear_variation_score": round(priority_score, 6),
                "stardist_nuclear_variation_level_code": _variation_level_code(priority_score, nuclei_count),
            }
        )
        return base


def _variation_level_code(score: float, nuclei_count: int) -> float:
    """Numeric encoding of old high-mag variation bins: unclear/low/moderate/high."""
    if nuclei_count < 5:
        return 0.0
    if score < 0.20:
        return 0.25
    if score < 0.45:
        return 0.50
    return 1.0
