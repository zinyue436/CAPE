"""Pathology image pyramid construction for Stage 1."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from lung_wsi_agent_v2.config import AppConfig
from lung_wsi_agent_v2.io import ensure_dir
from lung_wsi_agent_v2.schemas import (
    BoundingBox,
    LazyCropPointer,
    QCArtifactInfo,
    TissueMaskSummary,
    VisualUnit,
)


@dataclass(frozen=True)
class PyramidBuildResult:
    """Outputs from pyramid construction."""

    slide_width: int
    slide_height: int
    thumbnail_path: Path
    tissue_mask_path: Path
    tile_index_path: Path
    tissue: TissueMaskSummary
    qc: QCArtifactInfo
    thumbnail_unit: VisualUnit
    roi_units: list[VisualUnit]
    crop_units: list[VisualUnit]
    patch_units: list[VisualUnit]


def _mock_dimensions() -> tuple[int, int]:
    """Return deterministic mock slide dimensions."""
    return 8192, 6144


def _resolve_dimensions(config: AppConfig) -> tuple[int, int]:
    """Resolve slide dimensions from image metadata or mock fallback."""
    if config.mock_mode or not Path(config.wsi_path).exists():
        return _mock_dimensions()
    try:
        with Image.open(config.wsi_path) as image:
            return int(image.width), int(image.height)
    except Exception:
        return _mock_dimensions()


def _save_mock_thumbnail(path: Path, size: tuple[int, int]) -> None:
    """Save a deterministic thumbnail-like image."""
    path.parent.mkdir(parents=True, exist_ok=True)
    width, height = size
    image = Image.new("RGB", size, (238, 236, 232))
    draw = ImageDraw.Draw(image)
    draw.ellipse((int(width * 0.08), int(height * 0.12), int(width * 0.88), int(height * 0.82)), fill=(217, 162, 185))
    draw.ellipse((int(width * 0.28), int(height * 0.20), int(width * 0.74), int(height * 0.70)), fill=(176, 96, 142))
    draw.rectangle((int(width * 0.53), int(height * 0.42), int(width * 0.68), int(height * 0.55)), fill=(142, 78, 111))
    image.save(path)


def _save_mock_tissue_mask(path: Path, size: tuple[int, int]) -> None:
    """Save a deterministic tissue mask image."""
    path.parent.mkdir(parents=True, exist_ok=True)
    width, height = size
    image = Image.new("L", size, 0)
    draw = ImageDraw.Draw(image)
    draw.ellipse((int(width * 0.08), int(height * 0.12), int(width * 0.88), int(height * 0.82)), fill=255)
    image.save(path)


def _make_crop_pointer(config: AppConfig, bbox: BoundingBox, magnification: float, output_size: int | None) -> LazyCropPointer:
    """Build a lazy crop pointer."""
    return LazyCropPointer(
        wsi_path=config.wsi_path,
        level0_bbox=bbox,
        target_magnification=magnification,
        output_size=output_size,
        openslide_level=0,
    )


def _candidate_roi_boxes(slide_width: int, slide_height: int, roi_size: int, max_rois: int) -> list[BoundingBox]:
    """Create deterministic candidate ROI boxes across the tissue area."""
    anchors = [
        (0.18, 0.22),
        (0.42, 0.30),
        (0.62, 0.48),
        (0.30, 0.62),
        (0.70, 0.24),
        (0.52, 0.70),
        (0.14, 0.52),
    ]
    if max_rois > len(anchors):
        grid_count = max_rois - len(anchors)
        grid_side = max(1, int(grid_count ** 0.5) + 1)
        for row in range(grid_side):
            for col in range(grid_side):
                if len(anchors) >= max_rois:
                    break
                frac_x = 0.10 + 0.80 * (col + 0.5) / grid_side
                frac_y = 0.10 + 0.80 * (row + 0.5) / grid_side
                point = (round(frac_x, 4), round(frac_y, 4))
                if point not in anchors:
                    anchors.append(point)
            if len(anchors) >= max_rois:
                break
    boxes: list[BoundingBox] = []
    size = min(roi_size, slide_width, slide_height)
    for frac_x, frac_y in anchors[:max_rois]:
        x = min(max(0, int(slide_width * frac_x)), max(0, slide_width - size))
        y = min(max(0, int(slide_height * frac_y)), max(0, slide_height - size))
        boxes.append(BoundingBox(x=x, y=y, width=size, height=size))
    return boxes


def _roi_candidate_pool_size(config: AppConfig) -> int:
    """Return the model-agnostic tissue/QC-passing ROI scoring budget."""
    configured = config.stage1.roi_candidate_pool_size
    if configured is None:
        configured = config.stage1.conch_candidate_pool_size
    return max(config.stage1.max_candidate_rois, int(configured))


def _patch_boxes_for_crops(crop_boxes: list[BoundingBox], patch_size: int, count: int) -> list[BoundingBox]:
    """Create representative high-power patch boxes inside selected crops."""
    offsets = [
        (0.50, 0.50),
        (0.20, 0.20),
        (0.80, 0.20),
        (0.20, 0.80),
        (0.80, 0.80),
    ]
    boxes: list[BoundingBox] = []
    if not crop_boxes or count <= 0:
        return boxes
    seen: set[tuple[int, int, int, int]] = set()
    offset_round = 0
    while len(boxes) < count:
        added = False
        frac_x, frac_y = offsets[offset_round % len(offsets)]
        for crop in crop_boxes:
            if len(boxes) >= count:
                break
            size = min(patch_size, crop.width, crop.height)
            max_dx = max(0, crop.width - size)
            max_dy = max(0, crop.height - size)
            x = crop.x + min(max(0, int(round(max_dx * frac_x))), max_dx)
            y = crop.y + min(max(0, int(round(max_dy * frac_y))), max_dy)
            key = (x, y, size, size)
            if key in seen:
                continue
            boxes.append(BoundingBox(x=x, y=y, width=size, height=size))
            seen.add(key)
            added = True
        if not added:
            break
        offset_round += 1
    return boxes


def _crop_boxes_for_roi(roi: BoundingBox, crop_size: int, count: int = 1) -> list[BoundingBox]:
    """Create mid-magnification crop boxes under one ROI for architecture inspection."""
    offsets = [
        (0.18, 0.18),
        (0.48, 0.18),
        (0.18, 0.48),
        (0.48, 0.48),
    ]
    boxes: list[BoundingBox] = []
    size = min(crop_size, roi.width, roi.height)
    for frac_x, frac_y in offsets[:count]:
        x = roi.x + min(max(0, int(roi.width * frac_x)), max(0, roi.width - size))
        y = roi.y + min(max(0, int(roi.height * frac_y)), max(0, roi.height - size))
        boxes.append(BoundingBox(x=x, y=y, width=size, height=size))
    return boxes


def build_pathology_pyramid(config: AppConfig) -> PyramidBuildResult:
    """Build thumbnail, tissue mask, ROI units, patch units, and a tile index."""
    if config.runtime.wsi_backend == "openslide_tiler":
        try:
            return _build_tiled_pathology_pyramid(config)
        except Exception:
            if not config.runtime.fail_open:
                raise

    out_dir = ensure_dir(config.static_database_dir)
    slide_id = config.resolved_slide_id
    slide_width, slide_height = _resolve_dimensions(config)

    thumb_width = min(config.thumbnail_max_size, slide_width)
    thumb_height = max(1, int(thumb_width * slide_height / slide_width))
    thumbnail_path = out_dir / "thumbnail.png"
    tissue_mask_path = out_dir / "tissue_mask.png"
    _save_mock_thumbnail(thumbnail_path, (thumb_width, thumb_height))
    _save_mock_tissue_mask(tissue_mask_path, (thumb_width, thumb_height))

    slide_bbox = BoundingBox(x=0, y=0, width=slide_width, height=slide_height)
    thumbnail_unit = VisualUnit(
        slide_id=slide_id,
        unit_id=f"{slide_id}_thumbnail",
        unit_type="thumbnail",
        level0_bbox=slide_bbox,
        magnification=1.0,
        image_path=str(thumbnail_path),
    )

    roi_units: list[VisualUnit] = []
    crop_units: list[VisualUnit] = []
    patch_units: list[VisualUnit] = []
    roi_boxes = _candidate_roi_boxes(
        slide_width=slide_width,
        slide_height=slide_height,
        roi_size=config.stage1.roi_level0_size,
        max_rois=_roi_candidate_pool_size(config),
    )
    for index, roi_box in enumerate(roi_boxes, start=1):
        region_id = f"R{index:03d}"
        roi_unit = VisualUnit(
            slide_id=slide_id,
            unit_id=region_id,
            unit_type="roi",
            level0_bbox=roi_box,
            magnification=config.stage1.roi_magnification,
            parent_id=thumbnail_unit.unit_id,
            lazy_crop=_make_crop_pointer(config, roi_box, config.stage1.roi_magnification, output_size=1024),
            tissue_fraction=1.0,
            quality_score=0.98,
        )
        mid_level = config.magnification_levels["mid"]
        crop_boxes = _crop_boxes_for_roi(
            roi=roi_box,
            crop_size=mid_level.level0_tile_size or max(config.stage1.patch_level0_size, roi_box.width // 2),
            count=4,
        )
        child_ids: list[str] = []
        for crop_index, crop_box in enumerate(crop_boxes, start=1):
            crop_id = f"{region_id}_C{crop_index:03d}"
            child_ids.append(crop_id)
            crop_units.append(
                VisualUnit(
                    slide_id=slide_id,
                    unit_id=crop_id,
                    unit_type="crop",
                    level0_bbox=crop_box,
                    magnification=mid_level.target_magnification,
                    parent_id=region_id,
                    lazy_crop=_make_crop_pointer(config, crop_box, mid_level.target_magnification, output_size=512),
                )
            )
        patch_boxes = _patch_boxes_for_crops(
            crop_boxes=crop_boxes,
            patch_size=config.stage1.patch_level0_size,
            count=config.stage1.patches_per_roi,
        )
        for patch_index, patch_box in enumerate(patch_boxes, start=1):
            patch_id = f"{region_id}_P{patch_index:03d}"
            child_ids.append(patch_id)
            patch_units.append(
                VisualUnit(
                    slide_id=slide_id,
                    unit_id=patch_id,
                    unit_type="patch",
                    level0_bbox=patch_box,
                    magnification=config.stage1.patch_magnification,
                    parent_id=region_id,
                    lazy_crop=_make_crop_pointer(config, patch_box, config.stage1.patch_magnification, output_size=512),
                )
            )
        roi_units.append(roi_unit.model_copy(update={"child_ids": child_ids}))

    tile_index_path = out_dir / "tile_index.csv"
    _write_tile_index(tile_index_path, [thumbnail_unit, *roi_units, *crop_units, *patch_units])

    tissue_area = int(slide_width * slide_height * 0.56)
    tissue = TissueMaskSummary(
        tissue_area_level0=tissue_area,
        tissue_area_ratio=round(tissue_area / float(slide_width * slide_height), 6),
        mask_path=str(tissue_mask_path),
    )
    qc = QCArtifactInfo(
        status="pass",
        artifact_ratio=0.02,
        blur_score=0.08,
        comments=["mock tissue mask and artifact estimates" if config.mock_mode else "fallback estimates"],
    )
    return PyramidBuildResult(
        slide_width=slide_width,
        slide_height=slide_height,
        thumbnail_path=thumbnail_path,
        tissue_mask_path=tissue_mask_path,
        tile_index_path=tile_index_path,
        tissue=tissue,
        qc=qc,
        thumbnail_unit=thumbnail_unit,
        roi_units=roi_units,
        crop_units=crop_units,
        patch_units=patch_units,
    )


def _build_tiled_pathology_pyramid(config: AppConfig) -> PyramidBuildResult:
    """Build the pyramid using v2 WSIReader and MultiResolutionTileIndexer."""
    from lung_wsi_agent_v2.wsi.reader import WSIReader
    from lung_wsi_agent_v2.wsi.tiler import MultiResolutionTileIndexer, build_tissue_mask

    out_dir = ensure_dir(config.static_database_dir)
    slide_id = config.resolved_slide_id
    reader = WSIReader(config.wsi_path, force_mock=config.mock_mode)
    slide_width, slide_height = reader.slide_dimensions

    thumbnail_path = Path(reader.save_thumbnail(out_dir, max_size=config.thumbnail_max_size))
    thumbnail = reader.get_thumbnail(config.thumbnail_max_size)
    tissue_mask = build_tissue_mask(thumbnail=thumbnail, config=config)
    tissue_mask_path = out_dir / "tissue_mask.png"

    indexer = MultiResolutionTileIndexer(
        reader=reader,
        config=config,
        tissue_mask=tissue_mask,
        artifact_mask=None,
    )
    tile_index_df = indexer.build_index(case_id=config.case_id)
    tile_index_path = indexer.tile_index_path or (out_dir / "tile_index.csv")
    if not Path(tile_index_path).exists():
        tile_index_df.to_csv(tile_index_path, index=False)

    slide_bbox = BoundingBox(x=0, y=0, width=int(slide_width), height=int(slide_height))
    thumbnail_unit = VisualUnit(
        slide_id=slide_id,
        unit_id=f"{slide_id}_thumbnail",
        unit_type="thumbnail",
        level0_bbox=slide_bbox,
        magnification=1.0,
        image_path=str(thumbnail_path),
    )
    roi_units = _roi_units_from_tile_index(config, slide_id, thumbnail_unit.unit_id, tile_index_df)
    if not roi_units:
        roi_units = _fallback_roi_units_from_boxes(config, slide_id, thumbnail_unit.unit_id, slide_width, slide_height)
    crop_units = _crop_units_from_tile_index(config, slide_id, roi_units, tile_index_df)
    patch_units = _patch_units_from_tile_index(config, slide_id, roi_units, crop_units, tile_index_df)
    roi_units = _attach_roi_child_ids(roi_units, crop_units, patch_units)

    try:
        import numpy as np

        tissue_ratio = float(np.mean(tissue_mask > 0))
    except Exception:
        tissue_ratio = 0.0
    tissue_area = int(slide_width * slide_height * tissue_ratio)
    tissue = TissueMaskSummary(
        tissue_area_level0=tissue_area,
        tissue_area_ratio=round(tissue_ratio, 6),
        mask_path=str(tissue_mask_path),
    )
    qc = QCArtifactInfo(
        status="warning" if reader.mock_mode and not config.mock_mode else "pass",
        artifact_ratio=0.0,
        comments=[
            "built with v2 WSIReader and MultiResolutionTileIndexer",
            "v2 reader used mock fallback" if reader.mock_mode else "v2 reader opened real slide",
        ],
    )
    return PyramidBuildResult(
        slide_width=int(slide_width),
        slide_height=int(slide_height),
        thumbnail_path=thumbnail_path,
        tissue_mask_path=tissue_mask_path,
        tile_index_path=Path(tile_index_path),
        tissue=tissue,
        qc=qc,
        thumbnail_unit=thumbnail_unit,
        roi_units=roi_units,
        crop_units=crop_units,
        patch_units=patch_units,
    )


def _roi_units_from_tile_index(
    config: AppConfig,
    slide_id: str,
    thumbnail_unit_id: str,
    tile_index_df: Any,
) -> list[VisualUnit]:
    """Create a tissue/QC-passing ROI candidate pool from kept low-magnification tiles."""
    if tile_index_df is None or getattr(tile_index_df, "empty", True):
        return []
    low_tiles = tile_index_df[
        (tile_index_df["level_name"].astype(str) == "low")
        & (tile_index_df["keep_tile"].astype(bool))
    ].copy()
    if low_tiles.empty:
        return []
    low_tiles = _spatially_sample_candidate_rows(
        low_tiles,
        max_count=_roi_candidate_pool_size(config),
        sampling_mode=config.stage1.candidate_sampling_mode,
        samples_per_occupied_cell=config.stage1.spatial_grid_samples_per_occupied_cell,
    )
    roi_units: list[VisualUnit] = []
    for index, (_, row) in enumerate(low_tiles.iterrows(), start=1):
        region_id = f"R{index:03d}"
        bbox = _bbox_from_tile_row(row)
        magnification = float(row.get("target_magnification", config.stage1.roi_magnification))
        roi_units.append(
            VisualUnit(
                slide_id=slide_id,
                unit_id=region_id,
                unit_type="roi",
                level0_bbox=bbox,
                magnification=magnification,
                openslide_level=int(row.get("openslide_level", 0)),
                downsample=float(row.get("downsample", 1.0)),
                parent_id=thumbnail_unit_id,
                image_path=_nullable_str(row.get("image_path")),
                lazy_crop=_make_crop_pointer(config, bbox, magnification, output_size=config.runtime.low_tile_size),
                tissue_fraction=max(0.0, min(1.0, float(row.get("tissue_ratio", 1.0) or 0.0))),
                quality_score=max(
                    0.0,
                    min(1.0, 1.0 - float(row.get("artifact_ratio", 0.0) or 0.0)),
                ),
            )
        )
    return roi_units


def _fallback_roi_units_from_boxes(
    config: AppConfig,
    slide_id: str,
    thumbnail_unit_id: str,
    slide_width: int,
    slide_height: int,
) -> list[VisualUnit]:
    """Fallback ROI candidate pool if the tile index has no kept low tiles."""
    roi_units: list[VisualUnit] = []
    for index, roi_box in enumerate(
        _candidate_roi_boxes(slide_width, slide_height, config.stage1.roi_level0_size, _roi_candidate_pool_size(config)),
        start=1,
    ):
        region_id = f"R{index:03d}"
        roi_units.append(
            VisualUnit(
                slide_id=slide_id,
                unit_id=region_id,
                unit_type="roi",
                level0_bbox=roi_box,
                magnification=config.stage1.roi_magnification,
                parent_id=thumbnail_unit_id,
                lazy_crop=_make_crop_pointer(config, roi_box, config.stage1.roi_magnification, output_size=1024),
                tissue_fraction=1.0,
                quality_score=0.98,
            )
        )
    return roi_units


def _spatially_sample_candidate_rows(
    rows: Any,
    *,
    max_count: int,
    sampling_mode: str = "adaptive_spatial",
    samples_per_occupied_cell: int = 2,
):
    """Return a deterministic, coordinate-based low-magnification candidate pool.

    The previous implementation sorted the unpadded ``tile_id`` strings and
    uniformly subsampled them.  That can exclude a small lesion before any
    pathology model sees it.  The default path instead reserves one or two
    representatives for each occupied adaptive grid cell, then uses global
    farthest-point sampling to fill the remaining budget.
    """
    rows = rows.copy().reset_index(drop=True)
    if len(rows) <= max_count:
        return rows
    if max_count <= 1:
        return _stable_coordinate_order(rows).iloc[[0]].copy()
    if sampling_mode == "legacy_tile_id":
        return _legacy_tile_id_sample(rows, max_count=max_count)

    samples_per_occupied_cell = max(1, min(2, int(samples_per_occupied_cell)))
    work = rows.copy()
    work["_center_x"] = work.apply(_tile_center_x, axis=1)
    work["_center_y"] = work.apply(_tile_center_y, axis=1)
    work = _stable_coordinate_order(work).reset_index(drop=True)

    min_x = float(work["_center_x"].min())
    max_x = float(work["_center_x"].max())
    min_y = float(work["_center_y"].min())
    max_y = float(work["_center_y"].max())
    span_x = max(1.0, max_x - min_x)
    span_y = max(1.0, max_y - min_y)

    # At most ``max_count // samples_per_occupied_cell`` cells guarantees that
    # assigning the requested one-to-two samples per cell cannot exceed budget.
    target_cells = max(1, min(len(work), max_count // samples_per_occupied_cell))
    grid_cols, grid_rows = _adaptive_grid_shape(target_cells, span_x=span_x, span_y=span_y)
    work["_grid_col"] = work["_center_x"].map(
        lambda value: min(grid_cols - 1, int((float(value) - min_x) / span_x * grid_cols))
    )
    work["_grid_row"] = work["_center_y"].map(
        lambda value: min(grid_rows - 1, int((float(value) - min_y) / span_y * grid_rows))
    )

    grouped: dict[tuple[int, int], list[int]] = {}
    for index, row in work.iterrows():
        key = (int(row["_grid_row"]), int(row["_grid_col"]))
        grouped.setdefault(key, []).append(int(index))

    selected: list[int] = []
    selected_set: set[int] = set()
    # First pass: every occupied cell gets a tile nearest its geometric center.
    for cell, indices in sorted(grouped.items()):
        chosen = _nearest_to_cell_center(
            work,
            indices,
            cell=cell,
            grid_cols=grid_cols,
            grid_rows=grid_rows,
            min_x=min_x,
            min_y=min_y,
            span_x=span_x,
            span_y=span_y,
        )
        selected.append(chosen)
        selected_set.add(chosen)

    # Second pass: a spatially distant representative from every cell where one
    # exists.  This creates the requested one-to-two tile coverage per cell.
    if samples_per_occupied_cell >= 2:
        for cell, indices in sorted(grouped.items()):
            if len(selected) >= max_count:
                break
            remaining = [index for index in indices if index not in selected_set]
            if not remaining:
                continue
            chosen = _farthest_from_indices(work, remaining, selected)
            selected.append(chosen)
            selected_set.add(chosen)

    # If the tissue occupies fewer cells than the budget, preserve global spatial
    # coverage rather than overfilling lexicographically early tiles.
    remaining = [index for index in range(len(work)) if index not in selected_set]
    while remaining and len(selected) < max_count:
        chosen = _farthest_from_indices(work, remaining, selected)
        selected.append(chosen)
        selected_set.add(chosen)
        remaining.remove(chosen)

    return work.iloc[selected].drop(columns=["_center_x", "_center_y", "_grid_col", "_grid_row"])


def _legacy_tile_id_sample(rows: Any, *, max_count: int):
    """Preserve the former behaviour for explicitly requested legacy configs."""
    rows = rows.sort_values(["tile_id"]).reset_index(drop=True)
    positions = [round(index * (len(rows) - 1) / float(max_count - 1)) for index in range(max_count)]
    positions = sorted(set(int(position) for position in positions))
    sampled = rows.iloc[positions].copy()
    if len(sampled) < max_count:
        extras = [idx for idx in range(len(rows)) if idx not in positions][: max_count - len(sampled)]
        sampled = rows.iloc[sorted([*positions, *extras])].copy()
    return sampled.head(max_count)


def _stable_coordinate_order(rows: Any):
    """Use level-0 coordinates, not a string tile identifier, for deterministic ties."""
    ordered = rows.copy()
    ordered["_stable_x"] = ordered.apply(_tile_center_x, axis=1)
    ordered["_stable_y"] = ordered.apply(_tile_center_y, axis=1)
    ordered = ordered.sort_values(["_stable_y", "_stable_x", "tile_id"], kind="mergesort")
    return ordered.drop(columns=["_stable_x", "_stable_y"])


def _tile_center_x(row: Any) -> float:
    return float(row["x"]) + 0.5 * float(row["width"]) * float(row.get("downsample", 1.0) or 1.0)


def _tile_center_y(row: Any) -> float:
    return float(row["y"]) + 0.5 * float(row["height"]) * float(row.get("downsample", 1.0) or 1.0)


def _adaptive_grid_shape(target_cells: int, *, span_x: float, span_y: float) -> tuple[int, int]:
    """Choose a grid no larger than target_cells with the tissue aspect ratio."""
    aspect = max(1e-6, span_x / max(1e-6, span_y))
    columns = max(1, int(math.sqrt(target_cells * aspect)))
    rows = max(1, int(target_cells / columns))
    while (columns + 1) * rows <= target_cells:
        columns += 1
    while columns * (rows + 1) <= target_cells:
        rows += 1
    return columns, rows


def _nearest_to_cell_center(
    rows: Any,
    indices: list[int],
    *,
    cell: tuple[int, int],
    grid_cols: int,
    grid_rows: int,
    min_x: float,
    min_y: float,
    span_x: float,
    span_y: float,
) -> int:
    row_index, column_index = cell
    center_x = min_x + (column_index + 0.5) * span_x / grid_cols
    center_y = min_y + (row_index + 0.5) * span_y / grid_rows
    return min(
        indices,
        key=lambda index: (
            (float(rows.at[index, "_center_x"]) - center_x) ** 2
            + (float(rows.at[index, "_center_y"]) - center_y) ** 2,
            float(rows.at[index, "_center_y"]),
            float(rows.at[index, "_center_x"]),
            str(rows.at[index, "tile_id"]),
        ),
    )


def _farthest_from_indices(rows: Any, candidates: list[int], selected: list[int]) -> int:
    """Return the candidate farthest from the current selected coordinate set."""
    if not selected:
        return min(
            candidates,
            key=lambda index: (
                float(rows.at[index, "_center_y"]),
                float(rows.at[index, "_center_x"]),
                str(rows.at[index, "tile_id"]),
            ),
        )
    selected_points = [
        (float(rows.at[index, "_center_x"]), float(rows.at[index, "_center_y"]))
        for index in selected
    ]

    def sort_key(index: int) -> tuple[float, float, float, str]:
        x = float(rows.at[index, "_center_x"])
        y = float(rows.at[index, "_center_y"])
        minimum_distance = min((x - sx) ** 2 + (y - sy) ** 2 for sx, sy in selected_points)
        return (-minimum_distance, y, x, str(rows.at[index, "tile_id"]))

    return min(candidates, key=sort_key)


def _crop_units_from_tile_index(
    config: AppConfig,
    slide_id: str,
    roi_units: list[VisualUnit],
    tile_index_df: Any,
) -> list[VisualUnit]:
    """Create mid-magnification crop units under each ROI from mid tiles."""
    crop_units: list[VisualUnit] = []
    mid_tiles = None
    if tile_index_df is not None and not getattr(tile_index_df, "empty", True):
        mid_tiles = tile_index_df[
            (tile_index_df["level_name"].astype(str) == "mid")
            & (tile_index_df["keep_tile"].astype(bool))
        ].copy()

    mid_level = config.magnification_levels["mid"]
    for roi_unit in roi_units:
        chosen_rows = []
        if mid_tiles is not None and not mid_tiles.empty:
            selected = mid_tiles[
                mid_tiles.apply(lambda row: _bbox_intersects(_bbox_from_tile_row(row), roi_unit.level0_bbox), axis=1)
            ].copy()
            if not selected.empty:
                # 20x: keep every mid tile intersecting the ROI (~2x2=4 blocks),
                # ordered by tissue richness for deterministic C001..C00n numbering.
                selected = selected.sort_values(
                    ["tissue_ratio", "artifact_ratio", "tile_id"],
                    ascending=[False, True, True],
                )
                chosen_rows = list(selected.iterrows())

        if chosen_rows:
            for crop_index, (_, row) in enumerate(chosen_rows, start=1):
                crop_id = f"{roi_unit.unit_id}_C{crop_index:03d}"
                bbox = _bbox_from_tile_row(row)
                magnification = float(row.get("target_magnification", mid_level.target_magnification))
                crop_units.append(
                    VisualUnit(
                        slide_id=slide_id,
                        unit_id=crop_id,
                        unit_type="crop",
                        level0_bbox=bbox,
                        magnification=magnification,
                        openslide_level=int(row.get("openslide_level", 0)),
                        downsample=float(row.get("downsample", 1.0)),
                        parent_id=roi_unit.unit_id,
                        image_path=_nullable_str(row.get("image_path")),
                        lazy_crop=_make_crop_pointer(config, bbox, magnification, output_size=config.runtime.mid_tile_size),
                    )
                )
        else:
            crop_size = mid_level.level0_tile_size or max(config.stage1.patch_level0_size, roi_unit.level0_bbox.width // 2)
            for crop_index, crop_box in enumerate(_crop_boxes_for_roi(roi_unit.level0_bbox, crop_size, count=4), start=1):
                crop_id = f"{roi_unit.unit_id}_C{crop_index:03d}"
                crop_units.append(
                    VisualUnit(
                        slide_id=slide_id,
                        unit_id=crop_id,
                        unit_type="crop",
                        level0_bbox=crop_box,
                        magnification=mid_level.target_magnification,
                        parent_id=roi_unit.unit_id,
                        lazy_crop=_make_crop_pointer(config, crop_box, mid_level.target_magnification, output_size=512),
                    )
                )
    return crop_units


def _patch_units_from_tile_index(
    config: AppConfig,
    slide_id: str,
    roi_units: list[VisualUnit],
    crop_units: list[VisualUnit],
    tile_index_df: Any,
) -> list[VisualUnit]:
    """Create high-magnification patch units inside selected crops for each ROI."""
    patch_units: list[VisualUnit] = []
    high_tiles = None
    if tile_index_df is not None and not getattr(tile_index_df, "empty", True):
        high_tiles = tile_index_df[
            (tile_index_df["level_name"].astype(str) == "high")
            & (tile_index_df["keep_tile"].astype(bool))
        ].copy()

    crops_by_roi: dict[str, list[VisualUnit]] = {}
    for crop_unit in crop_units:
        if crop_unit.parent_id:
            crops_by_roi.setdefault(crop_unit.parent_id, []).append(crop_unit)

    for roi_unit in roi_units:
        roi_crop_units = crops_by_roi.get(roi_unit.unit_id, [])
        chosen_rows = []
        if high_tiles is not None and not high_tiles.empty:
            chosen_rows = _choose_patch_rows_for_crops(
                high_tiles,
                roi_crop_units,
                max_count=config.stage1.patches_per_roi,
            )

        if chosen_rows:
            for patch_index, (_, row) in enumerate(chosen_rows, start=1):
                patch_id = f"{roi_unit.unit_id}_P{patch_index:03d}"
                bbox = _bbox_from_tile_row(row)
                magnification = float(row.get("target_magnification", config.stage1.patch_magnification))
                patch_units.append(
                    VisualUnit(
                        slide_id=slide_id,
                        unit_id=patch_id,
                        unit_type="patch",
                        level0_bbox=bbox,
                        magnification=magnification,
                        openslide_level=int(row.get("openslide_level", 0)),
                        downsample=float(row.get("downsample", 1.0)),
                        parent_id=roi_unit.unit_id,
                        image_path=_nullable_str(row.get("image_path")),
                        lazy_crop=_make_crop_pointer(config, bbox, magnification, output_size=config.runtime.high_tile_size),
                    )
                )
        else:
            crop_boxes = [crop.level0_bbox for crop in roi_crop_units]
            if not crop_boxes:
                mid_level = config.magnification_levels["mid"]
                crop_size = mid_level.level0_tile_size or max(
                    config.stage1.patch_level0_size,
                    roi_unit.level0_bbox.width // 2,
                )
                crop_boxes = _crop_boxes_for_roi(roi_unit.level0_bbox, crop_size, count=4)
            for patch_index, patch_box in enumerate(
                _patch_boxes_for_crops(crop_boxes, config.stage1.patch_level0_size, config.stage1.patches_per_roi),
                start=1,
            ):
                patch_id = f"{roi_unit.unit_id}_P{patch_index:03d}"
                patch_units.append(
                    VisualUnit(
                        slide_id=slide_id,
                        unit_id=patch_id,
                        unit_type="patch",
                        level0_bbox=patch_box,
                        magnification=config.stage1.patch_magnification,
                        parent_id=roi_unit.unit_id,
                        lazy_crop=_make_crop_pointer(config, patch_box, config.stage1.patch_magnification, output_size=512),
                    )
                )
    return patch_units


def _choose_patch_rows_for_crops(high_tiles: Any, crop_units: list[VisualUnit], *, max_count: int) -> list[tuple[Any, Any]]:
    """Choose high tiles from inside selected crops, spread across crops."""
    if max_count <= 0 or not crop_units:
        return []
    rows_by_crop: list[list[tuple[Any, Any]]] = []
    for crop_unit in crop_units:
        selected = high_tiles[
            high_tiles.apply(lambda row: _bbox_center_within(_bbox_from_tile_row(row), crop_unit.level0_bbox), axis=1)
        ].copy()
        if selected.empty:
            selected = high_tiles[
                high_tiles.apply(lambda row: _bbox_intersects(_bbox_from_tile_row(row), crop_unit.level0_bbox), axis=1)
            ].copy()
        if selected.empty:
            rows_by_crop.append([])
            continue
        selected = selected.sort_values(
            ["tissue_ratio", "artifact_ratio", "tile_id"],
            ascending=[False, True, True],
        )
        rows_by_crop.append(list(selected.iterrows()))

    chosen_rows: list[tuple[Any, Any]] = []
    seen_tile_ids: set[str] = set()
    max_depth = max((len(rows) for rows in rows_by_crop), default=0)
    for row_rank in range(max_depth):
        for rows in rows_by_crop:
            if len(chosen_rows) >= max_count:
                break
            if row_rank >= len(rows):
                continue
            index, row = rows[row_rank]
            tile_id = str(row.get("tile_id", ""))
            if tile_id in seen_tile_ids:
                continue
            chosen_rows.append((index, row))
            seen_tile_ids.add(tile_id)
        if len(chosen_rows) >= max_count:
            break
    return chosen_rows


def _attach_roi_child_ids(
    roi_units: list[VisualUnit],
    crop_units: list[VisualUnit],
    patch_units: list[VisualUnit],
) -> list[VisualUnit]:
    """Attach both mid crops and high patches to their parent ROI units."""
    children_by_roi: dict[str, list[str]] = {}
    for unit in [*crop_units, *patch_units]:
        if unit.parent_id:
            children_by_roi.setdefault(unit.parent_id, []).append(unit.unit_id)
    return [
        roi.model_copy(update={"child_ids": children_by_roi.get(roi.unit_id, [])})
        for roi in roi_units
    ]


def _bbox_from_tile_row(row: Any) -> BoundingBox:
    """Convert one tile-index row to a level-0 BoundingBox."""
    downsample = float(row.get("downsample", 1.0) or 1.0)
    width = int(round(float(row["width"]) * downsample))
    height = int(round(float(row["height"]) * downsample))
    return BoundingBox(
        x=int(row["x"]),
        y=int(row["y"]),
        width=max(1, width),
        height=max(1, height),
    )


def _bbox_intersects(a: BoundingBox, b: BoundingBox) -> bool:
    """Return whether two boxes overlap."""
    return a.x < b.x + b.width and a.x + a.width > b.x and a.y < b.y + b.height and a.y + a.height > b.y


def _bbox_center_within(inner: BoundingBox, outer: BoundingBox) -> bool:
    """Return whether the center of one box falls inside another box."""
    center_x, center_y = inner.center()
    return outer.x <= center_x < outer.x + outer.width and outer.y <= center_y < outer.y + outer.height


def _nullable_str(value: Any) -> str | None:
    """Convert pandas/None path cells to optional string."""
    if value is None:
        return None
    try:
        if value != value:
            return None
    except Exception:
        pass
    text = str(value)
    return text if text else None


def _write_tile_index(path: Path, units: list[VisualUnit]) -> None:
    """Write the visual-unit index to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "slide_id",
        "unit_id",
        "unit_type",
        "parent_id",
        "x",
        "y",
        "width",
        "height",
        "magnification",
        "openslide_level",
        "downsample",
        "image_path",
        "lazy_crop_wsi_path",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for unit in units:
            writer.writerow(
                {
                    "slide_id": unit.slide_id,
                    "unit_id": unit.unit_id,
                    "unit_type": unit.unit_type,
                    "parent_id": unit.parent_id or "",
                    "x": unit.level0_bbox.x,
                    "y": unit.level0_bbox.y,
                    "width": unit.level0_bbox.width,
                    "height": unit.level0_bbox.height,
                    "magnification": unit.magnification,
                    "openslide_level": unit.openslide_level,
                    "downsample": unit.downsample,
                    "image_path": unit.image_path or "",
                    "lazy_crop_wsi_path": unit.lazy_crop.wsi_path if unit.lazy_crop else "",
                }
            )
