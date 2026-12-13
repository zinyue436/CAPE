"""Global visual package and slide-level registry generation for Stage 1A."""

from __future__ import annotations

import json
import logging
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Protocol

from PIL import Image, ImageDraw

from lung_wsi_agent_v2.config import AppConfig
from lung_wsi_agent_v2.io import ensure_dir, write_json
from lung_wsi_agent_v2.schemas import (
    BoundingBox,
    ConceptScore,
    GlobalSlideRegistryPayload,
    GlobalVisualPackage,
    RegionCaptionRecord,
    SlideCandidateEntity,
    VisualUnit,
)
from lung_wsi_agent_v2.stage1.pyramid import PyramidBuildResult

logger = logging.getLogger(__name__)

_CONCEPT_TO_ENTITY = {
    "tumor_epithelial": "tumor glands",
    "tumor_associated_stroma": "desmoplastic stroma",
    "normal_lung": "normal lung parenchyma",
    "stroma_fibrosis": "fibrotic stroma",
    "inflammation": "inflammation",
    "necrosis": "necrosis",
    "blood_hemorrhage": "blood/hemorrhage",
    "fat_soft_tissue": "adipose soft tissue context",
    "background_artifact": "background/artifact",
}

_CONCEPT_TO_PATTERN = {
    "tumor_epithelial": "tumor-like epithelial regions",
    "tumor_associated_stroma": "desmoplastic stromal regions",
    "normal_lung": "preserved lung parenchyma",
    "stroma_fibrosis": "fibrotic stromal regions",
    "inflammation": "inflammatory regions",
    "necrosis": "necrotic-appearing areas",
    "blood_hemorrhage": "hemorrhagic/blood-rich areas",
    "fat_soft_tissue": "adipose or soft tissue context areas",
    "background_artifact": "background or artifact-dominant areas",
}


class GlobalRegistryGenerator(Protocol):
    """Interface for Stage 1A slide-level registry generation."""

    def build_registry(self, package: GlobalVisualPackage) -> GlobalSlideRegistryPayload:
        """Generate a global slide registry from a prepared visual package."""


class MockGlobalRegistryGenerator:
    """Deterministic global registry generator for offline Stage 1A runs."""

    def build_registry(self, package: GlobalVisualPackage) -> GlobalSlideRegistryPayload:
        """Build a global registry from ROI metadata and computed QC."""
        metadata = package.metadata
        representative_rois = list(metadata.get("representative_rois", []))
        available_roi_list = [str(item) for item in metadata.get("available_roi_list", [])]
        slide_width = int(metadata.get("slide_dimensions", {}).get("width", 1))
        slide_height = int(metadata.get("slide_dimensions", {}).get("height", 1))
        pattern_counter: Counter[str] = Counter()
        concept_to_rois: dict[str, list[dict]] = defaultdict(list)

        for roi in representative_rois:
            for score in roi.get("top_concept_scores", [])[:3]:
                concept = str(score.get("internal_concept") or score.get("concept", ""))
                if not concept:
                    continue
                pattern_counter.update([_CONCEPT_TO_PATTERN.get(concept, concept)])
                concept_to_rois[concept].append(roi)

        entities = [
            _candidate_entity_from_rois(concept, rois, slide_width=slide_width, slide_height=slide_height)
            for concept, rois in concept_to_rois.items()
            if rois
        ]
        entities.sort(key=lambda item: (_confidence_rank(item.confidence), len(item.supporting_rois)), reverse=True)
        tissue = metadata.get("tissue", {})
        qc = metadata.get("qc", {})
        tissue_ratio = float(tissue.get("tissue_area_ratio", 0.0) or 0.0)
        qc_status = str(qc.get("status", "unknown"))
        artifact_ratio = float(qc.get("artifact_ratio", 0.0) or 0.0)
        return GlobalSlideRegistryPayload(
            global_tissue_layout=(
                f"Tissue occupies approximately {tissue_ratio:.2f} of the slide thumbnail; "
                f"representative ROIs cover {', '.join(available_roi_list[:6]) or 'no selected ROI'}."
            ),
            major_tissue_patterns=[name for name, _ in pattern_counter.most_common(6)],
            candidate_diagnostic_entities=entities[:8],
            available_roi_list=available_roi_list,
            qc_notes=f"computed QC: {qc_status}; artifact ratio {artifact_ratio:.2f}; visible artifacts not prominent",
        )


class VLMGlobalRegistryGenerator:
    """Global VLM registry generator over thumbnail, overlay, montage, and metadata."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._fallback = MockGlobalRegistryGenerator()

    def build_registry(self, package: GlobalVisualPackage) -> GlobalSlideRegistryPayload:
        """Call the configured VLM on the prepared global visual package."""
        try:
            from lung_wsi_agent_v2.vlm.describe import (
                GLOBAL_REGISTRY_SYSTEM_PROMPT,
                GLOBAL_REGISTRY_USER_PROMPT,
                VLMConfig,
                describe_global_registry,
            )

            vlm_config = VLMConfig(
                model=self.config.runtime.vlm.model,
                base_url=self.config.runtime.vlm.base_url,
                api_key=self.config.runtime.vlm.api_key,
                temperature=self.config.runtime.vlm.temperature,
                max_image_side=self.config.runtime.vlm.max_image_side,
                image_format=self.config.runtime.vlm.image_format,
                jpeg_quality=self.config.runtime.vlm.jpeg_quality,
                max_tokens=self.config.runtime.vlm.max_tokens,
                max_retries=self.config.runtime.vlm.max_retries,
                retry_sleep_seconds=self.config.runtime.vlm.retry_sleep_seconds,
                timeout=self.config.runtime.vlm.timeout,
            )
            raw = describe_global_registry(
                [
                    package.thumbnail_path,
                    package.tissue_artifact_overlay_path,
                    package.representative_roi_montage_path,
                ],
                json.dumps(_compact_global_metadata(package.metadata), ensure_ascii=True, indent=2),
                vlm_config,
                system_prompt=GLOBAL_REGISTRY_SYSTEM_PROMPT,
                user_prompt=GLOBAL_REGISTRY_USER_PROMPT,
            )
            return _parse_global_registry_payload(raw, package)
        except Exception as exc:
            if self.config.runtime.fail_open:
                logger.warning(
                    "Global VLM registry failed (%s: %s); falling back to mock registry.",
                    type(exc).__name__,
                    exc,
                )
                return self._fallback.build_registry(package)
            raise


def build_global_visual_package(
    *,
    config: AppConfig,
    pyramid: PyramidBuildResult,
    region_records: list[RegionCaptionRecord],
    tumor_like_concepts: set[str],
) -> GlobalVisualPackage:
    """Create the thumbnail/overlay/ROI-montage package used by the global registry VLM."""
    package_dir = ensure_dir(config.static_database_dir / config.runtime.vlm.global_package_dir_name)
    selected_records = region_records[: config.runtime.vlm.global_montage_max_rois]
    visual_units = {unit.unit_id: unit for unit in pyramid.roi_units}
    thumbnail_path = str(pyramid.thumbnail_path)
    overlay_path = package_dir / "tissue_artifact_overlay.png"
    montage_path = package_dir / "representative_roi_montage.png"
    metadata_path = package_dir / "global_visual_package_metadata.json"

    metadata = _build_global_package_metadata(
        config=config,
        pyramid=pyramid,
        selected_records=selected_records,
        all_region_records=region_records,
        tumor_like_concepts=tumor_like_concepts,
    )
    _save_tissue_artifact_overlay(
        thumbnail_path=Path(thumbnail_path),
        tissue_mask_path=pyramid.tissue_mask_path,
        slide_width=pyramid.slide_width,
        slide_height=pyramid.slide_height,
        selected_records=selected_records,
        output_path=overlay_path,
        tumor_like_concepts=tumor_like_concepts,
    )
    _save_representative_roi_montage(
        config=config,
        selected_records=selected_records,
        visual_units=visual_units,
        output_path=montage_path,
        tumor_like_concepts=tumor_like_concepts,
    )
    write_json(metadata, metadata_path)
    return GlobalVisualPackage(
        thumbnail_path=thumbnail_path,
        tissue_artifact_overlay_path=str(overlay_path),
        representative_roi_montage_path=str(montage_path),
        metadata_path=str(metadata_path),
        metadata=metadata,
    )


def _build_global_package_metadata(
    *,
    config: AppConfig,
    pyramid: PyramidBuildResult,
    selected_records: list[RegionCaptionRecord],
    all_region_records: list[RegionCaptionRecord],
    tumor_like_concepts: set[str],
) -> dict:
    """Build JSON metadata paired with global package images."""
    return {
        "case_id": config.case_id,
        "slide_id": config.resolved_slide_id,
        "wsi_path": config.wsi_path,
        "slide_dimensions": {"width": pyramid.slide_width, "height": pyramid.slide_height},
        "thumbnail_path": str(pyramid.thumbnail_path),
        "tissue_mask_path": str(pyramid.tissue_mask_path),
        "tissue": pyramid.tissue.model_dump(mode="json"),
        "qc": pyramid.qc.model_dump(mode="json"),
        "available_roi_list": [record.region_id for record in all_region_records],
        "roi_selection_policy": {
            "candidate_pool": "tissue/QC-passing low-magnification tiles",
            "sampling": config.stage1.candidate_sampling_mode,
            "primary_ranking": config.runtime.roi_selector,
            "auxiliary_scoring": "corrected_conch" if config.runtime.roi_selector == "musk_conch" else None,
            "nms_center_distance_roi_size_ratio": config.stage1.spatial_nms_distance_roi_size_ratio,
            "max_selected_rois": config.stage1.max_candidate_rois,
            "roi_candidate_pool_size": config.stage1.roi_candidate_pool_size
            or config.stage1.conch_candidate_pool_size,
        },
        "representative_rois": [
            _region_summary(record, tumor_like_concepts=tumor_like_concepts)
            for record in selected_records
        ],
    }


def _region_summary(record: RegionCaptionRecord, *, tumor_like_concepts: set[str]) -> dict:
    """Return metadata for one deterministically selected representative ROI."""
    return {
        "roi_id": record.region_id,
        "level0_bbox": record.level0_bbox.model_dump(mode="json"),
        "level0_coordinate": _bbox_text(record.level0_bbox),
        "magnification": record.magnification,
        "tumor_likeness_score": _tumor_likeness_from_scores(record.conch_concept_scores, tumor_like_concepts),
        "roi_selection_primary_model": record.roi_selection_primary_model,
        "musk_suspicious_margin": record.roi_selection_primary_score
        if record.roi_selection_primary_model == "musk_zero_shot"
        else None,
        "musk_suspicious_probability": record.roi_selection_primary_probability,
        "corrected_conch_margin": record.corrected_conch_margin,
        "roi_selection_rank": record.roi_selection_rank,
        "conch_semantic_role": "relative retrieval cue; not diagnostic evidence",
        "conch_top1_top2_margin": record.conch_top1_top2_margin,
        "conch_concept_entropy": record.conch_concept_entropy,
        "conch_retrieval_strength": record.conch_retrieval_strength,
        "top_concept_scores": [
            {
                "concept": _display_concept(score.concept),
                "internal_concept": score.concept,
                "score": round(float(score.score), 6),
                "raw_similarity": score.raw_similarity,
                "raw_logit": score.raw_logit,
                "concept_rank": score.concept_rank,
                "top1_top2_margin": score.top1_top2_margin,
                "concept_entropy": score.concept_entropy,
                "retrieval_strength": score.retrieval_strength,
            }
            for score in record.conch_concept_scores[:5]
        ],
        "linked_inspection_unit_ids": record.linked_inspection_unit_ids,
    }


def _save_tissue_artifact_overlay(
    *,
    thumbnail_path: Path,
    tissue_mask_path: Path,
    slide_width: int,
    slide_height: int,
    selected_records: list[RegionCaptionRecord],
    output_path: Path,
    tumor_like_concepts: set[str],
) -> None:
    """Save a thumbnail overlay showing computed tissue mask and selected ROI boxes."""
    thumbnail = Image.open(thumbnail_path).convert("RGBA")
    mask = Image.open(tissue_mask_path).convert("L").resize(thumbnail.size)
    tissue_overlay = Image.new("RGBA", thumbnail.size, (0, 176, 132, 72))
    empty = Image.new("RGBA", thumbnail.size, (0, 0, 0, 0))
    composed = Image.alpha_composite(thumbnail, Image.composite(tissue_overlay, empty, mask))
    draw = ImageDraw.Draw(composed)
    scale_x = thumbnail.width / max(1, slide_width)
    scale_y = thumbnail.height / max(1, slide_height)
    for record in selected_records:
        score = _display_selection_score(record, tumor_like_concepts=tumor_like_concepts)
        label = "MUSK" if record.roi_selection_primary_model == "musk_zero_shot" else "CONCH"
        color = _score_color(score)
        bbox = record.level0_bbox
        x0 = int(round(bbox.x * scale_x))
        y0 = int(round(bbox.y * scale_y))
        x1 = int(round((bbox.x + bbox.width) * scale_x))
        y1 = int(round((bbox.y + bbox.height) * scale_y))
        draw.rectangle((x0, y0, x1, y1), outline=color, width=3)
        draw.rectangle((x0, max(0, y0 - 18), x0 + 74, y0), fill=(255, 255, 255, 210))
        draw.text((x0 + 3, max(0, y0 - 16)), f"{record.region_id} {label}={score:.2f}", fill=(20, 20, 20, 255))
    composed.convert("RGB").save(output_path)


def _save_representative_roi_montage(
    *,
    config: AppConfig,
    selected_records: list[RegionCaptionRecord],
    visual_units: dict[str, VisualUnit],
    output_path: Path,
    tumor_like_concepts: set[str],
) -> None:
    """Save a montage of primary-selector-ranked representative ROI crops."""
    if not selected_records:
        Image.new("RGB", (640, 360), (245, 245, 245)).save(output_path)
        return
    cell_w, cell_h = 320, 380
    cols = min(3, len(selected_records))
    rows = int(math.ceil(len(selected_records) / cols))
    montage = Image.new("RGB", (cols * cell_w, rows * cell_h), (248, 248, 248))
    draw = ImageDraw.Draw(montage)
    reader_cache: dict[str, object] = {}
    for index, record in enumerate(selected_records):
        col = index % cols
        row = index // cols
        x0 = col * cell_w
        y0 = row * cell_h
        unit = visual_units.get(record.region_id)
        image = _read_visual_unit_image(config, unit, reader_cache=reader_cache, max_side=270)
        montage.paste(image, (x0 + 25, y0 + 18))
        score = _display_selection_score(record, tumor_like_concepts=tumor_like_concepts)
        label = "MUSK" if record.roi_selection_primary_model == "musk_zero_shot" else "CONCH"
        aux = "" if record.corrected_conch_margin is None else f"  cCONCH={record.corrected_conch_margin:.2f}"
        draw.text((x0 + 24, y0 + 296), f"{record.region_id}  {label}={score:.2f}{aux}", fill=(20, 20, 20))
        concept_text = ", ".join(f"{_display_concept(item.concept)}:{item.score:.2f}" for item in record.conch_concept_scores[:3])
        _draw_wrapped_text(draw, concept_text, x0 + 24, y0 + 318, max_chars=40, fill=(64, 64, 64))
    montage.save(output_path)


def _read_visual_unit_image(
    config: AppConfig,
    unit: VisualUnit | None,
    *,
    reader_cache: dict[str, object],
    max_side: int,
) -> Image.Image:
    """Read a bounded ROI preview for the montage."""
    if unit is None:
        return Image.new("RGB", (max_side, max_side), (235, 235, 235))
    if unit.image_path and Path(unit.image_path).is_file():
        image = Image.open(unit.image_path).convert("RGB")
        image.thumbnail((max_side, max_side))
        return _fit_on_canvas(image, max_side)
    if unit.lazy_crop is None:
        return Image.new("RGB", (max_side, max_side), (235, 235, 235))

    from lung_wsi_agent_v2.wsi.reader import WSIReader

    pointer = unit.lazy_crop
    reader = reader_cache.get(pointer.wsi_path)
    if reader is None:
        reader = WSIReader(pointer.wsi_path, force_mock=config.mock_mode)
        reader_cache[pointer.wsi_path] = reader
    bbox = pointer.level0_bbox
    level, width, height = _bounded_read_geometry(reader, bbox, max_side=max_side * 3)
    image = reader.read_region(bbox.x, bbox.y, level, width, height).convert("RGB")
    image.thumbnail((max_side, max_side))
    return _fit_on_canvas(image, max_side)


def _bounded_read_geometry(reader: object, bbox: BoundingBox, *, max_side: int) -> tuple[int, int, int]:
    """Choose a WSI level/read size that keeps montage previews bounded."""
    level_downsamples = [float(value) for value in getattr(reader, "level_downsamples", [1.0])]
    best_level = 0
    for level, downsample in enumerate(level_downsamples):
        if max(bbox.width / downsample, bbox.height / downsample) <= max_side:
            best_level = level
            break
        best_level = level
    downsample = level_downsamples[best_level] if level_downsamples else 1.0
    width = max(1, int(round(bbox.width / downsample)))
    height = max(1, int(round(bbox.height / downsample)))
    return best_level, width, height


def _fit_on_canvas(image: Image.Image, side: int) -> Image.Image:
    """Paste an image on a square white canvas."""
    canvas = Image.new("RGB", (side, side), (255, 255, 255))
    x = max(0, (side - image.width) // 2)
    y = max(0, (side - image.height) // 2)
    canvas.paste(image, (x, y))
    return canvas


def _parse_global_registry_payload(raw_text: str, package: GlobalVisualPackage) -> GlobalSlideRegistryPayload:
    """Parse and normalize VLM JSON for the slide-level registry."""
    payload = _extract_json_object(raw_text)
    normalized: dict = {
        "global_tissue_layout": str(payload.get("global_tissue_layout", "")),
        "major_tissue_patterns": [str(item) for item in payload.get("major_tissue_patterns", [])],
        "candidate_diagnostic_entities": _normalize_candidate_entities(
            payload.get("candidate_diagnostic_entities", []),
            package.metadata,
        ),
        "available_roi_list": [
            str(item)
            for item in payload.get(
                "available_roi_list",
                package.metadata.get("available_roi_list", []),
            )
        ],
        "qc_notes": str(payload.get("qc_notes", "")),
    }
    if not normalized["qc_notes"]:
        qc = package.metadata.get("qc", {})
        normalized["qc_notes"] = f"computed QC: {qc.get('status', 'unknown')}"
    return GlobalSlideRegistryPayload.model_validate(normalized)


def _normalize_candidate_entities(raw_entities: object, metadata: dict) -> list[SlideCandidateEntity]:
    """Normalize candidate entities emitted by a VLM."""
    if not isinstance(raw_entities, list):
        return []
    available = {str(item) for item in metadata.get("available_roi_list", [])}
    entities: list[SlideCandidateEntity] = []
    for item in raw_entities:
        if isinstance(item, str):
            entities.append(SlideCandidateEntity(entity=item))
            continue
        if not isinstance(item, dict):
            continue
        supporting_rois = [str(roi) for roi in item.get("supporting_rois", []) if str(roi) in available or not available]
        entities.append(
            SlideCandidateEntity(
                entity=str(item.get("entity", "")).strip() or "unspecified entity",
                spatial_distribution=str(item.get("spatial_distribution", "not specified")),
                supporting_rois=supporting_rois,
                confidence=_normalize_confidence_label(item.get("confidence", "moderate")),
            )
        )
    return entities


def _candidate_entity_from_rois(
    concept: str,
    rois: list[dict],
    *,
    slide_width: int,
    slide_height: int,
) -> SlideCandidateEntity:
    """Build one mock/global candidate search direction from CONCH-retrieved ROI metadata."""
    supporting_rois = [str(roi.get("roi_id", "")) for roi in rois if roi.get("roi_id")]
    max_score = max(
        [
            float(score.get("score", 0.0))
            for roi in rois
            for score in roi.get("top_concept_scores", [])
            if score.get("concept") == concept
        ]
        or [0.0]
    )
    positions = [
        _bbox_position(BoundingBox.model_validate(roi["level0_bbox"]), slide_width=slide_width, slide_height=slide_height)
        for roi in rois
        if "level0_bbox" in roi
    ]
    return SlideCandidateEntity(
        entity=_CONCEPT_TO_ENTITY.get(concept, concept),
        spatial_distribution=_distribution_text(positions),
        supporting_rois=supporting_rois,
        confidence=_score_to_confidence(max_score),
    )


def _compact_global_metadata(metadata: dict) -> dict:
    """Keep the metadata sent to the VLM focused on global registry inputs."""
    return {
        "case_id": metadata.get("case_id"),
        "slide_id": metadata.get("slide_id"),
        "slide_dimensions": metadata.get("slide_dimensions"),
        "tissue": metadata.get("tissue"),
        "qc": metadata.get("qc"),
        "available_roi_list": metadata.get("available_roi_list"),
        "representative_rois": metadata.get("representative_rois"),
    }


def _extract_json_object(raw_text: str) -> dict:
    """Extract a JSON object from plain or fenced VLM output."""
    text = raw_text.strip()
    if text.startswith("```"):
        text = text.strip("`").strip()
        if text.lower().startswith("json"):
            text = text[4:].strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            raise
        payload = json.loads(text[start : end + 1])
    if not isinstance(payload, dict):
        raise ValueError("Global registry output must be a JSON object")
    return payload


def _tumor_likeness_from_scores(scores: list[ConceptScore], tumor_like_concepts: set[str]) -> float:
    """Compute a tumor-likeness summary from CONCH concept scores."""
    values = [float(score.score) for score in scores if score.concept in tumor_like_concepts]
    return round(max(values) if values else 0.0, 6)


def _bbox_text(bbox: BoundingBox) -> str:
    """Human-readable coordinate text."""
    return f"x={bbox.x}, y={bbox.y}, w={bbox.width}, h={bbox.height}"


def _bbox_position(bbox: BoundingBox, *, slide_width: int, slide_height: int) -> str:
    """Convert a level-0 bbox to a coarse slide position."""
    cx = (bbox.x + bbox.width / 2.0) / max(1, slide_width)
    cy = (bbox.y + bbox.height / 2.0) / max(1, slide_height)
    horizontal = "left" if cx < 0.33 else "right" if cx > 0.67 else "central"
    vertical = "upper" if cy < 0.33 else "lower" if cy > 0.67 else "middle"
    return f"{vertical}-{horizontal}"


def _distribution_text(positions: list[str]) -> str:
    """Summarize coarse positions."""
    if not positions:
        return "not specified"
    counts = Counter(positions)
    ranked = [name for name, _ in counts.most_common(3)]
    return " and ".join(ranked) + " tissue regions"


def _score_to_confidence(score: float) -> str:
    """Convert a CONCH retrieval score to a conservative registry confidence label."""
    if score >= 0.45:
        return "moderate"
    if score > 0:
        return "low"
    return "not_assessable"


def _display_concept(concept: str) -> str:
    """Return method-facing concept labels while keeping internal class IDs stable."""
    return "adipose_soft_tissue" if concept == "fat_soft_tissue" else concept


def _normalize_confidence_label(value: object) -> str:
    """Normalize VLM confidence labels."""
    text = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    return text if text in {"low", "moderate", "high", "not_assessable"} else "moderate"


def _display_selection_score(record: RegionCaptionRecord, *, tumor_like_concepts: set[str]) -> float:
    """Return the primary MUSK probability when present, otherwise legacy CONCH value."""
    if record.roi_selection_primary_model == "musk_zero_shot":
        return float(record.roi_selection_primary_probability or 0.0)
    return _tumor_likeness_from_scores(record.conch_concept_scores, tumor_like_concepts)


def _confidence_rank(label: str) -> int:
    """Return a sortable rank for confidence labels."""
    return {"high": 3, "moderate": 2, "low": 1, "not_assessable": 0}.get(label, 0)


def _score_color(score: float) -> tuple[int, int, int, int]:
    """Return an overlay color from tumor-likeness."""
    if score >= 0.75:
        return (214, 56, 79, 255)
    if score >= 0.45:
        return (226, 139, 48, 255)
    return (56, 121, 214, 255)


def _draw_wrapped_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    x: int,
    y: int,
    *,
    max_chars: int,
    fill: tuple[int, int, int],
) -> None:
    """Draw short wrapped text without depending on custom fonts."""
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if len(candidate) > max_chars and current:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    for offset, line in enumerate(lines[:3]):
        draw.text((x, y + offset * 16), line, fill=fill)
