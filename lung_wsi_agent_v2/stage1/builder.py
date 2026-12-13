"""Stage 1 static WSI database builder."""

from __future__ import annotations

import csv
import json
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from lung_wsi_agent_v2.config import AppConfig
from lung_wsi_agent_v2.io import write_jsonl, write_model_json
from lung_wsi_agent_v2.schemas import (
    BoundingBox,
    MorphologyCandidateAuditRecord,
    PatchCropInspectionRecord,
    RegionCaptionRecord,
    SlideLevelRegistry,
    StructuredRegionCaption,
    VisualUnit,
    WSIStaticDatabase,
)
from lung_wsi_agent_v2.stage1.concepts import ConceptVocabulary, load_concept_vocabulary
from lung_wsi_agent_v2.stage1.adapters import (
    CaptionResult,
    ConceptScorer,
    ConceptScoringResult,
    CONCHConceptScorer,
    MockCONCHConceptScorer,
    MockVLMCaptioner,
    RegionCaptioner,
    VLMRegionCaptioner,
)
from lung_wsi_agent_v2.stage1.cell_features import (
    CellFeatureExtractor,
    NoOpCellFeatureExtractor,
    StarDistCellFeatureExtractor,
)
from lung_wsi_agent_v2.stage1.global_registry import (
    GlobalRegistryGenerator,
    MockGlobalRegistryGenerator,
    VLMGlobalRegistryGenerator,
    build_global_visual_package,
)
from lung_wsi_agent_v2.stage1.pyramid import build_pathology_pyramid
from lung_wsi_agent_v2.stage1.musk_selector import MUSKROIRanker, MUSKROIResult


@dataclass(frozen=True)
class ScoredROICandidate:
    """One ROI candidate with primary selection and auxiliary CONCH signals."""

    region_unit: VisualUnit
    concept_result: ConceptScoringResult
    candidate_relevance: float
    tumor_likeness: float
    primary_model: str = "conch"
    primary_score: float = 0.0
    primary_probability: float | None = None
    corrected_conch_margin: float | None = None


@dataclass(frozen=True)
class ROISelectionOutcome:
    """Deterministic ranked/NMS selection state for the candidate audit."""

    selected_candidates: list[ScoredROICandidate]
    raw_rank_by_region_id: dict[str, int]
    final_rank_by_region_id: dict[str, int]
    status_by_region_id: dict[str, str]
    suppressed_by_region_id: dict[str, str | None]


@dataclass(frozen=True)
class CandidateBankSelection:
    """One VLM-free non-primary ROI retained by a named admission policy."""

    candidate: ScoredROICandidate
    trigger_concept: str
    trigger_score: float
    trigger_margin: float | None
    trigger_family: str
    selection_policy: str


class Stage1DatabaseBuilder:
    """Build a static spatial-semantic WSI database."""

    def __init__(
        self,
        *,
        concept_scorer: ConceptScorer | None = None,
        captioner: RegionCaptioner | None = None,
        global_registry_generator: GlobalRegistryGenerator | None = None,
        cell_feature_extractor: CellFeatureExtractor | None = None,
        musk_ranker: MUSKROIRanker | None = None,
    ) -> None:
        self.concept_scorer = concept_scorer or MockCONCHConceptScorer()
        self.captioner = captioner or MockVLMCaptioner()
        self.global_registry_generator = global_registry_generator or MockGlobalRegistryGenerator()
        self.cell_feature_extractor = cell_feature_extractor or NoOpCellFeatureExtractor()
        self.musk_ranker = musk_ranker

    @classmethod
    def from_config(cls, config: AppConfig) -> "Stage1DatabaseBuilder":
        """Create a builder from runtime component settings."""
        concept_scorer: ConceptScorer
        captioner: RegionCaptioner
        global_registry_generator: GlobalRegistryGenerator
        cell_feature_extractor: CellFeatureExtractor
        concept_scorer = (
            CONCHConceptScorer(config)
            if config.runtime.concept_scorer == "conch"
            else MockCONCHConceptScorer()
        )
        captioner = (
            VLMRegionCaptioner(config)
            if config.runtime.region_captioner == "vlm"
            else MockVLMCaptioner()
        )
        global_registry_generator = (
            VLMGlobalRegistryGenerator(config)
            if config.runtime.slide_registry_generator == "vlm"
            else MockGlobalRegistryGenerator()
        )
        cell_feature_extractor = (
            StarDistCellFeatureExtractor(config)
            if config.runtime.cell_feature_extractor == "stardist"
            else NoOpCellFeatureExtractor()
        )
        musk_ranker = MUSKROIRanker(config) if config.runtime.roi_selector == "musk_conch" else None
        return cls(
            concept_scorer=concept_scorer,
            captioner=captioner,
            global_registry_generator=global_registry_generator,
            cell_feature_extractor=cell_feature_extractor,
            musk_ranker=musk_ranker,
        )

    def configure(self, config: AppConfig) -> None:
        """Rebind per-slide config while retaining already-loaded model instances."""
        for component in (
            self.concept_scorer,
            self.captioner,
            self.global_registry_generator,
            self.cell_feature_extractor,
            self.musk_ranker,
        ):
            if component is not None and hasattr(component, "config"):
                component.config = config

    def release_slide_resources(self) -> None:
        """Release WSI handles while deliberately retaining model weights."""
        for component in (self.concept_scorer, self.captioner, self.musk_ranker):
            release = getattr(component, "release_slide_resources", None)
            if callable(release):
                release()

    def build(self, config: AppConfig) -> WSIStaticDatabase:
        """Build and export the Stage 1 database."""
        self.configure(config)
        pyramid = build_pathology_pyramid(config)
        slide_id = config.resolved_slide_id
        concept_vocabulary = load_concept_vocabulary(config)

        inspection_units_by_parent: dict[str, list[VisualUnit]] = {}
        for local_unit in [*pyramid.crop_units, *pyramid.patch_units]:
            inspection_units_by_parent.setdefault(str(local_unit.parent_id), []).append(local_unit)

        musk_results: dict[str, MUSKROIResult] = {}
        if self.musk_ranker is not None:
            musk_results = self.musk_ranker.score_regions(pyramid.roi_units)

        batch_score = getattr(self.concept_scorer, "score_regions", None)
        if callable(batch_score):
            concept_results = batch_score(pyramid.roi_units, concept_vocabulary)
        else:
            concept_results = {
                region.unit_id: self.concept_scorer.score_region(region, concept_vocabulary)
                for region in pyramid.roi_units
            }

        scored_candidates: list[ScoredROICandidate] = []
        for region_unit in pyramid.roi_units:
            concept_result = concept_results.get(region_unit.unit_id)
            if concept_result is None:
                raise RuntimeError(f"CONCH did not return a score for candidate {region_unit.unit_id}")
            musk_result = musk_results.get(region_unit.unit_id)
            if self.musk_ranker is not None and musk_result is None:
                raise RuntimeError(f"MUSK did not return a score for candidate {region_unit.unit_id}")
            conch_relevance = _candidate_roi_relevance_from_scores(concept_result.scores, concept_vocabulary)
            scored_candidates.append(
                ScoredROICandidate(
                    region_unit=region_unit,
                    concept_result=concept_result,
                    candidate_relevance=conch_relevance,
                    tumor_likeness=_tumor_likeness_from_scores(concept_result.scores, concept_vocabulary),
                    primary_model="musk_zero_shot" if musk_result is not None else "conch",
                    primary_score=float(musk_result.suspicious_margin) if musk_result is not None else conch_relevance,
                    primary_probability=(
                        float(musk_result.suspicious_probability) if musk_result is not None else None
                    ),
                    corrected_conch_margin=_corrected_conch_margin(concept_result.scores, concept_vocabulary),
                )
            )

        selection = _select_roi_candidates(
            scored_candidates,
            max_rois=config.stage1.max_candidate_rois,
            nms_distance_level0=(
                float(config.stage1.roi_level0_size)
                * float(config.stage1.spatial_nms_distance_roi_size_ratio)
            ),
            use_musk=self.musk_ranker is not None,
        )
        selected_candidates = selection.selected_candidates
        context_reserve_candidates = _select_reserve_candidates(
            scored_candidates,
            primary_region_ids={candidate.region_unit.unit_id for candidate in selected_candidates},
            max_reserves=config.stage1.reserve_candidate_count,
            reserve_concepts=config.stage1.reserve_concepts,
            nms_distance_level0=(
                float(config.stage1.roi_level0_size)
                * float(config.stage1.spatial_nms_distance_roi_size_ratio)
            ),
        )
        morphology_reserve_candidates = _select_morphology_augmented_candidates(
            scored_candidates,
            primary_candidates=selected_candidates,
            excluded_region_ids={
                candidate.region_unit.unit_id
                for candidate in [
                    *selected_candidates,
                    *(selection.candidate for selection in context_reserve_candidates),
                ]
            },
            config=config,
        )
        candidate_bank = [*context_reserve_candidates, *morphology_reserve_candidates]
        selected_roi_ids = {candidate.region_unit.unit_id for candidate in selected_candidates}
        selected_roi_units = [candidate.region_unit for candidate in selected_candidates]
        selected_crop_units = [unit for unit in pyramid.crop_units if unit.parent_id in selected_roi_ids]
        selected_patch_units = [unit for unit in pyramid.patch_units if unit.parent_id in selected_roi_ids]

        region_records: list[RegionCaptionRecord] = []
        inspection_records: list[PatchCropInspectionRecord] = []
        tumor_likeness_scores = [candidate.tumor_likeness for candidate in scored_candidates]
        caption_results_by_region = _caption_selected_regions(
            captioner=self.captioner,
            selected_candidates=selected_candidates,
            inspection_units_by_parent=inspection_units_by_parent,
            config=config,
        )

        for candidate in selected_candidates:
            region_unit = candidate.region_unit
            concept_result = candidate.concept_result
            linked_units = inspection_units_by_parent.get(region_unit.unit_id, [])
            linked_inspection_unit_ids = [unit.unit_id for unit in linked_units]
            caption_result = caption_results_by_region[region_unit.unit_id]
            conch_stats = _conch_distribution_stats(concept_result.scores)
            region_records.append(
                RegionCaptionRecord(
                    slide_id=slide_id,
                    region_id=region_unit.unit_id,
                    level0_bbox=region_unit.level0_bbox,
                    magnification=region_unit.magnification,
                    conch_embedding=concept_result.embedding,
                    conch_concept_scores=concept_result.scores,
                    conch_top1_top2_margin=conch_stats["top1_top2_margin"],
                    conch_concept_entropy=conch_stats["concept_entropy"],
                    conch_retrieval_strength=conch_stats["retrieval_strength"],
                    roi_selection_primary_model=candidate.primary_model,
                    roi_selection_primary_score=round(float(candidate.primary_score), 6),
                    roi_selection_primary_probability=(
                        round(float(candidate.primary_probability), 6)
                        if candidate.primary_probability is not None
                        else None
                    ),
                    corrected_conch_margin=(
                        round(float(candidate.corrected_conch_margin), 6)
                        if candidate.corrected_conch_margin is not None
                        else None
                    ),
                    roi_selection_rank=selection.final_rank_by_region_id.get(region_unit.unit_id),
                    selection_source="primary",
                    morphology_scores=concept_result.morphology_scores,
                    primary_selected=True,
                    vlm_caption=caption_result.structured_caption.histology_caption,
                    structured_caption=caption_result.structured_caption,
                    caption_for_retrieval=caption_result.structured_caption.caption_for_retrieval,
                    pathology_entities=caption_result.entities,
                    confidence=caption_result.confidence,
                    linked_inspection_unit_ids=linked_inspection_unit_ids,
                    image_path=region_unit.image_path,
                    lazy_crop=region_unit.lazy_crop,
                )
            )

            for local_unit in linked_units:
                cell_level_features = self.cell_feature_extractor.extract_features(local_unit, config)
                inspection_records.append(
                    PatchCropInspectionRecord(
                        slide_id=slide_id,
                        inspection_unit_id=local_unit.unit_id,
                        unit_type=local_unit.unit_type,
                        parent_region_id=region_unit.unit_id,
                        parent_crop_id=_parent_crop_id(local_unit, linked_units),
                        level0_bbox=local_unit.level0_bbox,
                        magnification=local_unit.magnification,
                        inspection_role=_inspection_role(local_unit),
                        representative_image_path=local_unit.image_path,
                        lazy_crop=local_unit.lazy_crop,
                        tissue_ratio=0.84,
                        artifact_ratio=0.03,
                        morphology_tags=[],
                        cell_level_features=cell_level_features,
                    )
            )

        # All non-primary candidates share one VLM-free bank. Context concepts and
        # morphology concepts retain distinct admission policies and explicit provenance.
        for candidate_rank, bank_item in enumerate(candidate_bank, start=1):
            candidate = bank_item.candidate
            region_unit = candidate.region_unit
            linked_units = inspection_units_by_parent.get(region_unit.unit_id, [])
            linked_inspection_unit_ids = [unit.unit_id for unit in linked_units]
            conch_stats = _conch_distribution_stats(candidate.concept_result.scores)
            candidate_caption = StructuredRegionCaption(
                roi_id=region_unit.unit_id,
                magnification=f"{region_unit.magnification:g}x",
                level0_coordinate=_bbox_to_text(region_unit.level0_bbox),
                histology_caption="",
                confidence="not_assessable",
                uncertainty="not_assessable",
                linked_inspection_unit_ids=linked_inspection_unit_ids,
                caption_for_retrieval="",
            )
            region_records.append(
                RegionCaptionRecord(
                    slide_id=slide_id,
                    region_id=region_unit.unit_id,
                    level0_bbox=region_unit.level0_bbox,
                    magnification=region_unit.magnification,
                    conch_embedding=candidate.concept_result.embedding,
                    conch_concept_scores=candidate.concept_result.scores,
                    conch_top1_top2_margin=conch_stats["top1_top2_margin"],
                    conch_concept_entropy=conch_stats["concept_entropy"],
                    conch_retrieval_strength=conch_stats["retrieval_strength"],
                    roi_selection_primary_model=candidate.primary_model,
                    roi_selection_primary_score=round(float(candidate.primary_score), 6),
                    roi_selection_primary_probability=(
                        round(float(candidate.primary_probability), 6)
                        if candidate.primary_probability is not None
                        else None
                    ),
                    corrected_conch_margin=(
                        round(float(candidate.corrected_conch_margin), 6)
                        if candidate.corrected_conch_margin is not None
                        else None
                    ),
                    roi_selection_rank=candidate_rank,
                    index_role="candidate_bank",
                    selection_source="candidate_bank",
                    morphology_scores=candidate.concept_result.morphology_scores,
                    trigger_concept=bank_item.trigger_concept,
                    trigger_score=round(bank_item.trigger_score, 6),
                    trigger_margin=(
                        round(bank_item.trigger_margin, 6)
                        if bank_item.trigger_margin is not None
                        else None
                    ),
                    trigger_family=bank_item.trigger_family,
                    selection_policy=bank_item.selection_policy,
                    primary_selected=False,
                    vlm_caption="",
                    structured_caption=candidate_caption,
                    caption_for_retrieval="",
                    pathology_entities=[],
                    confidence=0.0,
                    linked_inspection_unit_ids=linked_inspection_unit_ids,
                    image_path=region_unit.image_path,
                    lazy_crop=region_unit.lazy_crop,
                    indexing_provenance="stage1_candidate_bank_indexing",
                )
            )
            for local_unit in linked_units:
                inspection_records.append(
                    PatchCropInspectionRecord(
                        slide_id=slide_id,
                        inspection_unit_id=local_unit.unit_id,
                        unit_type=local_unit.unit_type,
                        parent_region_id=region_unit.unit_id,
                        parent_crop_id=_parent_crop_id(local_unit, linked_units),
                        level0_bbox=local_unit.level0_bbox,
                        magnification=local_unit.magnification,
                        inspection_role=_inspection_role(local_unit),
                        representative_image_path=local_unit.image_path,
                        lazy_crop=local_unit.lazy_crop,
                        tissue_ratio=float(region_unit.tissue_fraction or 0.0),
                        artifact_ratio=max(0.0, 1.0 - float(region_unit.quality_score or 0.0)),
                        morphology_tags=[],
                        cell_level_features={},
                    )
                )

        primary_region_records = sorted(
            [record for record in region_records if record.index_role == "primary"],
            key=lambda record: record.roi_selection_rank or 10**9,
        )
        candidate_bank_records = sorted(
            [record for record in region_records if record.index_role == "candidate_bank"],
            key=lambda record: record.roi_selection_rank or 10**9,
        )
        region_records = [*primary_region_records, *candidate_bank_records]
        available_roi_ids = [record.region_id for record in primary_region_records]
        tumor_likeness_score = (
            max((candidate.primary_probability or 0.0 for candidate in scored_candidates), default=0.0)
            if self.musk_ranker is not None
            else max(tumor_likeness_scores, default=0.0)
        )
        tumor_like_concepts = _tumor_like_concepts(concept_vocabulary)

        global_visual_package = build_global_visual_package(
            config=config,
            pyramid=pyramid,
            region_records=primary_region_records,
            tumor_like_concepts=tumor_like_concepts,
        )
        global_registry = self.global_registry_generator.build_registry(global_visual_package)
        # VLM output may describe the chosen ROIs, but it must not replace the
        # deterministic MUSK ranking and NMS order used for Stage 1 selection.
        registry_roi_ids = available_roi_ids

        out_dir = config.static_database_dir
        slide_registry_path = out_dir / "slide_registry.json"
        region_index_path = out_dir / "region_caption_index.jsonl"
        inspection_index_path = out_dir / "patch_crop_inspection_index.jsonl"
        selection_audit_path = out_dir / "roi_selection_audit.csv"
        morphology_candidate_index_path = out_dir / "morphology_candidate_index.jsonl"
        database_path = out_dir / "database.json"
        candidate_bank_by_id = {
            item.candidate.region_unit.unit_id: item
            for item in candidate_bank
        }
        _write_roi_selection_audit(
            selection_audit_path,
            scored_candidates,
            selection,
            candidate_bank_by_id=candidate_bank_by_id,
        )
        morphology_candidate_index = [
            _morphology_candidate_audit_record(
                candidate,
                primary_ids=selected_roi_ids,
                candidate_bank_by_id=candidate_bank_by_id,
            )
            for candidate in scored_candidates
        ]

        slide_registry = SlideLevelRegistry(
            slide_id=slide_id,
            case_id=config.case_id,
            wsi_path=config.wsi_path,
            thumbnail_path=str(pyramid.thumbnail_path),
            tissue=pyramid.tissue,
            tumor_likeness_score=round(float(tumor_likeness_score), 6),
            global_tissue_layout=global_registry.global_tissue_layout,
            major_tissue_patterns=global_registry.major_tissue_patterns,
            candidate_diagnostic_entities=global_registry.candidate_diagnostic_entities,
            available_roi_ids=registry_roi_ids,
            qc_notes=global_registry.qc_notes,
            qc=pyramid.qc,
            pyramid_units=[pyramid.thumbnail_unit, *selected_roi_units, *selected_crop_units, *selected_patch_units],
            global_visual_package_paths={
                "thumbnail": global_visual_package.thumbnail_path,
                "tissue_artifact_overlay": global_visual_package.tissue_artifact_overlay_path,
                "representative_roi_montage": global_visual_package.representative_roi_montage_path,
                "metadata": global_visual_package.metadata_path,
            },
            index_paths={
                "slide_registry": str(slide_registry_path),
                "region_caption_index": str(region_index_path),
                "patch_crop_inspection_index": str(inspection_index_path),
                "tile_index": str(pyramid.tile_index_path),
                "roi_selection_audit": str(selection_audit_path),
                "morphology_candidate_index": str(morphology_candidate_index_path),
                "candidate_bank_region_count": str(len(candidate_bank_records)),
                "context_reserve_region_count": str(len(context_reserve_candidates)),
                "morphology_reserve_region_count": str(len(morphology_reserve_candidates)),
                "global_visual_package_metadata": global_visual_package.metadata_path,
                "database": str(database_path),
            },
        )

        database = WSIStaticDatabase(
            case_id=config.case_id,
            slide_id=slide_id,
            slide_registry=slide_registry,
            region_caption_index=region_records,
            patch_crop_inspection_index=inspection_records,
            morphology_candidate_index=morphology_candidate_index,
        )
        write_model_json(slide_registry, slide_registry_path)
        write_jsonl(region_records, region_index_path)
        write_jsonl(inspection_records, inspection_index_path)
        write_jsonl(morphology_candidate_index, morphology_candidate_index_path)
        database.save_json(database_path)
        return database

    def build_to_path(self, config: AppConfig) -> Path:
        """Build the database and return the complete JSON path."""
        try:
            database = self.build(config)
            return Path(database.slide_registry.index_paths["database"])
        finally:
            self.release_slide_resources()


def _caption_selected_regions(
    *,
    captioner: RegionCaptioner,
    selected_candidates: list[ScoredROICandidate],
    inspection_units_by_parent: dict[str, list[VisualUnit]],
    config: AppConfig,
) -> dict[str, CaptionResult]:
    """Caption selected ROIs, optionally in parallel for real VLM backends."""
    caption_tasks = [
        (
            candidate.region_unit,
            [unit.unit_id for unit in inspection_units_by_parent.get(candidate.region_unit.unit_id, [])],
        )
        for candidate in selected_candidates
    ]
    max_workers = min(int(config.runtime.vlm.max_concurrent_requests), len(caption_tasks) or 1)
    if max_workers <= 1 or len(caption_tasks) <= 1:
        return {
            region_unit.unit_id: captioner.caption_region(region_unit, linked_inspection_unit_ids)
            for region_unit, linked_inspection_unit_ids in caption_tasks
        }

    results: dict[str, CaptionResult] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_region_id = {
            executor.submit(captioner.caption_region, region_unit, linked_inspection_unit_ids): region_unit.unit_id
            for region_unit, linked_inspection_unit_ids in caption_tasks
        }
        for future in as_completed(future_to_region_id):
            results[future_to_region_id[future]] = future.result()
    return results


def _tumor_likeness_from_scores(scores, vocabulary: ConceptVocabulary) -> float:
    """Compute a simple tumor-likeness aggregate from concept scores."""
    tumor_like = _tumor_like_concepts(vocabulary)
    values = [float(score.score) for score in scores if score.concept in tumor_like]
    return round(max(values) if values else 0.0, 6)


def _candidate_roi_relevance_from_scores(scores, vocabulary: ConceptVocabulary) -> float:
    """Compute CONCH-driven ROI selection relevance from candidate concepts."""
    positive = set(vocabulary.candidate_roi_positive_classes or vocabulary.tumor_likeness_positive_classes)
    values = [float(score.score) for score in scores if score.concept in positive]
    return round(max(values) if values else 0.0, 6)


def _select_roi_candidates(
    candidates: list[ScoredROICandidate],
    *,
    max_rois: int,
    nms_distance_level0: float,
    use_musk: bool,
) -> ROISelectionOutcome:
    """Rank by the configured primary model and apply center-distance NMS.

    In MUSK mode corrected-CONCH is strictly an audit-only auxiliary value: it
    does not affect the ranking or even resolve ties.
    """
    if use_musk:
        ranked = sorted(candidates, key=_musk_candidate_sort_key, reverse=True)
    else:
        ranked = sorted(candidates, key=_conch_candidate_sort_key, reverse=True)
    raw_ranks = {candidate.region_unit.unit_id: index for index, candidate in enumerate(ranked, start=1)}
    selected: list[ScoredROICandidate] = []
    statuses: dict[str, str] = {}
    suppressed_by: dict[str, str | None] = {}
    minimum_distance_sq = max(0.0, float(nms_distance_level0)) ** 2 if use_musk else 0.0

    for candidate in ranked:
        region_id = candidate.region_unit.unit_id
        conflict = next(
            (
                chosen
                for chosen in selected
                if _center_distance_sq(candidate.region_unit.level0_bbox, chosen.region_unit.level0_bbox)
                < minimum_distance_sq
            ),
            None,
        )
        if conflict is not None:
            statuses[region_id] = "suppressed_by_nms"
            suppressed_by[region_id] = conflict.region_unit.unit_id
            continue
        if len(selected) >= max_rois:
            statuses[region_id] = "not_selected_after_top_k"
            suppressed_by[region_id] = None
            continue
        selected.append(candidate)
        statuses[region_id] = "selected"
        suppressed_by[region_id] = None

    final_ranks = {candidate.region_unit.unit_id: index for index, candidate in enumerate(selected, start=1)}
    return ROISelectionOutcome(
        selected_candidates=selected,
        raw_rank_by_region_id=raw_ranks,
        final_rank_by_region_id=final_ranks,
        status_by_region_id=statuses,
        suppressed_by_region_id=suppressed_by,
    )


def _select_reserve_candidates(
    candidates: list[ScoredROICandidate],
    *,
    primary_region_ids: set[str],
    max_reserves: int,
    reserve_concepts: list[str],
    nms_distance_level0: float,
) -> list[CandidateBankSelection]:
    """Retain VLM-free, semantically diverse candidates for query-time inspection.

    Reserve selection never changes the MUSK-ranked primary ROI set. It cycles through
    configured CONCH concepts (for example necrosis and inflammation) and applies NMS
    only within the reserve bank, allowing a reserve to sit near a primary tumor ROI.
    """
    if max_reserves <= 0 or not reserve_concepts:
        return []
    remaining = [
        candidate
        for candidate in candidates
        if candidate.region_unit.unit_id not in primary_region_ids
    ]
    if not remaining:
        return []
    by_concept = {
        concept: sorted(
            remaining,
            key=lambda candidate: _concept_score(candidate, concept),
            reverse=True,
        )
        for concept in reserve_concepts
    }
    cursors = {concept: 0 for concept in reserve_concepts}
    selected: list[CandidateBankSelection] = []
    selected_ids: set[str] = set()
    min_distance_sq = max(0.0, float(nms_distance_level0)) ** 2

    while len(selected) < max_reserves:
        progressed = False
        for concept in reserve_concepts:
            ranked = by_concept[concept]
            while cursors[concept] < len(ranked):
                candidate = ranked[cursors[concept]]
                cursors[concept] += 1
                region_id = candidate.region_unit.unit_id
                if region_id in selected_ids or _concept_score(candidate, concept) <= 0.0:
                    continue
                if any(
                    _center_distance_sq(
                        candidate.region_unit.level0_bbox,
                        chosen.candidate.region_unit.level0_bbox,
                    )
                    < min_distance_sq
                    for chosen in selected
                ):
                    continue
                score = _concept_score(candidate, concept)
                selected.append(
                    CandidateBankSelection(
                        candidate=candidate,
                        trigger_concept=concept,
                        trigger_score=score,
                        trigger_margin=None,
                        trigger_family="context",
                        selection_policy="coverage",
                    )
                )
                selected_ids.add(region_id)
                progressed = True
                break
            if len(selected) >= max_reserves:
                break
        if not progressed:
            break
    return selected


def _select_morphology_augmented_candidates(
    candidates: list[ScoredROICandidate],
    *,
    primary_candidates: list[ScoredROICandidate],
    excluded_region_ids: set[str],
    config: AppConfig,
) -> list[CandidateBankSelection]:
    """Select a small thresholded morphology augmentation without changing primary."""
    augmentation = config.stage1.morphology_augmentation
    if not augmentation.enabled or augmentation.max_total_extra_rois <= 0:
        return []

    selected: list[CandidateBankSelection] = []
    selected_per_concept: dict[str, int] = {}
    primary_boxes = [candidate.region_unit.level0_bbox for candidate in primary_candidates]
    for concept in augmentation.concepts:
        threshold = augmentation.thresholds.get(concept)
        if threshold is None:
            continue
        ranked = sorted(
            candidates,
            key=lambda item: (
                (
                    item.concept_result.morphology_scores[concept].score
                    if concept in item.concept_result.morphology_scores
                    else -1.0
                ),
                item.region_unit.unit_id,
            ),
            reverse=True,
        )
        for candidate in ranked:
            if selected_per_concept.get(concept, 0) >= augmentation.max_per_concept:
                break
            region_id = candidate.region_unit.unit_id
            if region_id in excluded_region_ids or any(
                item.candidate.region_unit.unit_id == region_id for item in selected
            ):
                continue
            tissue_fraction = (
                float(candidate.region_unit.tissue_fraction)
                if candidate.region_unit.tissue_fraction is not None
                else 1.0
            )
            quality_score = (
                float(candidate.region_unit.quality_score)
                if candidate.region_unit.quality_score is not None
                else 1.0
            )
            if tissue_fraction < augmentation.min_tissue_fraction:
                continue
            if quality_score < augmentation.min_quality_score:
                continue
            if candidate.tumor_likeness < augmentation.min_tumor_likeness:
                continue
            score = candidate.concept_result.morphology_scores.get(concept)
            if score is None or score.score < float(threshold):
                continue
            if augmentation.spatial_nms_enabled and any(
                _bbox_iou(candidate.region_unit.level0_bbox, box)
                > augmentation.spatial_nms_iou_threshold
                for box in [
                    *primary_boxes,
                    *(item.candidate.region_unit.level0_bbox for item in selected),
                ]
            ):
                continue
            selected.append(
                CandidateBankSelection(
                    candidate=candidate,
                    trigger_concept=concept,
                    trigger_score=float(score.score),
                    trigger_margin=float(score.margin),
                    trigger_family="morphology",
                    selection_policy="threshold",
                )
            )
            selected_per_concept[concept] = selected_per_concept.get(concept, 0) + 1

    selected.sort(
        key=lambda item: (item.trigger_score, item.candidate.region_unit.unit_id),
        reverse=True,
    )
    return selected[: augmentation.max_total_extra_rois]


def _bbox_iou(first: BoundingBox, second: BoundingBox) -> float:
    """Return level-0 bounding-box intersection over union."""
    left = max(first.x, second.x)
    top = max(first.y, second.y)
    right = min(first.x + first.width, second.x + second.width)
    bottom = min(first.y + first.height, second.y + second.height)
    if right <= left or bottom <= top:
        return 0.0
    intersection = float((right - left) * (bottom - top))
    union = float(first.area + second.area) - intersection
    return intersection / union if union > 0 else 0.0


def _concept_score(candidate: ScoredROICandidate, concept: str) -> float:
    """Return one reserve-concept score, defaulting to zero when unavailable."""
    return next(
        (float(score.score) for score in candidate.concept_result.scores if score.concept == concept),
        0.0,
    )


def _conch_candidate_sort_key(candidate: ScoredROICandidate) -> tuple:
    """Sort ROI candidates using CONCH relevance and distribution quality."""
    top = candidate.concept_result.scores[0] if candidate.concept_result.scores else None
    margin = float(top.top1_top2_margin or 0.0) if top else 0.0
    entropy = float(top.concept_entropy or 1.0) if top else 1.0
    return (
        candidate.candidate_relevance,
        _retrieval_strength_rank(top.retrieval_strength if top else "weak"),
        margin,
        -entropy,
        candidate.tumor_likeness,
        candidate.region_unit.unit_id,
    )


def _musk_candidate_sort_key(candidate: ScoredROICandidate) -> tuple:
    """Stable MUSK-only sort key; corrected-CONCH intentionally is absent."""
    bbox = candidate.region_unit.level0_bbox
    return (
        float(candidate.primary_score),
        -float(bbox.y),
        -float(bbox.x),
        candidate.region_unit.unit_id,
    )


def _center_distance_sq(first: BoundingBox, second: BoundingBox) -> float:
    first_x, first_y = first.center()
    second_x, second_y = second.center()
    return float((first_x - second_x) ** 2 + (first_y - second_y) ** 2)


def _bbox_to_text(bbox: BoundingBox) -> str:
    """Format a level-0 box for a VLM-free reserve record."""
    return f"x={bbox.x}, y={bbox.y}, w={bbox.width}, h={bbox.height}"


def _corrected_conch_margin(scores, vocabulary: ConceptVocabulary) -> float | None:
    """Tumor/stroma-vs-benign CONCH margin used only as a recorded auxiliary."""
    logits = {
        str(score.concept): float(score.raw_logit)
        for score in scores
        if score.raw_logit is not None and math.isfinite(float(score.raw_logit))
    }
    positive_classes = vocabulary.corrected_selector_positive_classes or [
        "tumor_epithelial",
        "tumor_associated_stroma",
    ]
    negative_classes = vocabulary.corrected_selector_negative_classes or [
        "normal_lung",
        "fat_soft_tissue",
        "background_artifact",
    ]
    positive = [logits[name] for name in positive_classes if name in logits]
    negative = [logits[name] for name in negative_classes if name in logits]
    if not positive or not negative:
        return None
    return _logsumexp(positive) - _logsumexp(negative)


def _logsumexp(values: list[float]) -> float:
    maximum = max(values)
    return maximum + math.log(sum(math.exp(value - maximum) for value in values))


def _write_roi_selection_audit(
    path: Path,
    candidates: list[ScoredROICandidate],
    selection: ROISelectionOutcome,
    *,
    candidate_bank_by_id: dict[str, CandidateBankSelection],
) -> None:
    """Write every scored candidate, keeping unselected reasons explicit."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "region_id",
        "x",
        "y",
        "width",
        "height",
        "primary_model",
        "musk_suspicious_margin",
        "musk_suspicious_probability",
        "corrected_conch_margin",
        "conch_candidate_relevance",
        "raw_rank",
        "nms_status",
        "suppressed_by_region_id",
        "final_rank",
        "selection_source",
        "morphology_scores",
        "trigger_concept",
        "trigger_score",
        "trigger_margin",
        "trigger_family",
        "selection_policy",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for candidate in candidates:
            bbox = candidate.region_unit.level0_bbox
            region_id = candidate.region_unit.unit_id
            bank_item = candidate_bank_by_id.get(region_id)
            if region_id in selection.final_rank_by_region_id:
                source = "primary"
            elif bank_item is not None:
                source = "candidate_bank"
            else:
                source = "unselected"
            writer.writerow(
                {
                    "region_id": region_id,
                    "x": bbox.x,
                    "y": bbox.y,
                    "width": bbox.width,
                    "height": bbox.height,
                    "primary_model": candidate.primary_model,
                    "musk_suspicious_margin": candidate.primary_score if candidate.primary_model == "musk_zero_shot" else "",
                    "musk_suspicious_probability": (
                        candidate.primary_probability if candidate.primary_probability is not None else ""
                    ),
                    "corrected_conch_margin": (
                        candidate.corrected_conch_margin if candidate.corrected_conch_margin is not None else ""
                    ),
                    "conch_candidate_relevance": candidate.candidate_relevance,
                    "raw_rank": selection.raw_rank_by_region_id.get(region_id),
                    "nms_status": selection.status_by_region_id.get(region_id, "not_scored"),
                    "suppressed_by_region_id": selection.suppressed_by_region_id.get(region_id) or "",
                    "final_rank": selection.final_rank_by_region_id.get(region_id, ""),
                    "selection_source": source,
                    "morphology_scores": json.dumps(
                        {
                            concept: score.model_dump(mode="json")
                            for concept, score in candidate.concept_result.morphology_scores.items()
                        },
                        sort_keys=True,
                    ),
                    "trigger_concept": bank_item.trigger_concept if bank_item else "",
                    "trigger_score": bank_item.trigger_score if bank_item else "",
                    "trigger_margin": (
                        bank_item.trigger_margin
                        if bank_item and bank_item.trigger_margin is not None
                        else ""
                    ),
                    "trigger_family": bank_item.trigger_family if bank_item else "",
                    "selection_policy": bank_item.selection_policy if bank_item else "",
                }
            )


def _morphology_candidate_audit_record(
    candidate: ScoredROICandidate,
    *,
    primary_ids: set[str],
    candidate_bank_by_id: dict[str, CandidateBankSelection],
) -> MorphologyCandidateAuditRecord:
    """Build the nested score record persisted for every pre-selection candidate."""
    region_id = candidate.region_unit.unit_id
    if region_id in primary_ids:
        source = "primary"
    elif region_id in candidate_bank_by_id:
        source = "candidate_bank"
    else:
        source = "unselected"
    tissue_fraction = (
        float(candidate.region_unit.tissue_fraction)
        if candidate.region_unit.tissue_fraction is not None
        else 1.0
    )
    quality_score = (
        float(candidate.region_unit.quality_score)
        if candidate.region_unit.quality_score is not None
        else 1.0
    )
    bank_item = candidate_bank_by_id.get(region_id)
    return MorphologyCandidateAuditRecord(
        region_id=region_id,
        level0_bbox=candidate.region_unit.level0_bbox,
        tissue_fraction=tissue_fraction,
        quality_score=quality_score,
        tumor_likeness=candidate.tumor_likeness,
        primary_selected=region_id in primary_ids,
        selection_source=source,
        trigger_concept=bank_item.trigger_concept if bank_item else None,
        trigger_family=bank_item.trigger_family if bank_item else None,
        selection_policy=bank_item.selection_policy if bank_item else None,
        morphology_scores=candidate.concept_result.morphology_scores,
    )


def _retrieval_strength_rank(value: str) -> int:
    """Convert CONCH retrieval strength to a sortable rank."""
    return {"strong": 3, "moderate": 2, "weak": 1}.get(value, 0)


def _tumor_like_concepts(vocabulary: ConceptVocabulary) -> set[str]:
    """Return concept names used for tumor-likeness ranking."""
    return set(vocabulary.tumor_likeness_positive_classes or vocabulary.candidate_roi_positive_classes)


def _conch_distribution_stats(scores) -> dict:
    """Return distribution-level CONCH retrieval-cue metadata."""
    if not scores:
        return {
            "top1_top2_margin": None,
            "concept_entropy": None,
            "retrieval_strength": "weak",
        }
    top = scores[0]
    return {
        "top1_top2_margin": top.top1_top2_margin,
        "concept_entropy": top.concept_entropy,
        "retrieval_strength": top.retrieval_strength,
    }


def _inspection_role(unit: VisualUnit) -> str:
    """Assign the inspection role for one local crop/patch unit."""
    if unit.unit_type == "crop":
        return "architecture"
    return "cellular_detail" if unit.magnification >= 30 else "fine_morphology"


def _parent_crop_id(unit: VisualUnit, sibling_units: list[VisualUnit]) -> str | None:
    """Link a high-magnification patch to its containing mid crop, if any."""
    if unit.unit_type == "crop":
        return None
    crops = [candidate for candidate in sibling_units if candidate.unit_type == "crop"]
    for crop in crops:
        if _bbox_center_within(unit.level0_bbox, crop.level0_bbox):
            return crop.unit_id
    for crop in crops:
        if _bbox_intersects(unit.level0_bbox, crop.level0_bbox):
            return crop.unit_id
    return crops[0].unit_id if crops else None


def _bbox_center_within(inner: BoundingBox, outer: BoundingBox) -> bool:
    """Return whether the center of one box falls inside another box."""
    center_x, center_y = inner.center()
    return outer.x <= center_x < outer.x + outer.width and outer.y <= center_y < outer.y + outer.height


def _bbox_intersects(a: BoundingBox, b: BoundingBox) -> bool:
    """Return whether two boxes overlap."""
    return a.x < b.x + b.width and a.x + a.width > b.x and a.y < b.y + b.height and a.y + a.height > b.y
