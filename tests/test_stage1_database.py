from __future__ import annotations

import time
from pathlib import Path
from threading import Lock

from lung_wsi_agent_v2.config import (
    AppConfig,
    MorphologyAugmentationConfig,
    RuntimeComponentsConfig,
    Stage1Config,
)
from lung_wsi_agent_v2.schemas import ConceptScore, MorphologyScoreRecord, WSIStaticDatabase
from lung_wsi_agent_v2.stage1.adapters import ConceptScoringResult, MockVLMCaptioner
from lung_wsi_agent_v2.stage1.builder import Stage1DatabaseBuilder
from lung_wsi_agent_v2.stage1.concepts import load_concept_vocabulary
from lung_wsi_agent_v2.stage1.musk_selector import MUSKROIResult
from lung_wsi_agent_v2.stage2.tools import RegionSearchTool, Stage2ToolContext


def _config(tmp_path: Path) -> AppConfig:
    return AppConfig(
        case_id="CASE_V2_TEST",
        slide_id="SLIDE_V2_TEST",
        wsi_path="missing.svs",
        output_dir=str(tmp_path / "outputs"),
        mock_mode=True,
    )


def test_stage1_builds_static_three_layer_database(tmp_path: Path) -> None:
    config = _config(tmp_path)
    database = Stage1DatabaseBuilder().build(config)

    assert database.slide_registry.available_roi_ids
    assert database.region_caption_index
    assert database.patch_crop_inspection_index
    assert database.slide_registry.index_paths["slide_registry"].endswith("slide_registry.json")
    assert database.slide_registry.index_paths["region_caption_index"].endswith("region_caption_index.jsonl")
    assert database.slide_registry.index_paths["patch_crop_inspection_index"].endswith(
        "patch_crop_inspection_index.jsonl"
    )
    assert database.slide_registry.registry_provenance == "stage1_global_vlm_registry"
    assert database.slide_registry.global_tissue_layout
    assert database.slide_registry.global_visual_package_paths["tissue_artifact_overlay"].endswith(
        "tissue_artifact_overlay.png"
    )
    assert database.slide_registry.global_visual_package_paths["representative_roi_montage"].endswith(
        "representative_roi_montage.png"
    )
    assert database.slide_registry.candidate_diagnostic_entities
    assert database.slide_registry.candidate_diagnostic_entities[0].supporting_rois

    database_path = Path(database.slide_registry.index_paths["database"])
    assert database_path.exists()
    reloaded = WSIStaticDatabase.load_json(database_path)
    assert reloaded.slide_id == "SLIDE_V2_TEST"
    assert reloaded.region_caption_index[0].indexing_provenance == "stage1_vlm_indexing"
    first_region = reloaded.region_caption_index[0]
    assert first_region.structured_caption.roi_id == first_region.region_id
    assert first_region.caption_for_retrieval == first_region.structured_caption.caption_for_retrieval
    assert first_region.structured_caption.level0_coordinate
    assert first_region.structured_caption.linked_inspection_unit_ids == first_region.linked_inspection_unit_ids
    assert first_region.conch_top1_top2_margin is not None
    assert first_region.conch_concept_entropy is not None
    assert first_region.conch_retrieval_strength in {"weak", "moderate", "strong"}
    assert first_region.conch_concept_scores[0].concept_rank == 1
    assert first_region.conch_concept_scores[0].raw_similarity is not None
    assert first_region.conch_concept_scores[0].retrieval_strength in {"weak", "moderate", "strong"}
    assert {score.concept for score in first_region.conch_concept_scores} >= {
        "tumor_epithelial",
        "tumor_associated_stroma",
        "necrosis",
        "background_artifact",
    }


def test_stage1_keeps_coordinate_parent_child_links(tmp_path: Path) -> None:
    database = Stage1DatabaseBuilder().build(_config(tmp_path))

    roi_ids = {record.region_id for record in database.region_caption_index}
    crop_by_id = {
        record.inspection_unit_id: record
        for record in database.patch_crop_inspection_index
        if record.unit_type == "crop"
    }
    unit_types = {record.unit_type for record in database.patch_crop_inspection_index}
    roles = {record.inspection_role for record in database.patch_crop_inspection_index}
    assert unit_types == {"crop", "patch"}
    assert "architecture" in roles
    assert "cellular_detail" in roles
    for record in database.patch_crop_inspection_index:
        assert record.parent_region_id in roi_ids
        assert record.level0_bbox.x >= 0
        assert record.level0_bbox.y >= 0
        assert record.magnification > 0
        assert record.lazy_crop is not None
        if record.unit_type == "patch":
            assert record.parent_crop_id is not None
            parent_crop = crop_by_id[record.parent_crop_id]
            center_x, center_y = record.level0_bbox.center()
            assert parent_crop.level0_bbox.x <= center_x < parent_crop.level0_bbox.x + parent_crop.level0_bbox.width
            assert parent_crop.level0_bbox.y <= center_y < parent_crop.level0_bbox.y + parent_crop.level0_bbox.height


class TargetedCONCHScorer:
    """Test scorer that makes late ROI candidates the CONCH-selected regions."""

    def score_region(self, region, vocabulary) -> ConceptScoringResult:
        preferred = {"R004": 0.92, "R005": 0.88}
        tumor_score = preferred.get(region.unit_id, 0.05)
        raw_scores = {
            concept: 0.01
            for concept in vocabulary.class_order
        }
        raw_scores["tumor_epithelial"] = tumor_score
        raw_scores["background_artifact"] = 0.04
        sorted_items = sorted(raw_scores.items(), key=lambda item: item[1], reverse=True)
        top = sorted_items[0][1]
        second = sorted_items[1][1]
        scores = [
            ConceptScore(
                concept=concept,
                score=round(score, 6),
                raw_similarity=round(score, 6),
                raw_logit=round(score, 6),
                concept_rank=rank,
                top1_top2_margin=round(top - second, 6),
                concept_entropy=0.2 if region.unit_id in preferred else 0.9,
                retrieval_strength="strong" if region.unit_id in preferred else "weak",
            )
            for rank, (concept, score) in enumerate(sorted_items, start=1)
        ]
        return ConceptScoringResult(embedding=[tumor_score], scores=scores)


class BatchOnlyCONCHScorer(TargetedCONCHScorer):
    """Expose only the collection path so the builder must use one batch call."""

    def __init__(self) -> None:
        self.batch_calls = 0

    def score_region(self, region, vocabulary) -> ConceptScoringResult:
        raise AssertionError("builder unexpectedly used the per-region CONCH path")

    def score_regions(self, regions, vocabulary) -> dict[str, ConceptScoringResult]:
        self.batch_calls += 1
        return {
            region.unit_id: super(BatchOnlyCONCHScorer, self).score_region(region, vocabulary)
            for region in regions
        }


class ReserveConceptScorer:
    """Give two non-primary candidates query-specific reserve concepts."""

    def score_region(self, region, vocabulary) -> ConceptScoringResult:
        raw_scores = {concept: 0.01 for concept in vocabulary.class_order}
        if region.unit_id in {"R004", "R005"}:
            raw_scores["tumor_epithelial"] = 0.92 if region.unit_id == "R004" else 0.88
        if region.unit_id == "R001":
            raw_scores["necrosis"] = 0.99
        if region.unit_id == "R002":
            raw_scores["inflammation"] = 0.97
        raw_scores["background_artifact"] = 0.04
        sorted_items = sorted(raw_scores.items(), key=lambda item: item[1], reverse=True)
        top, second = sorted_items[0][1], sorted_items[1][1]
        scores = [
            ConceptScore(
                concept=concept,
                score=round(score, 6),
                raw_similarity=round(score, 6),
                raw_logit=round(score, 6),
                concept_rank=rank,
                top1_top2_margin=round(top - second, 6),
                concept_entropy=0.2,
                retrieval_strength="strong",
            )
            for rank, (concept, score) in enumerate(sorted_items, start=1)
        ]
        return ConceptScoringResult(embedding=[top], scores=scores)


class MorphologyTargetScorer(ReserveConceptScorer):
    """Give one non-primary/non-reserve ROI a high independent morphology score."""

    def score_region(self, region, vocabulary) -> ConceptScoringResult:
        base = super().score_region(region, vocabulary)
        morphology_scores = {
            concept: MorphologyScoreRecord(
                score=0.95 if region.unit_id == "R003" and concept == "morph_keratinizing_architecture" else 0.1,
                margin=2.94 if region.unit_id == "R003" and concept == "morph_keratinizing_architecture" else -2.2,
                positive_aggregate=2.94 if region.unit_id == "R003" and concept == "morph_keratinizing_architecture" else -2.2,
                confounder_aggregate=0.0,
            )
            for concept in vocabulary.morphology_groups
        }
        return ConceptScoringResult(
            embedding=base.embedding,
            scores=base.scores,
            morphology_scores=morphology_scores,
        )


class TargetedMUSKRanker:
    """Keep primary selection independent of the reserve CONCH concepts."""

    def score_regions(self, regions):
        return {
            region.unit_id: MUSKROIResult(
                suspicious_margin={"R004": 0.92, "R005": 0.88}.get(region.unit_id, 0.05),
                suspicious_probability={"R004": 0.92, "R005": 0.88}.get(region.unit_id, 0.05),
            )
            for region in regions
        }


class FakeCellFeatureExtractor:
    """Test extractor that emits numeric features only for high-mag patches."""

    def extract_features(self, unit, config) -> dict[str, float]:
        if unit.unit_type != "patch":
            return {}
        return {
            "stardist_segmentation_success": 1.0,
            "stardist_nuclei_count": 17.0,
            "stardist_nuclear_area_fraction": 0.123,
        }


class TrackingSlowCaptioner:
    """Captioner that records concurrent calls without using a real VLM."""

    def __init__(self, delay_seconds: float = 0.05) -> None:
        self.delay_seconds = delay_seconds
        self._base = MockVLMCaptioner()
        self._lock = Lock()
        self.active_calls = 0
        self.max_active_calls = 0

    def caption_region(self, region, linked_inspection_unit_ids=None):
        with self._lock:
            self.active_calls += 1
            self.max_active_calls = max(self.max_active_calls, self.active_calls)
        try:
            time.sleep(self.delay_seconds)
            return self._base.caption_region(region, linked_inspection_unit_ids)
        finally:
            with self._lock:
                self.active_calls -= 1


def test_stage1_selects_final_rois_by_conch_not_tissue_order(tmp_path: Path) -> None:
    config = AppConfig(
        case_id="CONCH_DRIVEN_SELECTION",
        slide_id="CONCH_DRIVEN_SELECTION_SLIDE",
        wsi_path="missing.svs",
        output_dir=str(tmp_path / "outputs"),
        mock_mode=True,
        stage1=Stage1Config(
            max_candidate_rois=2,
            conch_candidate_pool_size=5,
            patches_per_roi=1,
        ),
    )

    database = Stage1DatabaseBuilder(concept_scorer=TargetedCONCHScorer()).build(config)

    assert [record.region_id for record in database.region_caption_index] == ["R004", "R005"]
    assert database.slide_registry.available_roi_ids == ["R004", "R005"]
    assert {record.parent_region_id for record in database.patch_crop_inspection_index} == {"R004", "R005"}
    assert "R001" not in {record.region_id for record in database.region_caption_index}


def test_stage1_reserve_bank_is_vlm_free_and_query_retrievable(tmp_path: Path) -> None:
    config = AppConfig(
        case_id="RESERVE_BANK",
        slide_id="RESERVE_BANK_SLIDE",
        wsi_path="missing.svs",
        output_dir=str(tmp_path / "outputs"),
        mock_mode=True,
        stage1=Stage1Config(
            max_candidate_rois=2,
            conch_candidate_pool_size=5,
            reserve_candidate_count=2,
            reserve_concepts=["necrosis", "inflammation"],
            spatial_nms_distance_roi_size_ratio=0.0,
            patches_per_roi=1,
        ),
    )

    database = Stage1DatabaseBuilder(
        concept_scorer=ReserveConceptScorer(),
        musk_ranker=TargetedMUSKRanker(),
    ).build(config)

    primary = [record for record in database.region_caption_index if record.index_role == "primary"]
    reserve = [
        record
        for record in database.region_caption_index
        if record.index_role == "candidate_bank" and record.trigger_family == "context"
    ]
    assert [record.region_id for record in primary] == ["R004", "R005"]
    assert {record.region_id for record in reserve} == {"R001", "R002"}
    assert all(not record.vlm_caption for record in reserve)
    assert all(record.indexing_provenance == "stage1_candidate_bank_indexing" for record in reserve)
    assert {record.trigger_concept for record in reserve} == {"necrosis", "inflammation"}
    assert all(record.selection_policy == "coverage" for record in reserve)
    assert database.slide_registry.available_roi_ids == ["R004", "R005"]
    assert {record.parent_region_id for record in database.patch_crop_inspection_index} == {
        "R001", "R002", "R004", "R005"
    }

    hits = RegionSearchTool().run(
        Stage2ToolContext(database=database),
        "Are there tumor necrotic changes on this slide?",
        top_k=1,
    )
    assert hits[0].region_id == "R001"
    assert hits[0].index_role == "candidate_bank"
    assert hits[0].trigger_family == "context"


def test_morphology_groups_are_independent_from_main_class_order(tmp_path: Path) -> None:
    vocabulary = load_concept_vocabulary(_config(tmp_path))

    assert len(vocabulary.morphology_groups) == 5
    assert not set(vocabulary.morphology_groups).intersection(vocabulary.class_order)
    assert all(group.positive_prompts and group.confounder_prompts for group in vocabulary.morphology_groups.values())


def test_morphology_score_uses_independent_positive_confounder_margin() -> None:
    import numpy as np
    import torch

    from lung_wsi_agent_v2.models.conch_zeroshot import compute_morphology_scores

    images = np.asarray([[1.0, 0.0]], dtype=np.float32)
    embeddings = {
        "morph_test": (
            torch.tensor([[1.0, 0.0], [1.0, 0.0]]),
            torch.tensor([[0.0, 1.0], [0.0, 1.0]]),
        )
    }
    result = compute_morphology_scores(images, embeddings, logit_scale=2.0)[0]["morph_test"]

    assert result["positive_aggregate"] == 2.0
    assert result["confounder_aggregate"] == 0.0
    assert result["margin"] == 2.0
    assert 0.88 < result["score"] < 0.89


def test_candidate_bank_preserves_context_and_morphology_admission_provenance(
    tmp_path: Path,
) -> None:
    augmentation = MorphologyAugmentationConfig(
        thresholds={"morph_keratinizing_architecture": 0.8},
        min_tumor_likeness=0.0,
        max_per_concept=1,
        max_total_extra_rois=1,
        spatial_nms_enabled=False,
    )
    config = AppConfig(
        case_id="MORPH_AUGMENTATION",
        slide_id="MORPH_AUGMENTATION_SLIDE",
        wsi_path="missing.svs",
        output_dir=str(tmp_path / "outputs"),
        mock_mode=True,
        stage1=Stage1Config(
            max_candidate_rois=2,
            roi_candidate_pool_size=5,
            reserve_candidate_count=1,
            reserve_concepts=["necrosis"],
            patches_per_roi=1,
            morphology_augmentation=augmentation,
        ),
    )
    database = Stage1DatabaseBuilder(
        concept_scorer=MorphologyTargetScorer(),
        musk_ranker=TargetedMUSKRanker(),
    ).build(config)

    sources = {record.region_id: record.selection_source for record in database.region_caption_index}
    assert sources["R004"] == "primary"
    assert sources["R005"] == "primary"
    assert sources["R001"] == "candidate_bank"
    assert sources["R003"] == "candidate_bank"
    context = next(record for record in database.region_caption_index if record.region_id == "R001")
    assert context.trigger_family == "context"
    assert context.selection_policy == "coverage"
    augmented = next(record for record in database.region_caption_index if record.region_id == "R003")
    assert augmented.trigger_concept == "morph_keratinizing_architecture"
    assert augmented.trigger_score == 0.95
    assert augmented.trigger_family == "morphology"
    assert augmented.selection_policy == "threshold"
    assert augmented.primary_selected is False
    assert len(database.morphology_candidate_index) == 5
    assert all(len(record.morphology_scores) == 5 for record in database.morphology_candidate_index)
    audit_by_id = {record.region_id: record for record in database.morphology_candidate_index}
    assert audit_by_id["R001"].selection_source == "candidate_bank"
    assert audit_by_id["R001"].trigger_family == "context"
    assert audit_by_id["R003"].selection_source == "candidate_bank"
    assert audit_by_id["R003"].trigger_family == "morphology"
    assert {unit.parent_region_id for unit in database.patch_crop_inspection_index} >= {"R003"}


def test_stage1_region_captioning_can_run_concurrently(tmp_path: Path) -> None:
    captioner = TrackingSlowCaptioner()
    config = AppConfig(
        case_id="VLM_PARALLEL_CAPTIONS",
        slide_id="VLM_PARALLEL_CAPTIONS_SLIDE",
        wsi_path="missing.svs",
        output_dir=str(tmp_path / "outputs"),
        mock_mode=True,
        stage1=Stage1Config(max_candidate_rois=4, conch_candidate_pool_size=4, patches_per_roi=1),
    )
    config.runtime.vlm.max_concurrent_requests = 4

    database = Stage1DatabaseBuilder(captioner=captioner).build(config)

    assert len(database.region_caption_index) == 4
    assert captioner.max_active_calls > 1


def test_stage1_prefers_batched_concept_scoring(tmp_path: Path) -> None:
    scorer = BatchOnlyCONCHScorer()
    config = AppConfig(
        case_id="CONCH_BATCH",
        slide_id="CONCH_BATCH_SLIDE",
        wsi_path="missing.svs",
        output_dir=str(tmp_path / "outputs"),
        mock_mode=True,
        stage1=Stage1Config(max_candidate_rois=2, conch_candidate_pool_size=4, patches_per_roi=1),
    )

    database = Stage1DatabaseBuilder(concept_scorer=scorer).build(config)

    assert scorer.batch_calls == 1
    assert len(database.morphology_candidate_index) == 4


def test_stage1_writes_structured_cell_features_to_patch_records(tmp_path: Path) -> None:
    config = AppConfig(
        case_id="CELL_FEATURES",
        slide_id="CELL_FEATURES_SLIDE",
        wsi_path="missing.svs",
        output_dir=str(tmp_path / "outputs"),
        mock_mode=True,
        stage1=Stage1Config(max_candidate_rois=1, conch_candidate_pool_size=1, patches_per_roi=1),
    )

    database = Stage1DatabaseBuilder(cell_feature_extractor=FakeCellFeatureExtractor()).build(config)

    patch_records = [record for record in database.patch_crop_inspection_index if record.unit_type == "patch"]
    crop_records = [record for record in database.patch_crop_inspection_index if record.unit_type == "crop"]
    assert patch_records
    assert patch_records[0].cell_level_features["stardist_nuclei_count"] == 17.0
    assert patch_records[0].cell_level_features["stardist_nuclear_area_fraction"] == 0.123
    assert all(not record.cell_level_features for record in crop_records)


def test_v2_wsi_reader_and_tiler_build_indexes(tmp_path: Path) -> None:
    config = AppConfig(
        case_id="V2_WSI_TEST",
        slide_id="V2_WSI_TEST_SLIDE",
        wsi_path="missing.svs",
        output_dir=str(tmp_path / "outputs"),
        mock_mode=True,
        stage1=Stage1Config(
            max_candidate_rois=2,
            patches_per_roi=1,
            roi_level0_size=40000,
            patch_level0_size=40000,
        ),
        runtime=RuntimeComponentsConfig(
            wsi_backend="openslide_tiler",
            low_tile_size=256,
            mid_tile_size=256,
            high_tile_size=256,
        ),
    )

    database = Stage1DatabaseBuilder.from_config(config).build(config)

    assert len(database.region_caption_index) == 2
    assert len(database.patch_crop_inspection_index) == 4
    assert Path(database.slide_registry.index_paths["tile_index"]).exists()
    assert "v2 WSIReader" in "; ".join(database.slide_registry.qc.comments)


def test_conch_and_vlm_fail_open_fall_back_to_mock(tmp_path: Path) -> None:
    config = AppConfig(
        case_id="V2_FAIL_OPEN_TEST",
        slide_id="V2_FAIL_OPEN_TEST_SLIDE",
        wsi_path="missing.svs",
        output_dir=str(tmp_path / "outputs"),
        mock_mode=True,
        stage1=Stage1Config(max_candidate_rois=1, patches_per_roi=1),
        runtime=RuntimeComponentsConfig(
            concept_scorer="conch",
            region_captioner="vlm",
            fail_open=True,
        ),
    )

    database = Stage1DatabaseBuilder.from_config(config).build(config)

    assert len(database.region_caption_index) == 1
    assert database.region_caption_index[0].vlm_caption
    assert database.region_caption_index[0].structured_caption.histology_caption
    assert database.region_caption_index[0].conch_concept_scores
