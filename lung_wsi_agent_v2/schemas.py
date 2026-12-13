"""Shared schemas for the v2 two-stage WSI agent framework."""

from __future__ import annotations

from datetime import datetime, timezone
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from lung_wsi_agent_v2.morphology import MorphologyEvidenceFamily, MorphologyEvidenceStatus


def utc_now() -> datetime:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class StrictBaseModel(BaseModel):
    """Base model that rejects undeclared fields."""

    model_config = {"extra": "forbid"}


class BoundingBox(StrictBaseModel):
    """Level-0 WSI bounding box."""

    x: int = Field(ge=0)
    y: int = Field(ge=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)

    @property
    def area(self) -> int:
        """Return the box area in level-0 pixels."""
        return self.width * self.height

    def center(self) -> tuple[int, int]:
        """Return the integer center coordinate."""
        return (self.x + self.width // 2, self.y + self.height // 2)


class LazyCropPointer(StrictBaseModel):
    """Pointer for reading a crop lazily from the original WSI."""

    wsi_path: str
    level0_bbox: BoundingBox
    target_magnification: float = Field(gt=0)
    output_size: int | None = Field(default=None, gt=0)
    openslide_level: int = Field(default=0, ge=0)


class VisualUnit(StrictBaseModel):
    """One indexed visual unit in the pathology image pyramid."""

    slide_id: str
    unit_id: str
    unit_type: Literal["thumbnail", "roi", "crop", "patch"]
    level0_bbox: BoundingBox
    magnification: float = Field(gt=0)
    openslide_level: int = Field(default=0, ge=0)
    downsample: float = Field(default=1.0, gt=0)
    parent_id: str | None = None
    child_ids: list[str] = Field(default_factory=list)
    image_path: str | None = None
    lazy_crop: LazyCropPointer | None = None
    tissue_fraction: float | None = Field(default=None, ge=0.0, le=1.0)
    quality_score: float | None = Field(default=None, ge=0.0, le=1.0)


class ConceptScore(StrictBaseModel):
    """One CONCH-style relative concept relevance score."""

    concept: str
    score: float = Field(ge=0.0, le=1.0)
    raw_similarity: float | None = None
    raw_logit: float | None = None
    concept_rank: int | None = Field(default=None, ge=1)
    top1_top2_margin: float | None = None
    concept_entropy: float | None = Field(default=None, ge=0.0)
    retrieval_strength: Literal["weak", "moderate", "strong"] = "weak"


class MorphologyScoreRecord(StrictBaseModel):
    """Independent positive-vs-confounder retrieval score for one morphology concept."""

    score: float = Field(ge=0.0, le=1.0)
    margin: float
    positive_aggregate: float
    confounder_aggregate: float


class MorphologyCandidateAuditRecord(StrictBaseModel):
    """Persisted morphology scores for every Stage-1 ROI candidate."""

    region_id: str
    level0_bbox: BoundingBox
    tissue_fraction: float = Field(ge=0.0, le=1.0)
    quality_score: float = Field(ge=0.0, le=1.0)
    tumor_likeness: float = Field(ge=0.0, le=1.0)
    primary_selected: bool = False
    selection_source: Literal["unselected", "primary", "candidate_bank"]
    trigger_concept: str | None = None
    trigger_family: Literal["context", "morphology"] | None = None
    selection_policy: Literal["coverage", "threshold"] | None = None
    morphology_scores: dict[str, MorphologyScoreRecord] = Field(default_factory=dict)


@dataclass(frozen=True)
class MorphologyEvidenceNeed:
    """Structured runtime need emitted by reflection for evidence-seeking search."""

    family: MorphologyEvidenceFamily
    status: MorphologyEvidenceStatus
    relevance_reason: str
    missing_verification_targets: list[str]
    recommended_search_query: str
    priority: float


class TissueMaskSummary(StrictBaseModel):
    """Slide tissue-mask summary."""

    tissue_area_level0: int = Field(ge=0)
    tissue_area_ratio: float = Field(ge=0.0, le=1.0)
    mask_path: str | None = None


class QCArtifactInfo(StrictBaseModel):
    """Simple QC and artifact fields for the static registry."""

    status: Literal["pass", "warning", "reject", "unknown"] = "unknown"
    artifact_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    blur_score: float | None = Field(default=None, ge=0.0, le=1.0)
    comments: list[str] = Field(default_factory=list)


class StructuredRegionCaption(StrictBaseModel):
    """Structured VLM region-caption payload written during Stage 1 indexing."""

    roi_id: str
    magnification: str
    level0_coordinate: str | None = None
    histology_caption: str
    architecture: list[str] = Field(default_factory=list)
    stroma: list[str] = Field(default_factory=list)
    inflammation: list[str] = Field(default_factory=list)
    necrosis: str = "not assessed"
    artifact: str = "not assessed"
    candidate_entities: list[str] = Field(default_factory=list)
    confidence: Literal["low", "moderate", "high", "not_assessable"] = "moderate"
    uncertainty: Literal["low", "moderate", "high", "not_assessable"] = "moderate"
    linked_inspection_unit_ids: list[str] = Field(default_factory=list)
    caption_for_retrieval: str


class SlideCandidateEntity(StrictBaseModel):
    """One global slide-level subject/entity generated from the global visual package."""

    entity: str
    spatial_distribution: str = "not specified"
    supporting_rois: list[str] = Field(default_factory=list)
    confidence: Literal["low", "moderate", "high", "not_assessable"] = "moderate"


class GlobalSlideRegistryPayload(StrictBaseModel):
    """Structured Stage 1A global VLM registry payload."""

    global_tissue_layout: str = ""
    major_tissue_patterns: list[str] = Field(default_factory=list)
    candidate_diagnostic_entities: list[SlideCandidateEntity] = Field(default_factory=list)
    available_roi_list: list[str] = Field(default_factory=list)
    qc_notes: str = ""


class GlobalVisualPackage(StrictBaseModel):
    """Disk-backed visual package passed to the slide-level registry generator."""

    thumbnail_path: str
    tissue_artifact_overlay_path: str
    representative_roi_montage_path: str
    metadata_path: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class SlideLevelRegistry(StrictBaseModel):
    """Global slide registry built in Stage 1."""

    slide_id: str
    case_id: str
    wsi_path: str
    thumbnail_path: str | None = None
    tissue: TissueMaskSummary
    tumor_likeness_score: float = Field(ge=0.0, le=1.0)
    global_tissue_layout: str = ""
    major_tissue_patterns: list[str] = Field(default_factory=list)
    candidate_diagnostic_entities: list[SlideCandidateEntity] = Field(default_factory=list)
    available_roi_ids: list[str] = Field(default_factory=list)
    qc_notes: str = ""
    qc: QCArtifactInfo = Field(default_factory=QCArtifactInfo)
    pyramid_units: list[VisualUnit] = Field(default_factory=list)
    global_visual_package_paths: dict[str, str] = Field(default_factory=dict)
    index_paths: dict[str, str] = Field(default_factory=dict)
    registry_provenance: Literal["stage1_global_vlm_registry"] = "stage1_global_vlm_registry"
    created_at: datetime = Field(default_factory=utc_now)


class RegionCaptionRecord(StrictBaseModel):
    """Region-level semantic index record."""

    slide_id: str
    region_id: str
    level0_bbox: BoundingBox
    magnification: float = Field(gt=0)
    conch_embedding: list[float] = Field(default_factory=list)
    conch_concept_scores: list[ConceptScore] = Field(default_factory=list)
    conch_top1_top2_margin: float | None = None
    conch_concept_entropy: float | None = Field(default=None, ge=0.0)
    conch_retrieval_strength: Literal["weak", "moderate", "strong"] = "weak"
    roi_selection_primary_model: str = "conch"
    roi_selection_primary_score: float | None = None
    roi_selection_primary_probability: float | None = Field(default=None, ge=0.0, le=1.0)
    corrected_conch_margin: float | None = None
    roi_selection_rank: int | None = Field(default=None, ge=1)
    index_role: Literal["primary", "candidate_bank"] = "primary"
    selection_source: Literal["primary", "candidate_bank"] | None = None
    morphology_scores: dict[str, MorphologyScoreRecord] = Field(default_factory=dict)
    trigger_concept: str | None = None
    trigger_score: float | None = Field(default=None, ge=0.0, le=1.0)
    trigger_margin: float | None = None
    trigger_family: Literal["context", "morphology"] | None = None
    selection_policy: Literal["coverage", "threshold"] | None = None
    primary_selected: bool = True
    vlm_caption: str
    structured_caption: StructuredRegionCaption
    caption_for_retrieval: str
    pathology_entities: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    linked_inspection_unit_ids: list[str] = Field(default_factory=list)
    image_path: str | None = None
    lazy_crop: LazyCropPointer | None = None
    indexing_provenance: Literal[
        "stage1_vlm_indexing",
        "stage1_candidate_bank_indexing",
    ] = "stage1_vlm_indexing"

    @model_validator(mode="after")
    def infer_selection_source(self) -> "RegionCaptionRecord":
        """Infer source when loading databases written before selection_source existed."""
        if self.selection_source is None:
            source = {
                "primary": "primary",
                "candidate_bank": "candidate_bank",
            }[self.index_role]
            object.__setattr__(self, "selection_source", source)
        return self


class PatchCropInspectionRecord(StrictBaseModel):
    """Patch/crop-level static inspection index record."""

    slide_id: str
    inspection_unit_id: str
    unit_type: Literal["crop", "patch"]
    parent_region_id: str
    parent_crop_id: str | None = None
    level0_bbox: BoundingBox
    magnification: float = Field(gt=0)
    inspection_role: Literal["architecture", "fine_morphology", "cellular_detail", "artifact_qc"]
    representative_image_path: str | None = None
    lazy_crop: LazyCropPointer | None = None
    tissue_ratio: float = Field(ge=0.0, le=1.0)
    artifact_ratio: float = Field(ge=0.0, le=1.0)
    morphology_tags: list[str] = Field(default_factory=list)
    cell_level_features: dict[str, float] = Field(default_factory=dict)


class WSIStaticDatabase(StrictBaseModel):
    """Static Stage 1 spatial-semantic WSI database."""

    db_version: str = "0.2.0"
    case_id: str
    slide_id: str
    slide_registry: SlideLevelRegistry
    region_caption_index: list[RegionCaptionRecord] = Field(default_factory=list)
    patch_crop_inspection_index: list[PatchCropInspectionRecord] = Field(default_factory=list)
    morphology_candidate_index: list[MorphologyCandidateAuditRecord] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)

    def save_json(self, path: str | Path) -> Path:
        """Save the complete database JSON."""
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return output_path

    @classmethod
    def load_json(cls, path: str | Path) -> "WSIStaticDatabase":
        """Load the complete database JSON."""
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))


class BrowseResult(StrictBaseModel):
    """Stage 2 slide-level browse result."""

    slide_id: str
    query: str = ""
    mode: Literal["semantic", "spatial_coverage", "hybrid"] = "hybrid"
    top_k: int = Field(default=8, ge=1, le=32)
    global_slide_summary: str = ""
    query_related_observation: str = ""
    query_visual_called: bool = False
    query_visual_answer: str = ""
    query_visual_findings: list[str] = Field(default_factory=list)
    query_visual_sufficiency: Literal["sufficient", "partial", "insufficient", "not_assessable"] = "not_assessable"
    query_visual_recommended_next_step: Literal["answer", "region_search", "patch_inspect", "unknown"] = "unknown"
    query_visual_region_ids: list[str] = Field(default_factory=list)
    query_visual_image_paths: list[str] = Field(default_factory=list)
    tissue_area_ratio: float
    tumor_likeness_score: float
    candidate_entities: list[SlideCandidateEntity]
    candidate_pathology_entities: list[SlideCandidateEntity] = Field(default_factory=list)
    entity_to_roi_links: dict[str, list[str]] = Field(default_factory=dict)
    spatial_distributions: dict[str, str] = Field(default_factory=dict)
    available_roi_ids: list[str]
    suggested_roi_ids: list[str] = Field(default_factory=list)
    representative_region_ids: list[str] = Field(default_factory=list)
    representative_regions: list[dict[str, Any]] = Field(default_factory=list)
    matched_entities: list[str] = Field(default_factory=list)
    spatial_coverage: dict[str, Any] = Field(default_factory=dict)
    visual_refs: dict[str, str] = Field(default_factory=dict)
    available_search_directions: list[str] = Field(default_factory=list)
    qc_status: str
    global_tissue_layout: str = ""
    major_tissue_patterns: list[str] = Field(default_factory=list)
    qc_notes: str = ""
    artifact_notes: str = ""
    comments: list[str] = Field(default_factory=list)


class RegionSearchHit(StrictBaseModel):
    """One Region Search hit from the region-level caption index."""

    region_id: str
    score: float = Field(ge=0.0)
    score_components: dict[str, float] = Field(default_factory=dict)
    rank: int = Field(default=0, ge=0)
    index_role: Literal["primary", "candidate_bank"] = "primary"
    selection_source: Literal["primary", "candidate_bank"] = "primary"
    trigger_concept: str | None = None
    trigger_family: Literal["context", "morphology"] | None = None
    selection_policy: Literal["coverage", "threshold"] | None = None
    query: str = ""
    target_evidence_family: MorphologyEvidenceFamily | None = None
    matched_morphology_concept: str | None = None
    morphology_score: float | None = Field(default=None, ge=0.0, le=1.0)
    morphology_bonus: float = Field(default=0.0, ge=0.0)
    base_search_score: float = Field(default=0.0, ge=0.0)
    final_search_score: float = Field(default=0.0, ge=0.0)
    matched_fields: list[str] = Field(default_factory=list)
    caption: str
    matched_caption: str = ""
    entities: list[str] = Field(default_factory=list)
    matched_entities: list[str] = Field(default_factory=list)
    concept_scores: list[ConceptScore] = Field(default_factory=list)
    query_concept_scores: list[ConceptScore] = Field(default_factory=list)
    top_conch_scores: list[ConceptScore] = Field(default_factory=list)
    conch_similarity: float = Field(default=0.0, ge=0.0, le=1.0)
    conch_retrieval_strength: Literal["weak", "moderate", "strong"] = "weak"
    query_concept_margin: float | None = None
    caption_evidence: list[str] = Field(default_factory=list)
    entity_evidence: list[str] = Field(default_factory=list)
    conch_retrieval_cues: list[str] = Field(default_factory=list)
    local_verification_status: Literal["requires_patch_inspect", "not_verified", "verified"] = "requires_patch_inspect"
    level0_bbox: BoundingBox | None = None
    coordinate: str = ""
    linked_inspection_unit_ids: list[str] = Field(default_factory=list)
    representative_inspection_unit_ids: list[str] = Field(default_factory=list)
    retrieval_reason: str = ""
    why_matches: list[str] = Field(default_factory=list)
    image_path: str | None = None


class LocalInspectionObservation(StrictBaseModel):
    """One local crop/patch observation used by Patch Inspect."""

    inspection_unit_id: str
    unit_type: Literal["crop", "patch"]
    inspection_role: Literal["architecture", "fine_morphology", "cellular_detail", "artifact_qc"]
    parent_crop_id: str | None = None
    level0_bbox: BoundingBox
    coordinate: str
    magnification: float = Field(gt=0)
    image_reference: str | None = None
    morphology_findings: list[str] = Field(default_factory=list)
    cellular_findings: list[str] = Field(default_factory=list)
    supporting_claims: list[str] = Field(default_factory=list)
    contradicting_claims: list[str] = Field(default_factory=list)
    uncertainty: Literal["low", "moderate", "high"] = "moderate"


class PatchInspectionUnitEvidence(StrictBaseModel):
    """Claim-specific visual evidence for one query-time crop/patch unit."""

    unit_id: str
    magnification: str = ""
    inspection_role: Literal["architecture", "fine_morphology", "cellular_detail", "artifact_qc"] | str = ""
    finding: str = ""
    supports_claim: bool = False


class EvidenceFinding(StrictBaseModel):
    """One option-specific visual finding from a query-time inspection."""

    text: str
    polarity: Literal["positive", "negative"]
    strength: Literal[-2, -1, 1, 2]
    specificity: Literal["specific", "compatible", "absence_only"]
    confidence: float = Field(ge=0.0, le=1.0)
    morphology_basis: str = ""


class OptionAssessment(StrictBaseModel):
    """Per-option findings for one ROI; overall level is summary-only."""

    findings: list[EvidenceFinding] = Field(default_factory=list)
    overall_support_level: int = Field(default=0, ge=-2, le=2)


class PatchInspectionResult(StrictBaseModel):
    """Patch Inspect result for one ROI."""

    region_id: str
    query: str = ""
    sub_query: str = ""
    claim: str = ""
    visual_support: Literal["supported", "not_supported", "equivocal", "not_assessable"] = "not_assessable"
    architecture_findings: list[str] = Field(default_factory=list)
    fine_morphology_findings: list[str] = Field(default_factory=list)
    image_quality: Literal["adequate", "limited", "poor", "not_assessable"] = "not_assessable"
    inspected_unit_ids: list[str] = Field(default_factory=list)
    selected_units: list[str] = Field(default_factory=list)
    morphology_findings: list[str] = Field(default_factory=list)
    cellular_findings: list[str] = Field(default_factory=list)
    image_references: list[str] = Field(default_factory=list)
    supporting_claims: list[str] = Field(default_factory=list)
    contradicting_claims: list[str] = Field(default_factory=list)
    uncertainty: Literal["low", "moderate", "high"] = "moderate"
    verification_status: Literal["not_verified", "verified", "contradicted", "not_assessable"] = "not_verified"
    retrieval_notes: list[str] = Field(default_factory=list)
    verified_evidence: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    optional_vlm_called: bool = False
    evidence_units: list[PatchInspectionUnitEvidence] = Field(default_factory=list)
    option_assessments: dict[str, OptionAssessment] = Field(default_factory=dict)
    inspection_observations: list[LocalInspectionObservation] = Field(default_factory=list)
    inspection_records: list[PatchCropInspectionRecord] = Field(default_factory=list)


class DynamicEvidenceItem(StrictBaseModel):
    """One query-time evidence item written during Stage 2."""

    evidence_id: str
    stage: Literal["stage2_agentic_search"] = "stage2_agentic_search"
    tool_name: Literal["slide_level_browse", "region_search", "patch_inspect"]
    pass_id: int | None = None
    pass_objective: str = ""
    agent_step: int | None = None
    query: str
    finding: str
    observation: str = ""
    rationale: str = ""
    confidence: float = Field(ge=0.0, le=1.0)
    evidence_type: Literal[
        "retrieval_cue",
        "visible_caption_evidence",
        "local_morphology_evidence",
        "mixed",
        "contradiction",
        "uncertainty",
    ] = "mixed"
    evidence_tags: list[str] = Field(default_factory=list)
    linked_static_ids: list[str] = Field(default_factory=list)
    retrieval_metadata: dict[str, Any] = Field(default_factory=dict)
    confirmed_visual_evidence: dict[str, Any] = Field(default_factory=dict)
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)


class DynamicEvidenceBank(StrictBaseModel):
    """Dynamic Stage 2 evidence trajectory for one user query."""

    case_id: str
    slide_id: str
    query: str
    source_database_path: str | None = None
    diagnostic_passes: list[dict[str, Any]] = Field(default_factory=list)
    planner_trace: list[dict[str, Any]] = Field(default_factory=list)
    items: list[DynamicEvidenceItem] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)

    def add_diagnostic_pass(self, summary: dict[str, Any]) -> None:
        """Append one pass-level diagnostic reflection summary."""
        self.diagnostic_passes.append(summary)

    def add_planner_trace(self, decision: dict[str, Any]) -> None:
        """Append one bounded-planner decision trace."""
        self.planner_trace.append(decision)

    def add_item(self, item: DynamicEvidenceItem) -> None:
        """Append an evidence item."""
        self.items.append(item)

    def save_json(self, path: str | Path) -> Path:
        """Save the dynamic evidence bank."""
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return output_path
