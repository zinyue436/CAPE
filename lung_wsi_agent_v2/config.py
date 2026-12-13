"""Configuration models for the v2 framework."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

from lung_wsi_agent_v2.morphology import MORPHOLOGY_CONCEPTS


def default_api_base_url() -> str:
    """Resolve the public endpoint default without embedding a private relay."""
    return (os.environ.get("OPENAI_BASE_URL") or os.environ.get("HEPAAGENT_QWEN_BASE_URL")
            or "https://dashscope.aliyuncs.com/compatible-mode/v1")


class MorphologyAugmentationConfig(BaseModel):
    """Stage-1 morphology-aware candidate augmentation settings."""

    enabled: bool = True
    concepts: list[str] = Field(default_factory=lambda: list(MORPHOLOGY_CONCEPTS))
    thresholds: dict[str, float | None] = Field(
        default_factory=lambda: {concept: None for concept in MORPHOLOGY_CONCEPTS}
    )
    min_tissue_fraction: float = Field(default=0.50, ge=0.0, le=1.0)
    min_quality_score: float = Field(default=0.50, ge=0.0, le=1.0)
    min_tumor_likeness: float = Field(default=0.20, ge=0.0, le=1.0)
    max_per_concept: int = Field(default=1, ge=0)
    max_total_extra_rois: int = Field(default=3, ge=0)
    spatial_nms_enabled: bool = True
    spatial_nms_iou_threshold: float = Field(default=0.30, ge=0.0, le=1.0)
    audit_only_when_threshold_missing: bool = True

    @model_validator(mode="after")
    def validate_concepts_and_thresholds(self) -> "MorphologyAugmentationConfig":
        if len(self.concepts) != len(set(self.concepts)):
            raise ValueError("morphology_augmentation.concepts must be unique")
        unknown_concepts = sorted(set(self.concepts) - set(MORPHOLOGY_CONCEPTS))
        if unknown_concepts:
            raise ValueError(f"unknown morphology augmentation concepts: {unknown_concepts}")
        unknown = sorted(set(self.thresholds) - set(MORPHOLOGY_CONCEPTS))
        if unknown:
            raise ValueError(f"morphology thresholds reference unknown concepts: {unknown}")
        return self


class Stage1Config(BaseModel):
    """Static database construction settings."""

    max_candidate_rois: int = Field(default=5, gt=0)
    conch_candidate_pool_size: int = Field(
        default=32,
        gt=0,
        description="Deprecated compatibility alias for roi_candidate_pool_size.",
    )
    roi_candidate_pool_size: int | None = Field(
        default=None,
        gt=0,
        description=(
            "Maximum tissue/QC-passing low-magnification candidates scored before final ROI selection. "
            "When null, conch_candidate_pool_size is used for backwards compatibility."
        ),
    )
    candidate_sampling_mode: Literal["legacy_tile_id", "adaptive_spatial"] = "adaptive_spatial"
    spatial_grid_samples_per_occupied_cell: int = Field(
        default=2,
        ge=1,
        le=2,
        description="Coverage samples retained per occupied spatial grid cell before global farthest-point fill.",
    )
    spatial_nms_distance_roi_size_ratio: float = Field(
        default=1.0,
        ge=0.0,
        description="Center-distance NMS radius expressed in ROI level-0 widths.",
    )
    reserve_candidate_count: int = Field(
        default=0,
        ge=0,
        description=(
            "Number of VLM-free reserve ROIs retained for query-conditioned PatchInspect. "
            "0 disables the context-reserve policy in the shared candidate bank."
        ),
    )
    reserve_concepts: list[str] = Field(
        default_factory=lambda: ["necrosis", "inflammation", "blood_hemorrhage", "stroma_fibrosis"],
        description=(
            "CONCH concepts used for round-robin reserve coverage. These are retrieval cues only; "
            "they are not diagnoses or Stage 1 VLM findings."
        ),
    )
    morphology_augmentation: MorphologyAugmentationConfig = Field(
        default_factory=MorphologyAugmentationConfig
    )
    patches_per_roi: int = Field(default=4, gt=0)
    roi_magnification: float = Field(default=10.0, gt=0)
    patch_magnification: float = Field(default=40.0, gt=0)
    roi_level0_size: int = Field(default=2048, gt=0)
    patch_level0_size: int = Field(default=512, gt=0)
    concept_vocabulary_path: str = "configs/conch_lung_database_concepts.json"
    representative_local_unit_policy: Literal["top_tissue", "center_grid"] = "top_tissue"


class Stage2Config(BaseModel):
    """Agentic search settings."""

    query: str = (
        "What is the most likely lung tumor type/subtype on this slide: "
        "adenocarcinoma, squamous cell carcinoma, small cell carcinoma, or other? "
        "Base the answer on inspected tumor-rich regions and report supporting and "
        "contradicting morphology."
    )
    top_k_regions: int = Field(default=3, gt=0)
    inspection_units_per_region: int = Field(default=3, gt=0)
    optional_vlm_on_inspect: bool = False
    query_time_global_visual: bool = True
    query_time_global_max_regions: int = Field(default=6, ge=1, le=12)
    max_agent_steps: int = Field(default=8, gt=0)
    max_diagnostic_passes: int = Field(default=3, gt=0)
    max_steps_per_pass: int = Field(default=3, gt=0)
    planner_mode: Literal["rule_only", "llm_guided"] = "rule_only"
    planner_model: str = "qwen3-vl-plus"
    planner_base_url: str = Field(default_factory=default_api_base_url)
    planner_api_key: str | None = None
    planner_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    planner_timeout: int = Field(default=60, gt=0)
    # --- Phase 1: final answer head ---
    # "rule_based" = legacy deterministic _compose_answer (string templates, no model call).
    # "llm" = DVD-style ANSWER head: one VLM call over question + options + collected
    # evidence (+ agent-selected crop pixels) that emits a letter (MCQ) or concise phrase (open).
    answer_head: Literal["rule_based", "llm"] = "rule_based"
    answer_head_max_crops: int = Field(
        default=6,
        ge=0,
        description="Max agent-selected crop images fed to the LLM answer head (0 = text-only head).",
    )
    answer_head_max_tokens_letter: int = Field(default=8, gt=0)
    answer_head_max_tokens_phrase: int = Field(default=64, gt=0)
    morphology_bonus_weight: float = Field(default=0.15, ge=0.0)
    max_morphology_search_candidates_per_step: int = Field(default=2, ge=0, le=2)
    option_conflict_absolute_margin: float = Field(default=0.75, ge=0.0)
    option_conflict_relative_margin: float = Field(default=0.15, ge=0.0, le=1.0)
    option_strong_evidence_contribution: float = Field(default=1.0, ge=0.0)
    option_spatial_iou_threshold: float = Field(default=0.5, ge=0.0, le=1.0)


class MagnificationLevelConfig(BaseModel):
    """Tile settings for one magnification level."""

    target_magnification: float = Field(gt=0)
    tile_size: int = Field(gt=0)
    level0_tile_size: int | None = Field(default=None, gt=0)


class CONCHConfig(BaseModel):
    """CONCH concept-scoring settings."""

    model_name: str = "conch_ViT-B-16"
    checkpoint_path: str = "checkpoints/conch.bin"
    device: str = "cuda:0"
    batch_size: int = Field(
        default=8,
        gt=0,
        description="Number of ROI images embedded per CONCH forward pass.",
    )
    text_template: str = "a histopathology region showing CLASSNAME"
    max_embedding_dims: int | None = Field(
        default=256,
        gt=0,
        description="Cap stored embedding length; set null to store the full CONCH embedding.",
    )


class MUSKConfig(BaseModel):
    """Official local MUSK zero-shot settings used for primary ROI ranking."""

    checkpoint_path: str = "checkpoints/musk.safetensors"
    tokenizer_path: str = "checkpoints/tokenizer.spm"
    source_root: str = "third_party/MUSK"
    device: str = "cuda:0"
    batch_size: int = Field(default=16, gt=0)
    positive_prompts: list[str] = Field(
        default_factory=lambda: [
            "lung adenocarcinoma tumor epithelium",
            "malignant epithelial tumor cells in lung tissue",
            "invasive carcinoma nests in lung parenchyma",
            "tumor-associated desmoplastic stroma surrounding carcinoma",
            "reactive stroma containing infiltrating carcinoma cells",
        ]
    )
    negative_prompts: list[str] = Field(
        default_factory=lambda: [
            "normal benign alveolated lung parenchyma",
            "non-neoplastic lung tissue with open alveolar spaces",
            "benign fibrous or adipose tissue without tumor",
        ]
    )
    artifact_prompts: list[str] = Field(
        default_factory=lambda: ["empty glass slide or out-of-focus tissue artifact"]
    )
    prompt_templates: list[str] = Field(
        default_factory=lambda: [
            "CLASSNAME.",
            "an H&E stained histopathology image of CLASSNAME.",
            "a lung histopathology region showing CLASSNAME.",
            "a photomicrograph showing CLASSNAME.",
        ]
    )


class RegionVLMConfig(BaseModel):
    """Stage 1 VLM settings for global registry and local ROI captions."""

    model: str = "qwen3-vl-plus"
    base_url: str = Field(default_factory=default_api_base_url)
    api_key: str | None = None
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_image_side: int | None = Field(
        default=None,
        gt=0,
        description="Downscale the longest image edge before sending; set null to send at native resolution.",
    )
    image_format: Literal["png", "jpeg"] = Field(
        default="jpeg",
        description="png = lossless (best fidelity); jpeg = smaller payload via jpeg_quality.",
    )
    jpeg_quality: int = Field(default=90, ge=1, le=100)
    max_tokens: int | None = Field(default=1024, gt=0)
    inspect_max_tokens: int = Field(
        default=3072,
        gt=0,
        description=(
            "Dedicated max_tokens for the query-time Patch Inspect VLM. The inspect JSON "
            "schema (multiple finding/claim/evidence arrays) can exceed the shared 1024 cap "
            "and get truncated into unparseable JSON; keep this generous to avoid truncation."
        ),
    )
    max_retries: int = Field(default=3, ge=0)
    retry_sleep_seconds: float = Field(default=2.0, ge=0.0)
    timeout: int = Field(default=120, gt=0)
    max_concurrent_requests: int = Field(
        default=1,
        gt=0,
        description="Maximum concurrent Stage 1 region-caption VLM requests; 1 preserves sequential behavior.",
    )
    crop_dir_name: str = "vlm_region_crops"
    global_package_dir_name: str = "vlm_global_package"
    global_montage_max_rois: int = Field(default=6, gt=0)


class StarDistCellFeatureConfig(BaseModel):
    """40x StarDist nuclei-feature extraction settings."""

    model_name: str = "2D_versatile_he"
    downsample_factor: int = Field(
        default=2,
        gt=0,
        description="Downsample 40x crops before StarDist; 2 maps 40x/0.25umpx to about 20x/0.5umpx.",
    )
    gpu: int | None = Field(
        default=None,
        ge=0,
        description="Optional physical GPU id for StarDist/TensorFlow via CUDA_VISIBLE_DEVICES.",
    )


class RuntimeComponentsConfig(BaseModel):
    """Runtime component settings for v2."""

    wsi_backend: Literal["mock_grid", "openslide_tiler"] = "mock_grid"
    concept_scorer: Literal["mock", "conch"] = "mock"
    roi_selector: Literal["conch", "musk_conch"] = "conch"
    slide_registry_generator: Literal["mock", "vlm"] = "mock"
    region_captioner: Literal["mock", "vlm"] = "mock"
    cell_feature_extractor: Literal["none", "stardist"] = "none"
    fail_open: bool = False
    tile_read_mode: Literal["pyramid", "level0_resized"] = "level0_resized"
    tile_overlap: int = Field(default=0, ge=0)
    low_tile_size: int = Field(default=512, gt=0)
    mid_tile_size: int = Field(default=512, gt=0)
    high_tile_size: int = Field(default=512, gt=0)
    tissue_saturation_threshold: int = Field(default=30, ge=0, le=255)
    tissue_value_threshold: int = Field(default=230, ge=0, le=255)
    min_tissue_ratio: float = Field(default=0.1, ge=0.0, le=1.0)
    max_artifact_ratio: float = Field(default=1.0, ge=0.0, le=1.0)
    save_tiles: bool = False
    confirm_save_tiles: bool = False
    conch: CONCHConfig = Field(default_factory=CONCHConfig)
    musk: MUSKConfig = Field(default_factory=MUSKConfig)
    vlm: RegionVLMConfig = Field(default_factory=RegionVLMConfig)
    stardist: StarDistCellFeatureConfig = Field(default_factory=StarDistCellFeatureConfig)


class AppConfig(BaseModel):
    """Top-level config."""

    case_id: str
    slide_id: str | None = None
    wsi_path: str
    output_dir: str = "outputs"
    mock_mode: bool = True
    thumbnail_max_size: int = Field(default=1024, gt=0)
    stage1: Stage1Config = Field(default_factory=Stage1Config)
    stage2: Stage2Config = Field(default_factory=Stage2Config)
    runtime: RuntimeComponentsConfig = Field(default_factory=RuntimeComponentsConfig)

    @property
    def resolved_slide_id(self) -> str:
        """Return slide_id or case_id fallback."""
        return self.slide_id or self.case_id

    @property
    def case_output_dir(self) -> Path:
        """Return this case's output directory."""
        return Path(self.output_dir) / self.case_id

    @property
    def static_database_dir(self) -> Path:
        """Return the Stage 1 database output directory."""
        return self.case_output_dir / "static_database"

    @property
    def magnification_levels(self) -> dict[Literal["low", "mid", "high"], MagnificationLevelConfig]:
        """Return tiler-ready magnification settings."""
        mid_level0_size = max(self.stage1.patch_level0_size, self.stage1.roi_level0_size // 2)
        return {
            "low": MagnificationLevelConfig(
                target_magnification=self.stage1.roi_magnification,
                tile_size=self.runtime.low_tile_size,
                level0_tile_size=self.stage1.roi_level0_size,
            ),
            "mid": MagnificationLevelConfig(
                target_magnification=20.0,
                tile_size=self.runtime.mid_tile_size,
                level0_tile_size=mid_level0_size,
            ),
            "high": MagnificationLevelConfig(
                target_magnification=self.stage1.patch_magnification,
                tile_size=self.runtime.high_tile_size,
                level0_tile_size=self.stage1.patch_level0_size,
            ),
        }


def load_config(path: str | Path) -> AppConfig:
    """Load a YAML config file."""
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    return AppConfig.model_validate(payload)
