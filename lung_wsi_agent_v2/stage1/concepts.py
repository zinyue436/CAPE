"""CONCH concept vocabulary loading for Stage 1 database construction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator

from lung_wsi_agent_v2.config import AppConfig


class MorphologyPromptGroup(BaseModel):
    """Independent positive/confounder prompts for one morphology concept."""

    model_config = {"extra": "forbid"}

    positive_prompts: list[str] = Field(min_length=1)
    confounder_prompts: list[str] = Field(min_length=1)

    @field_validator("positive_prompts", "confounder_prompts")
    @classmethod
    def validate_prompts(cls, prompts: list[str]) -> list[str]:
        normalized = [prompt.strip() for prompt in prompts]
        if any(not prompt for prompt in normalized):
            raise ValueError("morphology prompts must be non-empty strings")
        if len(normalized) != len(set(normalized)):
            raise ValueError("morphology prompts must be unique within each prompt set")
        return normalized


class ConceptVocabulary(BaseModel):
    """Database concept vocabulary used by CONCH scoring."""

    model_config = {"extra": "forbid"}

    name: str = "conch_lung_database_concepts"
    version: str = "0.1.0"
    description: str | None = None
    class_order: list[str]
    concept_groups: dict[str, list[str]] = Field(default_factory=dict)
    classnames: dict[str, str | list[str]]
    templates: list[str]
    tumor_likeness_positive_classes: list[str] = Field(default_factory=list)
    tumor_likeness_negative_classes: list[str] = Field(default_factory=list)
    candidate_roi_positive_classes: list[str] = Field(default_factory=list)
    artifact_classes: list[str] = Field(default_factory=list)
    corrected_selector_positive_classes: list[str] = Field(default_factory=list)
    corrected_selector_negative_classes: list[str] = Field(default_factory=list)
    morphology_groups: dict[str, MorphologyPromptGroup] = Field(default_factory=dict)

    def prompt_payload(self) -> dict[str, Any]:
        """Return the payload expected by CONCH zero-shot classifier helpers."""
        return {
            "class_order": self.class_order,
            "classnames": self.classnames,
            "templates": self.templates,
        }


def load_concept_vocabulary(config: AppConfig) -> ConceptVocabulary:
    """Load the configured CONCH concept vocabulary JSON."""
    path = _resolve_config_path(config.stage1.concept_vocabulary_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    vocabulary = ConceptVocabulary.model_validate(payload)
    missing = set(vocabulary.class_order).difference(vocabulary.classnames)
    if missing:
        missing_text = ", ".join(sorted(missing))
        raise ValueError(f"concept vocabulary classnames missing entries for: {missing_text}")
    return vocabulary


def _resolve_config_path(path_text: str) -> Path:
    """Resolve a config path relative to cwd or the v2 project root."""
    path = Path(path_text).expanduser()
    if path.is_file():
        return path
    project_root = Path(__file__).resolve().parents[2]
    candidate = project_root / path
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(f"CONCH concept vocabulary not found: {path_text}")
