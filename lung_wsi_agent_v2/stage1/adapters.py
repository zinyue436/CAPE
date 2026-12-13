"""Adapter interfaces and mock implementations for Stage 1."""

from __future__ import annotations

import hashlib
import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Protocol

from PIL import Image

from lung_wsi_agent_v2.config import AppConfig
from lung_wsi_agent_v2.io import ensure_dir
from lung_wsi_agent_v2.schemas import (
    BoundingBox,
    ConceptScore,
    MorphologyScoreRecord,
    RegionCaptionRecord,
    StructuredRegionCaption,
    VisualUnit,
)
from lung_wsi_agent_v2.stage1.concepts import ConceptVocabulary

logger = logging.getLogger(__name__)


def _stable_unit_float(unit_id: str, concept: str) -> float:
    """Return a deterministic pseudo-score in [0, 1]."""
    digest = hashlib.sha256(f"{unit_id}:{concept}".encode("utf-8")).hexdigest()
    value = int(digest[:8], 16) / 0xFFFFFFFF
    return round(float(value), 6)


def _normalize_concept(concept: str) -> str:
    """Normalize concept/entity text."""
    return concept.strip().lower().replace(" ", "_")


@dataclass(frozen=True)
class ConceptScoringResult:
    """CONCH-style concept scoring result."""

    embedding: list[float]
    scores: list[ConceptScore]
    morphology_scores: dict[str, MorphologyScoreRecord] = field(default_factory=dict)


@dataclass(frozen=True)
class CaptionResult:
    """VLM captioning result."""

    structured_caption: StructuredRegionCaption
    entities: list[str]
    confidence: float


class ConceptScorer(Protocol):
    """Interface for CONCH-style ROI scoring."""

    def score_region(self, region: VisualUnit, vocabulary: ConceptVocabulary) -> ConceptScoringResult:
        """Score one region against pathology concepts."""

    def score_regions(
        self,
        regions: list[VisualUnit],
        vocabulary: ConceptVocabulary,
    ) -> dict[str, ConceptScoringResult]:
        """Score multiple regions, using a batched backend when available."""


class RegionCaptioner(Protocol):
    """Interface for Stage 1 VLM region captioning."""

    def caption_region(self, region: VisualUnit, linked_inspection_unit_ids: list[str] | None = None) -> CaptionResult:
        """Caption one region and extract candidate entities."""


class EntityExtractor(Protocol):
    """Interface for caption/entity normalization."""

    def extract(self, caption: str, concept_scores: list[ConceptScore]) -> list[str]:
        """Extract pathology entities."""


class MockCONCHConceptScorer:
    """Deterministic mock CONCH scorer for offline development."""

    embedding_dim = 8

    def score_region(self, region: VisualUnit, vocabulary: ConceptVocabulary) -> ConceptScoringResult:
        """Score a region using deterministic pseudo-random concept similarities."""
        concepts = [_normalize_concept(concept) for concept in vocabulary.class_order]
        raw_values = [_stable_unit_float(region.unit_id, concept) for concept in concepts]
        probabilities = _softmax_row(raw_values)
        scores = _build_concept_scores(
            concepts=concepts,
            probabilities=probabilities,
            raw_similarities=raw_values,
            raw_logits=raw_values,
        )
        embedding = [
            _stable_unit_float(region.unit_id, f"embedding_{index}")
            for index in range(self.embedding_dim)
        ]
        morphology_scores: dict[str, MorphologyScoreRecord] = {}
        for concept in vocabulary.morphology_groups:
            raw = _stable_unit_float(region.unit_id, concept)
            margin = (raw - 0.5) * 4.0
            morphology_scores[concept] = MorphologyScoreRecord(
                score=round(1.0 / (1.0 + math.exp(-margin)), 6),
                margin=round(margin, 6),
                positive_aggregate=round(margin, 6),
                confounder_aggregate=0.0,
            )
        return ConceptScoringResult(
            embedding=embedding,
            scores=scores,
            morphology_scores=morphology_scores,
        )

    def score_regions(
        self,
        regions: list[VisualUnit],
        vocabulary: ConceptVocabulary,
    ) -> dict[str, ConceptScoringResult]:
        """Score a region collection while preserving deterministic mock behavior."""
        return {region.unit_id: self.score_region(region, vocabulary) for region in regions}


class RuleBasedEntityExtractor:
    """Simple extractor that combines high-score concepts and caption keyword hits."""

    keyword_entities = {
        "necrosis": "necrosis",
        "necrotic": "necrosis",
        "gland": "tumor_glands",
        "glands": "tumor_glands",
        "epithelial": "tumor_epithelial",
        "desmoplastic": "desmoplastic_stroma",
        "stroma": "stroma",
        "solid": "solid_growth",
        "lymphocyte": "lymphocytes",
        "alveoli": "normal_alveoli",
    }

    def extract(self, caption: str, concept_scores: list[ConceptScore]) -> list[str]:
        """Extract entities from caption text and high concept scores."""
        entities: list[str] = []
        caption_lower = caption.lower()
        for keyword, entity in self.keyword_entities.items():
            if keyword in caption_lower and entity not in entities:
                entities.append(entity)
        for score in concept_scores:
            if score.score >= 0.65 and score.concept not in entities:
                entities.append(score.concept)
        return entities


class MockVLMCaptioner:
    """Deterministic Stage 1 VLM captioner.

    This mock stands in for the real region-caption VLM. It is intentionally only
    used during Stage 1 indexing, not during Region Search.
    """

    caption_templates = {
        "tumor_epithelial": "irregular epithelial nests and gland-like structures in fibrotic stroma",
        "tumor_associated_stroma": "dense desmoplastic stroma with scattered atypical epithelial structures",
        "necrosis": "focal necrotic debris with surrounding viable tumor-like tissue",
        "stroma_fibrosis": "fibrotic stromal tissue with collagenous background",
        "inflammation": "lymphocyte-rich inflammatory region with mixed stromal tissue",
        "normal_alveoli": "relatively preserved alveolar tissue without obvious tumor-like architecture",
        "background_artifact": "mostly background or artifact with limited assessable tissue",
    }

    def __init__(self, entity_extractor: EntityExtractor | None = None) -> None:
        self.entity_extractor = entity_extractor or RuleBasedEntityExtractor()

    def caption_region(self, region: VisualUnit, linked_inspection_unit_ids: list[str] | None = None) -> CaptionResult:
        """Return a deterministic structured caption without consuming CONCH labels."""
        linked_inspection_unit_ids = linked_inspection_unit_ids or []
        template_keys = sorted(self.caption_templates)
        top_concept = template_keys[int(hashlib.sha256(region.unit_id.encode("utf-8")).hexdigest()[:8], 16) % len(template_keys)]
        histology_caption = self.caption_templates.get(
            top_concept,
            "region with mixed histologic tissue patterns",
        )
        entities = self.entity_extractor.extract(histology_caption, [])
        structured = StructuredRegionCaption(
            roi_id=region.unit_id,
            magnification=_format_magnification(region.magnification),
            level0_coordinate=bbox_to_brief_text(region.level0_bbox),
            histology_caption=histology_caption,
            architecture=_mock_architecture_terms(top_concept),
            stroma=_mock_stroma_terms(top_concept),
            inflammation=["lymphocytic infiltrate"] if top_concept == "inflammation" else [],
            necrosis="identified" if top_concept == "necrosis" else "not identified",
            artifact="not prominent",
            candidate_entities=entities,
            confidence="moderate",
            uncertainty="moderate",
            linked_inspection_unit_ids=linked_inspection_unit_ids,
            caption_for_retrieval=_caption_for_retrieval(histology_caption, entities),
        )
        confidence = 0.65
        return CaptionResult(structured_caption=structured, entities=entities, confidence=round(confidence, 6))


class CONCHConceptScorer:
    """CONCH concept scorer for Stage 1 region indexing."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._model = None
        self._preprocess = None
        self._classifier = None
        self._class_order: list[str] = []
        self._classifier_key: tuple[str, ...] | None = None
        self._morphology_embeddings: dict[str, tuple[object, object]] = {}
        self._logit_scale: float = 1.0
        self._readers: dict[str, object] = {}
        self._fallback = MockCONCHConceptScorer()

    def score_region(self, region: VisualUnit, vocabulary: ConceptVocabulary) -> ConceptScoringResult:
        """Score one region using real CONCH embeddings and text concepts."""
        return self.score_regions([region], vocabulary)[region.unit_id]

    def score_regions(
        self,
        regions: list[VisualUnit],
        vocabulary: ConceptVocabulary,
    ) -> dict[str, ConceptScoringResult]:
        """Batch ROI reads and CONCH forwards while preserving per-ROI outputs."""
        if not regions:
            return {}
        try:
            self._ensure_model_and_classifier(vocabulary)
            from lung_wsi_agent_v2.models.conch_zeroshot import (
                compute_morphology_scores,
                embed_images,
                score_embeddings,
            )

            results: dict[str, ConceptScoringResult] = {}
            batch_size = int(self.config.runtime.conch.batch_size)
            normalized_concepts = [_normalize_concept(concept) for concept in self._class_order]
            scale = self._logit_scale if self._logit_scale else 1.0
            max_dims = self.config.runtime.conch.max_embedding_dims
            for start in range(0, len(regions), batch_size):
                batch_regions = regions[start : start + batch_size]
                images = [self._read_region_image(region) for region in batch_regions]
                embeddings = embed_images(
                    self._model,
                    images,
                    self._preprocess,
                    self.config.runtime.conch.device,
                )
                logits = score_embeddings(
                    embeddings,
                    self._classifier,
                    self._class_order,
                    self._logit_scale,
                )
                morphology_payloads = compute_morphology_scores(
                    embeddings,
                    self._morphology_embeddings,
                    self._logit_scale,
                )
                for index, region in enumerate(batch_regions):
                    raw_logits = logits[index].astype(float).tolist()
                    raw_similarities = [value / scale for value in raw_logits]
                    scores = _build_concept_scores(
                        concepts=normalized_concepts,
                        probabilities=_softmax_row(logits[index]),
                        raw_similarities=raw_similarities,
                        raw_logits=raw_logits,
                    )
                    morphology_scores = {
                        concept: MorphologyScoreRecord.model_validate(payload)
                        for concept, payload in morphology_payloads[index].items()
                    }
                    embedding = embeddings[index].astype(float).tolist()
                    if max_dims is not None:
                        embedding = embedding[: int(max_dims)]
                    results[region.unit_id] = ConceptScoringResult(
                        embedding=embedding,
                        scores=scores,
                        morphology_scores=morphology_scores,
                    )
            return results
        except Exception as exc:
            if self.config.runtime.fail_open:
                logger.warning(
                    "CONCH batch scorer failed (%s: %s); falling back to mock scorer.",
                    type(exc).__name__,
                    exc,
                )
                return self._fallback.score_regions(regions, vocabulary)
            raise

    def release_slide_resources(self) -> None:
        """Close per-slide WSI handles without unloading the CONCH model."""
        _close_reader_cache(self._readers)

    def _ensure_model_and_classifier(self, vocabulary: ConceptVocabulary) -> None:
        """Lazy-load CONCH and the text classifier."""
        morphology_signature = tuple(
            "|".join(
                [
                    concept,
                    *group.positive_prompts,
                    "__confounders__",
                    *group.confounder_prompts,
                ]
            )
            for concept, group in sorted(vocabulary.morphology_groups.items())
        )
        normalized = (
            *tuple(_normalize_concept(concept) for concept in vocabulary.class_order),
            "__morphology_groups__",
            *morphology_signature,
        )
        if self._model is not None and self._classifier_key == normalized:
            return
        from conch.open_clip_custom import create_model_from_pretrained  # type: ignore

        from lung_wsi_agent_v2.models.conch_zeroshot import (
            build_morphology_prompt_embeddings,
            build_zero_shot_classifier_ensemble,
            get_logit_scale,
        )

        self._model, self._preprocess = create_model_from_pretrained(
            self.config.runtime.conch.model_name,
            checkpoint_path=self.config.runtime.conch.checkpoint_path,
        )
        self._model = self._model.to(self.config.runtime.conch.device).eval()
        self._logit_scale = get_logit_scale(self._model)
        prompt = vocabulary.prompt_payload()
        self._classifier, self._class_order = build_zero_shot_classifier_ensemble(
            self._model,
            prompt,
            self.config.runtime.conch.device,
        )
        self._morphology_embeddings = build_morphology_prompt_embeddings(
            self._model,
            vocabulary.morphology_groups,
            self.config.runtime.conch.device,
        )
        self._classifier_key = normalized

    def _read_region_image(self, region: VisualUnit) -> Image.Image:
        """Read a region crop through v2 WSIReader or an existing image path."""
        if region.image_path and Path(region.image_path).is_file():
            with Image.open(region.image_path) as image:
                return image.convert("RGB")
        if region.lazy_crop is None:
            raise ValueError(f"region {region.unit_id} has no image_path or lazy_crop")
        from lung_wsi_agent_v2.wsi.reader import WSIReader

        pointer = region.lazy_crop
        reader = self._readers.get(pointer.wsi_path)
        if reader is None:
            reader = WSIReader(pointer.wsi_path, force_mock=self.config.mock_mode)
            self._readers[pointer.wsi_path] = reader
        bbox = pointer.level0_bbox
        image = reader.read_region(bbox.x, bbox.y, 0, bbox.width, bbox.height).convert("RGB")
        if pointer.output_size:
            image.thumbnail((pointer.output_size, pointer.output_size))
        return image


class VLMRegionCaptioner:
    """Stage 1 VLM captioner."""

    def __init__(self, config: AppConfig, entity_extractor: EntityExtractor | None = None) -> None:
        self.config = config
        self.entity_extractor = entity_extractor or RuleBasedEntityExtractor()
        self._fallback = MockVLMCaptioner(entity_extractor=self.entity_extractor)
        self._readers: dict[str, object] = {}
        self._reader_lock = Lock()

    def caption_region(self, region: VisualUnit, linked_inspection_unit_ids: list[str] | None = None) -> CaptionResult:
        """Caption one ROI with the configured VLM backend."""
        linked_inspection_unit_ids = linked_inspection_unit_ids or []
        try:
            from lung_wsi_agent_v2.vlm.describe import (
                DESCRIBER_SYSTEM_PROMPT,
                DESCRIBER_USER_PROMPT,
                VLMConfig,
                describe_roi_image,
            )

            crop_path = self._crop_region_for_vlm(region)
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
            caption = describe_roi_image(
                crop_path,
                vlm_config,
                system_prompt=DESCRIBER_SYSTEM_PROMPT,
                user_prompt=_region_prompt_with_metadata(region, linked_inspection_unit_ids, DESCRIBER_USER_PROMPT),
            )
            structured = _parse_structured_caption(caption, region, linked_inspection_unit_ids)
            entities = _normalize_entities(structured.candidate_entities)
            return CaptionResult(
                structured_caption=structured,
                entities=entities,
                confidence=_confidence_label_to_score(structured.confidence),
            )
        except Exception as exc:
            if self.config.runtime.fail_open:
                logger.warning(
                    "VLM describe failed (%s: %s); falling back to mock captioner.",
                    type(exc).__name__,
                    exc,
                )
                return self._fallback.caption_region(region, linked_inspection_unit_ids)
            raise

    def _crop_region_for_vlm(self, region: VisualUnit) -> Path:
        """Write an ROI crop JPEG for the VLM describe function."""
        crop_dir = ensure_dir(
            self.config.static_database_dir
            / self.config.runtime.vlm.crop_dir_name
        )
        crop_path = crop_dir / f"{region.unit_id}.jpg"
        if crop_path.exists():
            return crop_path
        image = self._read_region_image(region)
        image.save(crop_path, format="JPEG", quality=self.config.runtime.vlm.jpeg_quality)
        return crop_path

    def _read_region_image(self, region: VisualUnit) -> Image.Image:
        """Read one region crop for VLM captioning."""
        if region.image_path and Path(region.image_path).is_file():
            return Image.open(region.image_path).convert("RGB")
        if region.lazy_crop is None:
            raise ValueError(f"region {region.unit_id} has no image_path or lazy_crop")
        from lung_wsi_agent_v2.wsi.reader import WSIReader

        pointer = region.lazy_crop
        bbox = pointer.level0_bbox
        with self._reader_lock:
            reader = self._readers.get(pointer.wsi_path)
            if reader is None:
                reader = WSIReader(pointer.wsi_path, force_mock=self.config.mock_mode)
                self._readers[pointer.wsi_path] = reader
            image = reader.read_region(bbox.x, bbox.y, 0, bbox.width, bbox.height).convert("RGB")
        if pointer.output_size:
            image.thumbnail((pointer.output_size, pointer.output_size))
        return image

    def release_slide_resources(self) -> None:
        """Close per-slide WSI handles while keeping the caption adapter reusable."""
        _close_reader_cache(self._readers)


def _close_reader_cache(readers: dict[str, object]) -> None:
    """Close reader-like objects and empty a per-slide cache."""
    for reader in readers.values():
        close = getattr(reader, "close", None)
        if callable(close):
            close()
    readers.clear()


def _softmax_row(values) -> list[float]:
    """Return softmax probabilities for one row of logits."""
    import numpy as np

    array = np.asarray(values, dtype=float)
    if array.size == 0:
        return []
    shifted = array - np.max(array)
    exp = np.exp(shifted)
    denom = float(np.sum(exp))
    if denom <= 0:
        return [1.0 / float(array.size)] * int(array.size)
    return (exp / denom).astype(float).tolist()


def _build_concept_scores(
    *,
    concepts: list[str],
    probabilities: list[float],
    raw_similarities: list[float],
    raw_logits: list[float],
) -> list[ConceptScore]:
    """Build CONCH concept records as retrieval cues, not diagnostic evidence."""
    if not concepts:
        return []
    if not probabilities or len(probabilities) != len(concepts):
        probabilities = [1.0 / len(concepts)] * len(concepts)
    if not raw_similarities or len(raw_similarities) != len(concepts):
        raw_similarities = [0.0] * len(concepts)
    if not raw_logits or len(raw_logits) != len(concepts):
        raw_logits = [0.0] * len(concepts)
    sorted_indices = sorted(range(len(concepts)), key=lambda index: float(probabilities[index]), reverse=True)
    top_score = float(probabilities[sorted_indices[0]]) if sorted_indices else 0.0
    second_score = float(probabilities[sorted_indices[1]]) if len(sorted_indices) > 1 else 0.0
    margin = round(top_score - second_score, 6)
    entropy = _normalized_entropy(probabilities)
    strength = _retrieval_strength(top_score=top_score, margin=margin, entropy=entropy)
    rank_by_index = {index: rank for rank, index in enumerate(sorted_indices, start=1)}
    scores = [
        ConceptScore(
            concept=concepts[index],
            score=round(float(probabilities[index]), 6),
            raw_similarity=round(float(raw_similarities[index]), 6),
            raw_logit=round(float(raw_logits[index]), 6),
            concept_rank=rank_by_index[index],
            top1_top2_margin=margin,
            concept_entropy=entropy,
            retrieval_strength=strength,
        )
        for index in range(len(concepts))
    ]
    return sorted(scores, key=lambda item: item.score, reverse=True)


def _normalized_entropy(probabilities: list[float]) -> float:
    """Return normalized entropy in [0, 1] for the concept distribution."""
    values = [max(0.0, float(value)) for value in probabilities]
    total = sum(values)
    if total <= 0 or len(values) <= 1:
        return 1.0
    normalized = [value / total for value in values]
    entropy = -sum(value * math.log(value + 1e-12) for value in normalized)
    return round(min(1.0, entropy / math.log(len(values))), 6)


def _retrieval_strength(*, top_score: float, margin: float, entropy: float) -> str:
    """Classify CONCH output strength as a retrieval cue."""
    if top_score >= 0.45 and margin >= 0.15 and entropy <= 0.65:
        return "strong"
    if top_score >= 0.25 and margin >= 0.08 and entropy <= 0.80:
        return "moderate"
    return "weak"


def _format_magnification(value: float) -> str:
    """Format magnification as a compact string."""
    return f"{value:g}x"


def _caption_for_retrieval(histology_caption: str, entities: list[str]) -> str:
    """Build compact retrieval text from caption and entities."""
    entity_text = ", ".join(entities)
    return f"{histology_caption} {entity_text}".strip()


def _normalize_entities(entities: list[str]) -> list[str]:
    """Normalize and deduplicate entity text while preserving readable labels."""
    normalized: list[str] = []
    seen: set[str] = set()
    for entity in entities:
        text = str(entity).strip()
        if not text:
            continue
        key = text.lower().replace("-", " ").replace("_", " ")
        if key in seen:
            continue
        normalized.append(text)
        seen.add(key)
    return normalized


def _region_prompt_with_metadata(region: VisualUnit, linked_inspection_unit_ids: list[str], base_prompt: str) -> str:
    """Attach ROI identity metadata to the local caption prompt."""
    metadata = {
        "roi_id": region.unit_id,
        "magnification": _format_magnification(region.magnification),
        "level0_coordinate": bbox_to_brief_text(region.level0_bbox),
        "linked_inspection_unit_ids": linked_inspection_unit_ids,
    }
    return base_prompt + "\n\nROI metadata JSON:\n" + json.dumps(metadata, ensure_ascii=True)


def _confidence_label_to_score(label: str) -> float:
    """Map VLM confidence labels to numeric storage confidence."""
    return {
        "high": 0.85,
        "moderate": 0.7,
        "low": 0.45,
        "not_assessable": 0.2,
    }.get(str(label).strip().lower(), 0.7)


def _parse_structured_caption(raw_text: str, region: VisualUnit, linked_inspection_unit_ids: list[str]) -> StructuredRegionCaption:
    """Parse JSON returned by the VLM and enforce region identity fields."""
    payload = _extract_json_object(raw_text)
    payload["roi_id"] = region.unit_id
    payload["magnification"] = _format_magnification(region.magnification)
    payload["level0_coordinate"] = bbox_to_brief_text(region.level0_bbox)
    payload["linked_inspection_unit_ids"] = linked_inspection_unit_ids
    if "histology_caption" not in payload and "caption" in payload:
        payload["histology_caption"] = payload["caption"]
    if "candidate_entities" not in payload and "entities" in payload:
        payload["candidate_entities"] = payload["entities"]
    payload.pop("caption", None)
    payload.pop("entities", None)
    if "candidate_entities" not in payload:
        payload["candidate_entities"] = []
    if "confidence" not in payload:
        payload["confidence"] = "moderate"
    payload["confidence"] = _normalize_label(payload["confidence"])
    if "uncertainty" in payload:
        payload["uncertainty"] = _normalize_label(payload["uncertainty"])
    if "caption_for_retrieval" not in payload or not str(payload["caption_for_retrieval"]).strip():
        payload["caption_for_retrieval"] = _caption_for_retrieval(
            str(payload.get("histology_caption", "")),
            [str(item) for item in payload.get("candidate_entities", [])],
        )
    return StructuredRegionCaption.model_validate(payload)


def _normalize_label(value: object) -> str:
    """Normalize confidence/uncertainty labels emitted by the VLM."""
    text = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    return text if text in {"low", "moderate", "high", "not_assessable"} else "moderate"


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
        raise ValueError("VLM structured caption must be a JSON object")
    return payload


def _mock_architecture_terms(concept: str) -> list[str]:
    """Map mock top concept to architecture terms."""
    if concept == "tumor_epithelial":
        return ["glandular", "invasive nests"]
    if concept == "necrosis":
        return ["necrotic debris"]
    if concept == "inflammation":
        return ["inflammatory infiltrate"]
    return []


def _mock_stroma_terms(concept: str) -> list[str]:
    """Map mock top concept to stroma terms."""
    if concept in {"tumor_associated_stroma", "stroma_fibrosis"}:
        return ["desmoplastic" if concept == "tumor_associated_stroma" else "fibrotic"]
    return []


def top_concepts(scores: list[ConceptScore], *, limit: int = 3, min_score: float = 0.5) -> list[str]:
    """Return high-scoring concept names."""
    return [score.concept for score in scores if score.score >= min_score][:limit]


def bbox_to_brief_text(bbox: BoundingBox) -> str:
    """Human-readable coordinate text for logs and findings."""
    return f"x={bbox.x}, y={bbox.y}, w={bbox.width}, h={bbox.height}"
