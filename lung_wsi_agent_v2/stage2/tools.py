"""Stage 2 tools over the static WSI database."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from lung_wsi_agent_v2.config import AppConfig
from lung_wsi_agent_v2.morphology import (
    MorphologyEvidenceFamily,
    infer_direct_query_evidence_family,
    morphology_concept_for_family,
)
from lung_wsi_agent_v2.schemas import (
    BrowseResult,
    ConceptScore,
    EvidenceFinding,
    LocalInspectionObservation,
    OptionAssessment,
    PatchCropInspectionRecord,
    PatchInspectionUnitEvidence,
    PatchInspectionResult,
    RegionCaptionRecord,
    RegionSearchHit,
    WSIStaticDatabase,
)

PatchInspectVLMFn = Callable[[list[str], str, list[str]], str | dict[str, Any]]
GlobalBrowseVLMFn = Callable[[list[str], str, list[str]], str | dict[str, Any]]


@dataclass(frozen=True)
class Stage2ToolContext:
    """Read-only context for Stage 2 tools."""

    database: WSIStaticDatabase
    app_config: AppConfig | None = None
    inspection_image_dir: str | None = None


@dataclass(frozen=True)
class _RegionCandidate:
    """Internal auditable representation used by multi-objective retrieval."""

    record: RegionCaptionRecord
    semantic_score: float
    matched_fields: list[str]
    query_concepts: list[ConceptScore]
    why_matches: list[str]
    score_components: dict[str, float]


class SlideLevelBrowseTool:
    """Query the Stage 1 registry and region index for a global observation."""

    name = "slide_level_browse"

    def __init__(self, vlm_inspector: GlobalBrowseVLMFn | None = None) -> None:
        self.vlm_inspector = vlm_inspector

    def run(
        self,
        context: Stage2ToolContext,
        *,
        query: str = "",
        mode: str = "hybrid",
        top_k: int = 8,
        query_visual: bool = False,
    ) -> BrowseResult:
        """Return a query-conditioned global observation over static Stage 1 data."""
        query = str(query).strip()
        if mode not in {"semantic", "spatial_coverage", "hybrid"}:
            raise ValueError(f"unsupported browse mode: {mode}")
        top_k = max(1, min(32, int(top_k)))
        registry = context.database.slide_registry
        entity_to_roi_links = {
            entity.entity: entity.supporting_rois
            for entity in registry.candidate_diagnostic_entities
        }
        spatial_distributions = {
            entity.entity: entity.spatial_distribution
            for entity in registry.candidate_diagnostic_entities
        }
        registry_suggested_ids = _dedupe(
            [
                roi_id
                for entity in registry.candidate_diagnostic_entities
                for roi_id in entity.supporting_rois
            ]
            + registry.available_roi_ids
        )
        semantic_hits = (
            RegionSearchTool().run(context, query=query, top_k=top_k)
            if query and mode in {"semantic", "hybrid"}
            else []
        )
        semantic_ids = [hit.region_id for hit in semantic_hits]
        spatial_records = (
            _browse_spatial_records(context.database.region_caption_index, top_k=top_k)
            if mode in {"spatial_coverage", "hybrid"}
            else []
        )
        spatial_ids = [record.region_id for record in spatial_records]
        if mode == "semantic":
            representative_ids = semantic_ids
        elif mode == "spatial_coverage":
            representative_ids = spatial_ids
        else:
            semantic_quota = max(1, (top_k + 1) // 2)
            representative_ids = _dedupe(
                [*semantic_ids[:semantic_quota], *spatial_ids, *semantic_ids]
            )[:top_k]
        if not representative_ids:
            representative_ids = registry_suggested_ids[:top_k]
        records_by_id = {
            record.region_id: record
            for record in context.database.region_caption_index
        }
        representative_regions = [
            _browse_region_payload(records_by_id[region_id])
            for region_id in representative_ids
            if region_id in records_by_id
        ]
        matched_entities = _browse_matched_entities(
            query,
            registry.candidate_diagnostic_entities,
        )
        coverage = _browse_spatial_coverage(
            representative_ids,
            records_by_id=records_by_id,
            database=context.database,
        )
        suggested_roi_ids = _dedupe(
            [*representative_ids, *registry_suggested_ids]
        )[: max(6, top_k)]
        search_directions = _available_search_directions(registry)
        summary = _global_slide_summary(
            tissue_layout=registry.global_tissue_layout,
            patterns=registry.major_tissue_patterns,
            entities=[entity.entity for entity in registry.candidate_diagnostic_entities],
            qc_notes=registry.qc_notes,
            suggested_roi_ids=suggested_roi_ids,
        )
        query_observation = _query_related_browse_observation(
            query=query,
            mode=mode,
            matched_entities=matched_entities,
            representative_regions=representative_regions,
            spatial_coverage=coverage,
            fallback_summary=summary,
        )
        visual_refs = {
            key: value
            for key, value in {
                "thumbnail": registry.thumbnail_path or "",
                **registry.global_visual_package_paths,
            }.items()
            if value
        }
        query_visual_called = False
        query_visual_answer = ""
        query_visual_findings: list[str] = []
        query_visual_sufficiency = "not_assessable"
        query_visual_recommended_next_step = "unknown"
        query_visual_region_ids: list[str] = []
        query_visual_image_paths: list[str] = []
        if query_visual:
            query_visual_called = True
            try:
                payload, query_visual_region_ids, query_visual_image_paths = self._run_query_visual_browse(
                    context=context,
                    query=query,
                    representative_ids=representative_ids,
                    visual_refs=visual_refs,
                )
                query_visual_answer = str(payload.get("answer") or "").strip()
                query_visual_findings = _string_list(payload.get("findings"))
                sufficiency = str(payload.get("sufficiency") or "").strip().lower()
                if sufficiency in {"sufficient", "partial", "insufficient"}:
                    query_visual_sufficiency = sufficiency
                next_step = str(payload.get("recommended_next_step") or "").strip().lower()
                if next_step in {"answer", "region_search", "patch_inspect"}:
                    query_visual_recommended_next_step = next_step
                if query_visual_answer:
                    details = "; ".join(query_visual_findings[:6])
                    query_observation = (
                        f"{query_visual_answer} Findings: {details}"
                        if details
                        else query_visual_answer
                    )
            except Exception as exc:
                query_visual_answer = (
                    "Query-specific global visual browse was not assessable: "
                    f"{type(exc).__name__}: {exc}"
                )
        return BrowseResult(
            slide_id=registry.slide_id,
            query=query,
            mode=mode,
            top_k=top_k,
            global_slide_summary=summary,
            query_related_observation=query_observation,
            query_visual_called=query_visual_called,
            query_visual_answer=query_visual_answer,
            query_visual_findings=query_visual_findings,
            query_visual_sufficiency=query_visual_sufficiency,
            query_visual_recommended_next_step=query_visual_recommended_next_step,
            query_visual_region_ids=query_visual_region_ids,
            query_visual_image_paths=query_visual_image_paths,
            tissue_area_ratio=registry.tissue.tissue_area_ratio,
            tumor_likeness_score=registry.tumor_likeness_score,
            candidate_entities=registry.candidate_diagnostic_entities,
            candidate_pathology_entities=registry.candidate_diagnostic_entities,
            entity_to_roi_links=entity_to_roi_links,
            spatial_distributions=spatial_distributions,
            available_roi_ids=registry.available_roi_ids,
            suggested_roi_ids=suggested_roi_ids,
            representative_region_ids=representative_ids,
            representative_regions=representative_regions,
            matched_entities=matched_entities,
            spatial_coverage=coverage,
            visual_refs=visual_refs,
            available_search_directions=search_directions,
            qc_status=registry.qc.status,
            global_tissue_layout=registry.global_tissue_layout,
            major_tissue_patterns=registry.major_tissue_patterns,
            qc_notes=registry.qc_notes,
            artifact_notes=registry.qc_notes,
            comments=registry.qc.comments,
        )

    def _run_query_visual_browse(
        self,
        *,
        context: Stage2ToolContext,
        query: str,
        representative_ids: list[str],
        visual_refs: dict[str, str],
    ) -> tuple[dict[str, Any], list[str], list[str]]:
        image_paths, labels, region_ids = _global_query_image_paths(
            context,
            representative_ids=representative_ids,
            visual_refs=visual_refs,
        )
        if not image_paths:
            raise RuntimeError("no Stage 1 or candidate-bank images could be resolved")
        records = {
            record.region_id: record
            for record in context.database.region_caption_index
            if record.region_id in region_ids
        }
        metadata = {
            "query": query,
            "view_role": (
                "query-conditioned global browsing over the Stage 1 thumbnail and "
                "retrieved candidate-bank/primary ROI views"
            ),
            "regions": [
                {
                    "region_id": region_id,
                    "index_role": records[region_id].index_role,
                    "trigger_concept": records[region_id].trigger_concept,
                    "trigger_family": records[region_id].trigger_family,
                    "selection_policy": records[region_id].selection_policy,
                    "retrieval_metadata_role": "navigation only; not visual evidence",
                }
                for region_id in region_ids
                if region_id in records
            ],
        }
        metadata_text = json.dumps(metadata, ensure_ascii=True, indent=2)
        if self.vlm_inspector is not None:
            raw = self.vlm_inspector(image_paths, metadata_text, labels)
        else:
            from lung_wsi_agent_v2.vlm.describe import describe_global_query_inspection

            raw = describe_global_query_inspection(
                image_paths,
                metadata_text,
                _vlm_config_from_context(context),
                image_labels=labels,
            )
        return _extract_json_object(raw), region_ids, image_paths


class RegionSearchTool:
    """Search the Stage 1 region caption index."""

    name = "region_search"

    def run(
        self,
        context: Stage2ToolContext,
        query: str,
        top_k: int = 3,
        target_evidence_family: MorphologyEvidenceFamily | str | None = None,
    ) -> list[RegionSearchHit]:
        """Search the static index using relevance plus soft quality/diversity priors."""
        candidates: list[_RegionCandidate] = []
        query_terms = _tokenize(query)
        resolved_family = _resolve_target_evidence_family(query, target_evidence_family)
        morphology_concept = morphology_concept_for_family(resolved_family)
        morphology_weight = (
            context.app_config.stage2.morphology_bonus_weight
            if context.app_config is not None
            else 0.15
        )
        for record in context.database.region_caption_index:
            semantic_score, matched_fields, query_concepts, why_matches = self._score_record(record, query_terms)
            morphology_record = (
                record.morphology_scores.get(morphology_concept)
                if morphology_concept is not None
                else None
            )
            morphology_score = float(morphology_record.score) if morphology_record is not None else 0.0
            morphology_bonus = float(morphology_weight) * morphology_score
            if semantic_score <= 0 and morphology_bonus <= 0:
                continue
            if morphology_bonus > 0 and morphology_concept is not None:
                matched_fields.append(f"morphology_retrieval:{morphology_concept}")
                why_matches.append(
                    f"Target evidence family {resolved_family.value} deterministically mapped to "
                    f"{morphology_concept}; score used only as a retrieval bonus"
                )
            tumor_prior = _tumor_rich_prior(record, query_terms)
            informativeness = _diagnostic_informativeness(record)
            artifact_penalty, penalty_reasons = _artifact_background_penalty(
                context.database, record, query_terms
            )
            components = {
                "semantic_relevance": round(semantic_score, 6),
                "tumor_rich_prior": round(tumor_prior, 6),
                "spatial_diversity": 0.0,
                "diagnostic_informativeness": round(informativeness, 6),
                "artifact_background_penalty": round(artifact_penalty, 6),
                "morphology_bonus": round(morphology_bonus, 6),
            }
            candidates.append(
                _RegionCandidate(
                    record=record,
                    semantic_score=semantic_score,
                    matched_fields=matched_fields,
                    query_concepts=query_concepts,
                    why_matches=[*why_matches, *penalty_reasons],
                    score_components=components,
                )
            )
        ranked_candidates = _select_spatially_diverse_candidates(
            candidates,
            top_k=top_k,
            all_records=context.database.region_caption_index,
        )

        hits: list[RegionSearchHit] = []
        for rank, candidate in enumerate(ranked_candidates, start=1):
            record = candidate.record
            matched_fields = candidate.matched_fields
            query_concepts = candidate.query_concepts
            why_matches = [*candidate.why_matches, *_score_component_reasons(candidate.score_components)]
            if record.index_role == "candidate_bank":
                why_matches.append(
                    "VLM-free candidate-bank ROI selected by "
                    f"{record.trigger_family or 'unknown'} policy '{record.selection_policy or 'unknown'}' "
                    f"for cue '{record.trigger_concept or 'unknown'}'; it can support a refreshed global view "
                    "or query-time PatchInspect, but its retrieval score is not evidence"
                )
            score = _total_retrieval_score(candidate.score_components)
            morphology_bonus = float(candidate.score_components.get("morphology_bonus", 0.0))
            base_score = max(0.0, score - morphology_bonus)
            morphology_record = (
                record.morphology_scores.get(morphology_concept)
                if morphology_concept is not None
                else None
            )
            top_scores = sorted(record.conch_concept_scores, key=lambda item: item.score, reverse=True)[:5]
            conch_similarity = max([float(item.score) for item in query_concepts] or [0.0])
            query_margin = _query_concept_margin(record.conch_concept_scores, query_concepts)
            query_conch_strength = _query_specific_conch_strength(
                query_concepts,
                query_concept_margin=query_margin,
            )
            retrieval_reason = _retrieval_reason(
                record=record,
                query=query,
                matched_fields=matched_fields,
                query_concepts=query_concepts,
                why_matches=why_matches,
                query_concept_margin=query_margin,
            )
            caption_evidence = _caption_evidence(record, matched_fields)
            entity_evidence = _entity_evidence(record, query_terms)
            conch_cues = _conch_retrieval_cues(query_concepts, query_concept_margin=query_margin)
            hits.append(
                RegionSearchHit(
                    region_id=record.region_id,
                    score=round(score, 6),
                    score_components=candidate.score_components,
                    rank=rank,
                    index_role=record.index_role,
                    selection_source=record.selection_source or "primary",
                    trigger_concept=record.trigger_concept,
                    trigger_family=record.trigger_family,
                    selection_policy=record.selection_policy,
                    query=query,
                    target_evidence_family=resolved_family,
                    matched_morphology_concept=morphology_concept,
                    morphology_score=(
                        round(float(morphology_record.score), 6)
                        if morphology_record is not None
                        else None
                    ),
                    morphology_bonus=round(morphology_bonus, 6),
                    base_search_score=round(base_score, 6),
                    final_search_score=round(score, 6),
                    matched_fields=matched_fields,
                    caption=record.caption_for_retrieval,
                    matched_caption=record.structured_caption.histology_caption,
                    entities=record.pathology_entities,
                    matched_entities=_matched_entities(record.pathology_entities, query_terms),
                    concept_scores=record.conch_concept_scores,
                    query_concept_scores=query_concepts,
                    top_conch_scores=top_scores,
                    conch_similarity=round(conch_similarity, 6),
                    conch_retrieval_strength=query_conch_strength,
                    query_concept_margin=query_margin,
                    caption_evidence=caption_evidence,
                    entity_evidence=entity_evidence,
                    conch_retrieval_cues=conch_cues,
                    local_verification_status="requires_patch_inspect",
                    level0_bbox=record.level0_bbox,
                    coordinate=_bbox_to_text(record.level0_bbox),
                    linked_inspection_unit_ids=record.linked_inspection_unit_ids,
                    representative_inspection_unit_ids=record.linked_inspection_unit_ids[:3],
                    retrieval_reason=retrieval_reason,
                    why_matches=why_matches,
                    image_path=record.image_path,
                )
            )
        return hits

    def _score_record(
        self,
        record: RegionCaptionRecord,
        query_terms: set[str],
    ) -> tuple[float, list[str], list, list[str]]:
        """Score one region against normalized query terms."""
        matched_fields: list[str] = []
        why_matches: list[str] = []
        query_concepts = []
        score = 0.0
        caption_terms, caption_negative_terms = _text_polarity_terms(record.caption_for_retrieval)
        structured_terms, structured_negative_terms = _structured_caption_polarity_terms(record)
        entity_terms = _tokenize(" ".join(record.pathology_entities))
        concept_scores = {score.concept: float(score.score) for score in record.conch_concept_scores}

        # If the question explicitly asks about a concept represented in the
        # reserve vocabulary, a generic "tumor" match must not substitute for
        # that target. This lets a necrosis reserve be retrieved for "tumor
        # necrosis" while avoiding tumor-rich but necrosis-unmatched ROIs.
        explicit_targets = _explicit_conch_query_targets(query_terms)
        if explicit_targets and not any(
            float(concept_scores.get(concept, 0.0)) > 0.05
            for concept in explicit_targets
        ):
            return 0.0, [], [], [
                "Explicit CONCH query target was not present; generic tumor context was not used as a substitute"
            ]

        caption_overlap = query_terms & caption_terms
        structured_overlap = query_terms & structured_terms
        entity_overlap = query_terms & entity_terms
        negated_overlap = query_terms & (caption_negative_terms | structured_negative_terms)

        specific_query_terms = query_terms - _TUMOR_CONTEXT_TERMS - _LOW_INFORMATION_QUERY_TERMS
        record_has_tumor_context = bool(
            (caption_terms | structured_terms | entity_terms) & _TUMOR_CONTEXT_TERMS
        ) or any(
            float(item.score) > 0.15
            and bool(_tokenize(item.concept.replace("_", " ")) & _TUMOR_CONTEXT_TERMS)
            for item in record.conch_concept_scores
        )
        has_specific_positive_overlap = bool(
            specific_query_terms & (caption_terms | structured_terms | entity_terms)
        ) or any(
            float(item.score) > 0.05
            and bool(
                _tokenize(item.concept.replace("_", " ")) & specific_query_terms
            )
            for item in record.conch_concept_scores
        ) or any(float(concept_scores.get(concept, 0.0)) > 0.05 for concept in explicit_targets)
        has_positive_tumor_context_match = bool(query_terms & _TUMOR_CONTEXT_TERMS) and (
            record_has_tumor_context
        )
        if (
            specific_query_terms
            and not has_specific_positive_overlap
            and not has_positive_tumor_context_match
        ):
            return 0.0, [], [], [
                "Generic morphology terms were ignored without a specific query-term match"
            ]
        requires_tumor_context = bool(query_terms & _TUMOR_CONTEXT_TERMS) and bool(
            specific_query_terms
        )
        if requires_tumor_context and not record_has_tumor_context and not explicit_targets:
            return 0.0, [], [], [
                "Specific morphology overlap was ignored because the region lacks tumor context"
            ]

        if caption_overlap:
            score += 1.0 + 0.15 * len(caption_overlap)
            matched_fields.append("caption_for_retrieval")
            why_matches.append(
                "Stage 1 VLM retrieval caption positively overlaps the query: "
                + ", ".join(sorted(caption_overlap))
            )
        if structured_overlap:
            score += 0.8 + 0.1 * len(structured_overlap)
            matched_fields.append("structured_caption")
            why_matches.append(
                "structured Stage 1 VLM fields positively contain query terms: "
                + ", ".join(sorted(structured_overlap))
            )
        if entity_overlap:
            score += 1.5 + 0.2 * len(entity_overlap)
            matched_fields.append("pathology_entities")
            why_matches.append("indexed visible pathology entities match the query")
        if negated_overlap:
            score = max(0.0, score - min(0.45, 0.15 * len(negated_overlap)))
            why_matches.append(
                "Negated caption terms were excluded from positive evidence: "
                + ", ".join(sorted(negated_overlap))
            )
        for concept_item in record.conch_concept_scores:
            concept = concept_item.concept
            concept_score = concept_scores[concept]
            if concept_score <= 0.05:
                continue
            concept_tokens = _tokenize(concept.replace("_", " "))
            if query_terms & concept_tokens or concept in query_terms or concept in explicit_targets:
                score += 0.35 * concept_score
                matched_fields.append(f"conch_retrieval:{concept}")
                query_concepts.append(concept_item)
                why_matches.append(_conch_query_match_reason(concept_item))
        return score, matched_fields, query_concepts, why_matches


def _total_retrieval_score(components: dict[str, float]) -> float:
    """Combine semantic relevance with small positive priors and explicit penalties."""
    return max(
        0.0,
        components.get("semantic_relevance", 0.0)
        + components.get("tumor_rich_prior", 0.0)
        + components.get("spatial_diversity", 0.0)
        + components.get("diagnostic_informativeness", 0.0)
        + components.get("morphology_bonus", 0.0)
        - components.get("artifact_background_penalty", 0.0),
    )


def _resolve_target_evidence_family(
    query: str,
    target_evidence_family: MorphologyEvidenceFamily | str | None,
) -> MorphologyEvidenceFamily | None:
    """Resolve explicit family first; aliases are direct-query/legacy fallback only."""
    if target_evidence_family not in {None, ""}:
        try:
            return (
                target_evidence_family
                if isinstance(target_evidence_family, MorphologyEvidenceFamily)
                else MorphologyEvidenceFamily(str(target_evidence_family))
            )
        except ValueError:
            return None
    return infer_direct_query_evidence_family(query)


def _explicit_conch_query_targets(query_terms: set[str]) -> set[str]:
    """Map explicit morphology requests to CONCH concepts that must match."""
    targets: set[str] = set()
    if "necrosis" in query_terms or "necrotic" in query_terms:
        targets.add("necrosis")
    if "inflammation" in query_terms or "inflammatory" in query_terms:
        targets.add("inflammation")
    if "hemorrhage" in query_terms or "haemorrhage" in query_terms:
        targets.add("blood_hemorrhage")
    if "fibrosis" in query_terms or "fibrotic" in query_terms:
        targets.add("stroma_fibrosis")
    return targets


def _tumor_rich_prior(record: RegionCaptionRecord, query_terms: set[str]) -> float:
    """Return a modest tumor-rich bonus, never a hard retrieval gate."""
    if query_terms & {"normal", "benign", "background", "artifact", "quality", "qc"}:
        return 0.0
    text = " ".join(
        [
            record.caption_for_retrieval,
            record.structured_caption.histology_caption,
            *record.pathology_entities,
        ]
    ).lower()
    tumor_terms = ("tumor", "tumour", "neoplasm", "malignant", "carcinoma", "atypical epithelial")
    text_signal = 0.07 if any(term in text for term in tumor_terms) else 0.0
    concept_signal = max(
        [
            float(item.score)
            for item in record.conch_concept_scores
            if any(term in item.concept.lower() for term in ("tumor", "neoplasm", "carcinoma"))
        ]
        or [0.0]
    )
    return min(0.2, text_signal + 0.13 * concept_signal)


def _diagnostic_informativeness(record: RegionCaptionRecord) -> float:
    """Prefer well-described regions with architecture and inspectable local units."""
    structured = record.structured_caption
    score = 0.07 * float(record.confidence)
    if structured.architecture:
        score += 0.05
    if record.pathology_entities:
        score += 0.03
    if record.linked_inspection_unit_ids:
        score += min(0.05, 0.01 * len(record.linked_inspection_unit_ids))
    return min(0.18, score)


_ARCHITECTURE_QUERY_TERMS = {
    "architecture",
    "architectural",
    "pattern",
    "patterns",
    "growth",
    "predominant",
    "dominant",
    "main",
    "overall",
    "characteristic",
    "arrangement",
    "arranged",
}

_NECROSIS_QUERY_TERMS = {"necrosis", "necrotic"}

_NO_VIABLE_ARCHITECTURE_PHRASES = (
    "no viable tumor",
    "non-viable tumor",
    "nonviable tumor",
    "no viable neoplastic",
    "necrotic debris",
    "ghost cells",
    "no assessable architecture",
    "no viable architecture",
    "architecture not assessable",
    "coagulative necrosis",
)


def _artifact_background_penalty(
    database: WSIStaticDatabase,
    record: RegionCaptionRecord,
    query_terms: set[str],
) -> tuple[float, list[str]]:
    """Downweight poor/background regions unless the question explicitly asks for them.

    Returns the penalty magnitude and auditable retrieval-score reasons. For
    architecture / predominant-morphology questions this adds a mild
    viability/architecture-assessability penalty when a region is necrosis-dominant
    or lacks viable tumor architecture. Necrosis stays valid diagnostic evidence:
    the penalty is never applied when the question itself asks about necrosis.
    """
    reasons: list[str] = []
    linked_units = [
        unit
        for unit in database.patch_crop_inspection_index
        if unit.parent_region_id == record.region_id
    ]
    mean_artifact = (
        sum(float(unit.artifact_ratio) for unit in linked_units) / len(linked_units)
        if linked_units
        else 0.0
    )
    penalty = 0.18 * mean_artifact
    text = " ".join(
        [
            record.caption_for_retrieval,
            record.structured_caption.histology_caption,
            record.structured_caption.artifact,
        ]
    ).lower()
    if not (query_terms & {"artifact", "quality", "qc"}) and any(
        term in text for term in ("fold artifact", "blur", "out of focus", "poor quality", "acellular")
    ):
        penalty += 0.08
    if not (query_terms & {"normal", "benign", "background"}) and any(
        term in text for term in ("normal lung", "non-neoplastic", "benign background", "no tumor")
    ):
        penalty += 0.08

    asks_about_necrosis = bool(query_terms & _NECROSIS_QUERY_TERMS)
    asks_about_architecture = bool(query_terms & _ARCHITECTURE_QUERY_TERMS)
    if asks_about_architecture and not asks_about_necrosis:
        necrosis_field = str(record.structured_caption.necrosis)
        histology = record.structured_caption.histology_caption
        architecture_text = " ".join(record.structured_caption.architecture)
        necrosis_identified = _necrosis_identified(necrosis_field) or _necrosis_identified(histology)
        no_viable_architecture = any(
            phrase in f"{histology} {architecture_text}".lower()
            for phrase in _NO_VIABLE_ARCHITECTURE_PHRASES
        )
        if necrosis_identified or no_viable_architecture:
            penalty += 0.12
            reasons.append(
                "growth-pattern query viability/architecture-assessability penalty: ROI is "
                "necrosis-dominant or lacks viable tumor architecture, so it cannot show a "
                "predominant growth pattern (necrosis remains valid diagnostic evidence and is "
                "not penalized when the question asks about necrosis)"
            )
    return min(0.35, penalty), reasons


def _necrosis_identified(text: str) -> bool:
    """Return whether text affirmatively reports necrosis (not a negated/absent mention)."""
    lowered = str(text).lower()
    if not any(term in lowered for term in ("necrosis", "necrotic")):
        return False
    for clause in re.split(r"[.;]|\bbut\b|\bhowever\b", lowered):
        if any(term in clause for term in ("necrosis", "necrotic")) and not _NEGATION_RE.search(clause):
            return True
    return False


def _select_spatially_diverse_candidates(
    candidates: list[_RegionCandidate],
    *,
    top_k: int,
    all_records: list[RegionCaptionRecord],
) -> list[_RegionCandidate]:
    """Greedily rerank relevant regions with a small normalized spatial-diversity bonus."""
    if top_k <= 0 or not candidates:
        return []
    centers = [record.level0_bbox.center() for record in all_records]
    if centers:
        min_x = min(center[0] for center in centers)
        max_x = max(center[0] for center in centers)
        min_y = min(center[1] for center in centers)
        max_y = max(center[1] for center in centers)
        diagonal = max(1.0, ((max_x - min_x) ** 2 + (max_y - min_y) ** 2) ** 0.5)
    else:
        diagonal = 1.0

    remaining = list(candidates)
    selected: list[_RegionCandidate] = []
    while remaining and len(selected) < top_k:
        rescored: list[tuple[float, _RegionCandidate]] = []
        for candidate in remaining:
            diversity = 0.0
            if selected:
                center = candidate.record.level0_bbox.center()
                min_distance = min(
                    ((center[0] - other.record.level0_bbox.center()[0]) ** 2
                    + (center[1] - other.record.level0_bbox.center()[1]) ** 2) ** 0.5
                    for other in selected
                )
                diversity = 0.18 * min(1.0, min_distance / diagonal)
            components = dict(candidate.score_components)
            components["spatial_diversity"] = round(diversity, 6)
            rescored_candidate = _RegionCandidate(
                record=candidate.record,
                semantic_score=candidate.semantic_score,
                matched_fields=candidate.matched_fields,
                query_concepts=candidate.query_concepts,
                why_matches=candidate.why_matches,
                score_components=components,
            )
            rescored.append((_total_retrieval_score(components), rescored_candidate))
        _, best = max(rescored, key=lambda item: (item[0], item[1].record.region_id))
        selected.append(best)
        remaining = [candidate for candidate in remaining if candidate.record.region_id != best.record.region_id]
    return selected


def _score_component_reasons(components: dict[str, float]) -> list[str]:
    """Expose the soft reranking contributions in the retrieval audit trail."""
    reasons = [
        "Multi-objective retrieval score="
        f"semantic {components.get('semantic_relevance', 0.0):.3f} + "
        f"tumor prior {components.get('tumor_rich_prior', 0.0):.3f} + "
        f"spatial diversity {components.get('spatial_diversity', 0.0):.3f} + "
        f"diagnostic informativeness {components.get('diagnostic_informativeness', 0.0):.3f} - "
        f"artifact/background penalty {components.get('artifact_background_penalty', 0.0):.3f} + "
        f"morphology retrieval bonus {components.get('morphology_bonus', 0.0):.3f}"
    ]
    return reasons


class PatchInspectTool:
    """Inspect local crops and high-magnification patches under a selected ROI."""

    name = "patch_inspect"

    def __init__(self, vlm_inspector: PatchInspectVLMFn | None = None) -> None:
        """Create the tool, optionally with an injected query-time VLM inspector."""
        self.vlm_inspector = vlm_inspector

    def run(
        self,
        context: Stage2ToolContext,
        region_id: str,
        *,
        query: str = "",
        sub_query: str = "",
        max_units: int = 3,
        optional_vlm_on_inspect: bool = False,
        inspection_strategy: str = "",
    ) -> PatchInspectionResult:
        """Return local inspection records and open-ended visual VQA text.

        ``sub_query`` is a free-form visual sub-question the planner (typically an
        LLM in a ReAct loop) wants answered from the selected crops/patches. When
        omitted, the tool falls back to the original user ``query`` verbatim; the
        legacy option/keyword collapse into a fixed canonical claim has been removed.
        """
        units = sorted(
            [
                unit
                for unit in context.database.patch_crop_inspection_index
                if unit.parent_region_id == region_id
            ],
            key=_inspection_unit_sort_key,
        )[:max_units]
        region = _region_by_id(context.database, region_id)
        inspection_question = _inspection_question(query=query, sub_query=sub_query)
        claim = inspection_question
        if not units:
            return PatchInspectionResult(
                region_id=region_id,
                query=query,
                sub_query=sub_query,
                claim=claim,
                visual_support="not_assessable",
                image_quality="not_assessable",
                uncertainty="high",
                verification_status="not_assessable",
                retrieval_notes=[
                    "inspection unavailable: the registered region has no resolvable crop/patch inspection units; "
                    "this must not be interpreted as absence of the queried morphology"
                ],
                confidence=0.0,
            )
        query_terms = _tokenize(sub_query or query)
        inspection_observations = [
            _inspection_observation(unit, query_terms=query_terms, region=region)
            for unit in units
        ]
        morphology_findings = _dedupe(
            finding
            for observation in inspection_observations
            for finding in observation.morphology_findings
        )
        cellular_findings = _dedupe(
            finding
            for observation in inspection_observations
            for finding in observation.cellular_findings
        )
        supporting_claims = _dedupe(
            claim
            for observation in inspection_observations
            for claim in observation.supporting_claims
        )
        contradicting_claims = _dedupe(
            claim
            for observation in inspection_observations
            for claim in observation.contradicting_claims
        )
        retrieval_notes = _retrieval_notes_from_region_and_units(region, units)
        if inspection_strategy:
            retrieval_notes.append(
                f"focused reinspection strategy: {inspection_strategy}; "
                f"{_inspection_strategy_instruction(inspection_strategy)}"
            )
        verified_evidence = list(supporting_claims)
        image_references = [
            reference
            for observation in inspection_observations
            if (reference := observation.image_reference)
        ]
        visual_support = "not_assessable"
        architecture_findings: list[str] = []
        fine_morphology_findings: list[str] = []
        image_quality = "not_assessable"
        evidence_units: list[PatchInspectionUnitEvidence] = []
        vlm_called = False
        if optional_vlm_on_inspect:
            try:
                vlm_payload, vlm_image_paths = self._run_query_time_vlm_inspection(
                    context=context,
                    region=region,
                    units=units,
                    query=query,
                    sub_query=sub_query,
                    claim=claim,
                    inspection_strategy=inspection_strategy,
                )
                vlm_called = True
                image_references = _dedupe([*image_references, *vlm_image_paths])
                visual_support = _normalize_visual_support(vlm_payload.get("visual_support"))
                architecture_findings = _string_list(vlm_payload.get("architecture_findings"))
                fine_morphology_findings = _string_list(vlm_payload.get("fine_morphology_findings"))
                supporting_claims = _string_list(vlm_payload.get("supporting_claims"))
                contradicting_claims = _string_list(vlm_payload.get("contradicting_claims"))
                image_quality = _normalize_image_quality(vlm_payload.get("image_quality"))
                uncertainty = _normalize_uncertainty(vlm_payload.get("uncertainty"))
                evidence_units = _evidence_units_from_payload(vlm_payload, selected_unit_ids={unit.inspection_unit_id for unit in units})
                option_assessments = _option_assessments_from_payload(
                    vlm_payload,
                    valid_options={item["letter"] for item in _question_options(query)},
                )
                if visual_support == "supported" and not supporting_claims and not any(unit.supports_claim for unit in evidence_units):
                    visual_support = "equivocal"
                    uncertainty = "high"
                    retrieval_notes.append(
                        "inspect-time VLM did not provide unit-level support or supporting claims; downgraded to equivocal"
                    )
                morphology_findings = _dedupe([*architecture_findings, *fine_morphology_findings]) or morphology_findings
                cellular_findings = fine_morphology_findings or cellular_findings
                verified_evidence = supporting_claims if visual_support == "supported" else []
                verification_status = _verification_status_from_visual_support(
                    visual_support=visual_support,
                    supporting_claims=supporting_claims,
                    contradicting_claims=contradicting_claims,
                    units=units,
                )
                confidence = _confidence_from_vlm_payload(
                    vlm_payload,
                    visual_support=visual_support,
                    uncertainty=uncertainty,
                    image_quality=image_quality,
                )
                retrieval_notes.append(
                    "inspect-time VLM performed query-specific visual verification; confidence is based on crop/patch visual evidence"
                )
                return PatchInspectionResult(
                    region_id=region_id,
                    query=query,
                    sub_query=sub_query,
                    claim=claim,
                    visual_support=visual_support,
                    architecture_findings=architecture_findings,
                    fine_morphology_findings=fine_morphology_findings,
                    image_quality=image_quality,
                    inspected_unit_ids=[unit.inspection_unit_id for unit in units],
                    selected_units=[unit.inspection_unit_id for unit in units],
                    morphology_findings=morphology_findings,
                    cellular_findings=cellular_findings,
                    image_references=image_references,
                    supporting_claims=supporting_claims,
                    contradicting_claims=contradicting_claims,
                    uncertainty=uncertainty,
                    verification_status=verification_status,
                    retrieval_notes=retrieval_notes,
                    verified_evidence=verified_evidence,
                    confidence=round(confidence, 6),
                    optional_vlm_called=vlm_called,
                    evidence_units=evidence_units,
                    option_assessments=option_assessments,
                    inspection_observations=inspection_observations,
                    inspection_records=units,
                )
            except Exception as exc:
                # Never abort the whole agent run for a single inspect-time VLM failure
                # (malformed JSON, transport errors, empty replies). Keep local crops and
                # continue the ReAct loop so finish / forced-finish can still produce an answer.
                # runtime.fail_open remains for Stage-1 component fallbacks, not this path.
                retrieval_notes.append(
                    f"inspect-time VLM failed soft; local images were retrieved but not verified: {exc}"
                )
        verification_status = _verification_status(supporting_claims, contradicting_claims, units)
        uncertainty = _inspection_uncertainty(units, supporting_claims, contradicting_claims, verification_status)
        confidence = _inspection_confidence(
            units=units,
            supporting_claims=supporting_claims,
            contradicting_claims=contradicting_claims,
            uncertainty=uncertainty,
            verification_status=verification_status,
        )
        if optional_vlm_on_inspect:
            retrieval_notes.append("optional local-inspection VLM was requested but no verified VLM payload was produced")
        return PatchInspectionResult(
            region_id=region_id,
            query=query,
            sub_query=sub_query,
            claim=claim,
            visual_support=visual_support,
            architecture_findings=architecture_findings,
            fine_morphology_findings=fine_morphology_findings,
            image_quality=image_quality,
            inspected_unit_ids=[unit.inspection_unit_id for unit in units],
            selected_units=[unit.inspection_unit_id for unit in units],
            morphology_findings=morphology_findings,
            cellular_findings=cellular_findings,
            image_references=image_references,
            supporting_claims=supporting_claims,
            contradicting_claims=contradicting_claims,
            uncertainty=uncertainty,
            verification_status=verification_status,
            retrieval_notes=retrieval_notes,
            verified_evidence=verified_evidence,
            confidence=round(confidence, 6),
            optional_vlm_called=vlm_called,
            evidence_units=evidence_units,
            inspection_observations=inspection_observations,
            inspection_records=units,
        )

    def _run_query_time_vlm_inspection(
        self,
        *,
        context: Stage2ToolContext,
        region: RegionCaptionRecord | None,
        units: list[PatchCropInspectionRecord],
        query: str,
        sub_query: str,
        claim: str,
        inspection_strategy: str = "",
    ) -> tuple[dict[str, Any], list[str]]:
        """Call or delegate the query-time Patch Inspect VLM and parse JSON.

        On unparseable VLM text, retry once with an explicit "valid JSON only" nudge before
        surfacing the parse error to the caller (which fail-softs the inspect step).
        """
        image_paths, labels = _inspection_image_paths(context, units)
        if not image_paths:
            raise RuntimeError("no crop/patch image could be materialized for query-time Patch Inspect VLM")
        metadata = _patch_inspect_metadata(
            database=context.database,
            region=region,
            units=units,
            query=query,
            sub_query=sub_query,
            claim=claim,
            labels=labels,
            inspection_strategy=inspection_strategy,
        )
        metadata_text = json.dumps(metadata, ensure_ascii=True, indent=2)

        def _call_vlm(prompt_metadata: str) -> str | dict[str, Any]:
            if self.vlm_inspector is not None:
                return self.vlm_inspector(image_paths, prompt_metadata, labels)
            from lung_wsi_agent_v2.vlm.describe import describe_patch_inspection

            return describe_patch_inspection(
                image_paths,
                prompt_metadata,
                _vlm_config_from_context(context),
                image_labels=labels,
                max_tokens=_inspect_max_tokens(context),
            )

        raw = _call_vlm(metadata_text)
        try:
            return _extract_json_object(raw), image_paths
        except (json.JSONDecodeError, ValueError) as first_exc:
            retry_metadata = (
                metadata_text
                + "\n\nRETRY: Your previous response was not valid parseable JSON "
                + f"({type(first_exc).__name__}: {first_exc}). "
                + "Return ONE complete JSON object only. No prose, no markdown fences, "
                + "no trailing commas, and close every bracket/string."
            )
            raw = _call_vlm(retry_metadata)
            return _extract_json_object(raw), image_paths


def _global_query_image_paths(
    context: Stage2ToolContext,
    *,
    representative_ids: list[str],
    visual_refs: dict[str, str],
) -> tuple[list[str], list[str], list[str]]:
    """Resolve a refreshed global package from static views and retrieved ROI candidates."""
    paths: list[str] = []
    labels: list[str] = []
    for key in ("thumbnail", "representative_roi_montage"):
        value = visual_refs.get(key, "")
        if value and Path(value).is_file() and value not in paths:
            paths.append(value)
            labels.append(f"Stage 1 {key.replace('_', ' ')}")

    records_by_id = {record.region_id: record for record in context.database.region_caption_index}
    ordered_records = [
        records_by_id[region_id]
        for region_id in representative_ids
        if region_id in records_by_id
    ]
    ordered_records.sort(key=lambda record: (record.index_role != "candidate_bank", representative_ids.index(record.region_id)))
    max_regions = (
        context.app_config.stage2.query_time_global_max_regions
        if context.app_config is not None
        else 6
    )
    output_dir = Path(context.inspection_image_dir or (Path.cwd() / "patch_inspect_vlm_inputs")).parent
    output_dir = output_dir / "global_browse_vlm_inputs"
    reader_cache: dict[str, object] = {}
    used_region_ids: list[str] = []
    for record in ordered_records[:max_regions]:
        image_path = ""
        if record.image_path and Path(record.image_path).is_file():
            image_path = str(record.image_path)
        elif record.lazy_crop is not None:
            materialized = _materialize_region_image(
                record,
                output_dir=output_dir,
                context=context,
                reader_cache=reader_cache,
            )
            image_path = str(materialized) if materialized is not None else ""
        if not image_path:
            continue
        paths.append(image_path)
        labels.append(
            f"{record.region_id} | {record.index_role} | "
            f"trigger={record.trigger_concept or 'primary'} | {_bbox_to_text(record.level0_bbox)}"
        )
        used_region_ids.append(record.region_id)
    return paths, labels, used_region_ids


def _materialize_region_image(
    record: RegionCaptionRecord,
    *,
    output_dir: Path,
    context: Stage2ToolContext,
    reader_cache: dict[str, object],
) -> Path | None:
    """Materialize a Stage 1 lazy ROI pointer for a refreshed global package."""
    if record.lazy_crop is None:
        return None
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{record.region_id}.jpg"
    if output_path.exists():
        return output_path
    from lung_wsi_agent_v2.wsi.reader import WSIReader

    pointer = record.lazy_crop
    reader = reader_cache.get(pointer.wsi_path)
    if reader is None:
        reader = WSIReader(pointer.wsi_path, force_mock=bool(context.app_config and context.app_config.mock_mode))
        reader_cache[pointer.wsi_path] = reader
    bbox = pointer.level0_bbox
    max_side = int(pointer.output_size or 1024)
    level, width, height = _bounded_read_geometry(reader, bbox, max_side=max_side)
    image = reader.read_region(bbox.x, bbox.y, level, width, height).convert("RGB")
    image.thumbnail((max_side, max_side))
    quality = context.app_config.runtime.vlm.jpeg_quality if context.app_config is not None else 90
    image.save(output_path, format="JPEG", quality=quality)
    return output_path


def _inspection_image_paths(
    context: Stage2ToolContext,
    units: list[PatchCropInspectionRecord],
) -> tuple[list[str], list[str]]:
    """Return image paths and labels for query-time Patch Inspect VLM inputs."""
    paths: list[str] = []
    labels: list[str] = []
    output_dir = Path(context.inspection_image_dir or (Path.cwd() / "patch_inspect_vlm_inputs"))
    reader_cache: dict[str, object] = {}
    for unit in units:
        image_path = ""
        if unit.representative_image_path and Path(unit.representative_image_path).is_file():
            image_path = str(unit.representative_image_path)
        elif unit.lazy_crop is not None:
            materialized = _materialize_inspection_unit_image(
                unit,
                output_dir=output_dir,
                context=context,
                reader_cache=reader_cache,
            )
            image_path = str(materialized) if materialized is not None else ""
        if not image_path:
            continue
        paths.append(image_path)
        labels.append(
            f"{unit.inspection_unit_id} | {_format_magnification(unit.magnification)} | "
            f"{unit.inspection_role} | {_bbox_to_text(unit.level0_bbox)}"
        )
    return paths, labels


def _materialize_inspection_unit_image(
    unit: PatchCropInspectionRecord,
    *,
    output_dir: Path,
    context: Stage2ToolContext,
    reader_cache: dict[str, object],
) -> Path | None:
    """Read a lazy crop/patch pointer and save it as a JPEG for inspect-time VLM."""
    if unit.lazy_crop is None:
        return None
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{unit.inspection_unit_id}.jpg"
    if output_path.exists():
        return output_path

    from lung_wsi_agent_v2.wsi.reader import WSIReader

    pointer = unit.lazy_crop
    reader = reader_cache.get(pointer.wsi_path)
    if reader is None:
        reader = WSIReader(pointer.wsi_path, force_mock=bool(context.app_config and context.app_config.mock_mode))
        reader_cache[pointer.wsi_path] = reader
    bbox = pointer.level0_bbox
    max_side = int(pointer.output_size or 768)
    level, width, height = _bounded_read_geometry(reader, bbox, max_side=max_side)
    image = reader.read_region(bbox.x, bbox.y, level, width, height).convert("RGB")
    image.thumbnail((max_side, max_side))
    jpeg_quality = (
        context.app_config.runtime.vlm.jpeg_quality
        if context.app_config is not None
        else 90
    )
    image.save(output_path, format="JPEG", quality=jpeg_quality)
    return output_path


def _bounded_read_geometry(reader: object, bbox, *, max_side: int) -> tuple[int, int, int]:
    """Choose a WSI level/read size that keeps inspect-time VLM crops bounded."""
    level_downsamples = [float(value) for value in getattr(reader, "level_downsamples", [1.0])]
    best_level = 0
    for level, downsample in enumerate(level_downsamples):
        best_level = level
        if max(bbox.width / downsample, bbox.height / downsample) <= max_side:
            break
    downsample = level_downsamples[best_level] if level_downsamples else 1.0
    width = max(1, int(round(bbox.width / downsample)))
    height = max(1, int(round(bbox.height / downsample)))
    return best_level, width, height


def _patch_inspect_metadata(
    *,
    database: WSIStaticDatabase,
    region: RegionCaptionRecord | None,
    units: list[PatchCropInspectionRecord],
    query: str,
    sub_query: str,
    claim: str,
    labels: list[str],
    inspection_strategy: str = "",
) -> dict[str, Any]:
    """Build metadata for the open-ended Patch Inspect VLM sub-question."""
    inspection_question = _inspection_question(query=query, sub_query=sub_query)
    return {
        "slide_id": database.slide_id,
        "user_query": query,
        "region_id": region.region_id if region else "",
        "inspection_question": inspection_question,
        "candidate_claim": claim,
        "question_options": _question_options(query),
        "inspection_strategy": inspection_strategy or "initial",
        "focused_instruction": _inspection_strategy_instruction(inspection_strategy),
        "verification_boundary": (
            "Use only the supplied crop/patch images for visual_support. "
            "Region Search, Stage 1 captions, and CONCH are context/retrieval cues only."
        ),
        "optional_region_search_context": _region_context_for_inspection(region),
        "inspection_units": [
            {
                "unit_id": unit.inspection_unit_id,
                "image_label": labels[index] if index < len(labels) else unit.inspection_unit_id,
                "unit_type": unit.unit_type,
                "magnification": _format_magnification(unit.magnification),
                "inspection_role": unit.inspection_role,
                "coordinate": _bbox_to_text(unit.level0_bbox),
                "tissue_ratio": unit.tissue_ratio,
                "artifact_ratio": unit.artifact_ratio,
                "cell_level_features": unit.cell_level_features,
            }
            for index, unit in enumerate(units)
        ],
    }


def _inspection_strategy_instruction(strategy: str) -> str:
    """Return a generic instruction; concrete targets belong in the ordinary sub-query."""
    if strategy:
        return "Resolve the evidence gap named by the open visual sub-question using only supplied images."
    return "Initial broad claim-specific visual verification."


def _region_context_for_inspection(region: RegionCaptionRecord | None) -> dict[str, Any]:
    """Return non-evidentiary Region Search context for query-time Patch Inspect."""
    if region is None:
        return {}
    return {
        "region_caption_index_role": (
            "Stage 1 candidate-bank retrieval context only; no Stage 1 VLM caption was generated"
            if region.index_role == "candidate_bank"
            else "Stage 1 retrieval context only; not claim verification"
        ),
        "caption_for_retrieval": region.caption_for_retrieval,
        "histology_caption": region.structured_caption.histology_caption,
        "candidate_entities": region.pathology_entities,
        "selection_source": region.selection_source,
        "trigger_concept": region.trigger_concept,
        "trigger_score": region.trigger_score,
        "trigger_margin": region.trigger_margin,
        "trigger_family": region.trigger_family,
        "selection_policy": region.selection_policy,
        "conch_role": "weak relative retrieval cue only",
        "top_conch_cues": [
            {
                "concept": _display_concept(score.concept),
                "score": score.score,
                "rank": score.concept_rank,
                "retrieval_strength": score.retrieval_strength,
            }
            for score in region.conch_concept_scores[:3]
        ],
    }


def _extract_json_object(raw: str | dict[str, Any]) -> dict[str, Any]:
    """Extract a JSON object from VLM text or pass through an injected dict.

    Robust against the two distinct failure modes seen from the inspect VLM:

    - ``parseable-but-partial``: the model wrapped JSON in prose/code fences or emitted
      trailing text; handled by fence stripping and first-``{``/last-``}`` slicing.
    - ``length truncation``: the response hit ``max_tokens`` mid-object, leaving an
      unterminated string and unbalanced brackets (the ID40 ``JSONDecodeError`` class).
      Handled by :func:`_repair_truncated_json`, which closes the open string and
      remaining brackets so the partial-but-usable object is still recovered.
    """
    if isinstance(raw, dict):
        return raw
    text = str(raw).strip()
    if text.startswith("```"):
        text = text.strip("`").strip()
        if text.lower().startswith("json"):
            text = text[4:].strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        candidate = text[start : end + 1] if start >= 0 and end > start else ""
        payload = None
        if candidate:
            try:
                payload = json.loads(candidate)
            except json.JSONDecodeError:
                payload = None
        if payload is None:
            if start < 0:
                raise
            repaired = _repair_truncated_json(text[start:])
            if repaired is None:
                raise
            payload = repaired
    if not isinstance(payload, dict):
        raise ValueError("Patch Inspect VLM output must be a JSON object")
    return payload


def _repair_truncated_json(text: str) -> dict[str, Any] | None:
    """Best-effort recovery of a JSON object truncated by a token limit.

    Iteratively closes the fragment (dangling string + unbalanced brackets) and parses
    it; if that fails, the last incomplete trailing element/key is trimmed and the
    attempt repeats. Returns the recovered dict, or ``None`` when nothing parses.
    """
    working: str | None = text.rstrip()
    for _ in range(512):
        if not working:
            break
        candidate = _close_json_fragment(working)
        if candidate is not None:
            try:
                payload = json.loads(candidate)
            except json.JSONDecodeError:
                payload = None
            if isinstance(payload, dict):
                return payload
        working = _trim_trailing_incomplete(working)
    return None


def _close_json_fragment(fragment: str) -> str | None:
    """Close an open string and unbalanced brackets in a JSON fragment.

    Returns the closed candidate string, or ``None`` when the fragment ends on a
    dangling separator (``,``/``:``) or over-closes brackets (unrecoverable here).
    """
    stack: list[str] = []
    in_string = False
    escape = False
    for char in fragment:
        if escape:
            escape = False
            continue
        if char == "\\":
            escape = True
            continue
        if char == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if char == "{":
            stack.append("}")
        elif char == "[":
            stack.append("]")
        elif char in "}]":
            if not stack:
                return None
            stack.pop()
    closed = fragment
    if in_string:
        closed += '"'
    closed = closed.rstrip()
    if closed.endswith((",", ":")):
        return None
    for closer in reversed(stack):
        closed += closer
    return closed


def _trim_trailing_incomplete(fragment: str) -> str | None:
    """Drop a trailing separator or partially-emitted element/key from a fragment."""
    fragment = fragment.rstrip()
    if not fragment:
        return None
    if fragment[-1] in ",:":
        return fragment[:-1].rstrip()
    cut = max(fragment.rfind(","), fragment.rfind("{"), fragment.rfind("["))
    if cut < 0:
        return None
    if fragment[cut] in "{[":
        return fragment[: cut + 1]
    return fragment[:cut]


def _vlm_config_from_context(context: Stage2ToolContext):
    """Build the OpenAI-compatible VLM config for query-time Patch Inspect."""
    from lung_wsi_agent_v2.vlm.describe import VLMConfig

    if context.app_config is None:
        return VLMConfig()
    cfg = context.app_config.runtime.vlm
    return VLMConfig(
        model=cfg.model,
        base_url=cfg.base_url,
        api_key=cfg.api_key,
        temperature=cfg.temperature,
        max_image_side=cfg.max_image_side,
        image_format=cfg.image_format,
        jpeg_quality=cfg.jpeg_quality,
        max_tokens=cfg.max_tokens,
        max_retries=cfg.max_retries,
        retry_sleep_seconds=cfg.retry_sleep_seconds,
        timeout=cfg.timeout,
    )


def _inspect_max_tokens(context: Stage2ToolContext) -> int:
    """Return the dedicated max_tokens for the query-time Patch Inspect VLM call.

    Uses ``runtime.vlm.inspect_max_tokens`` when available so the large inspect JSON
    schema is not truncated at the shared (smaller) ``vlm.max_tokens`` cap.
    """
    if context.app_config is None:
        return 3072
    cfg = context.app_config.runtime.vlm
    inspect_cap = getattr(cfg, "inspect_max_tokens", None)
    base = cfg.max_tokens or 0
    return int(inspect_cap or max(base, 3072))


def _fail_open(context: Stage2ToolContext) -> bool:
    """Return whether optional real-component failures should fall back to non-verified output."""
    return bool(context.app_config and context.app_config.runtime.fail_open)


def _inspection_question(*, query: str, sub_query: str) -> str:
    """Return the open-ended visual sub-question to answer during Patch Inspect.

    Phase 2: the planner may pass a free-form ``sub_query`` for open VQA. When it
    is absent we answer the original user ``query`` verbatim. No option/keyword
    collapse into a fixed canonical claim is performed anymore.
    """
    text = (sub_query or "").strip() or (query or "").strip()
    return text or "Describe the diagnostically relevant morphology visible in these crops."


def _candidate_claim_from_query(query: str) -> str:
    """Return the raw user query as the inspection claim (no option collapse).

    Kept for backward compatibility; the previous keyword→canonical-claim mapping
    was removed so Patch Inspect can operate as an open-ended visual VQA tool.
    """
    return (query or "").strip() or "unspecified claim"


def _question_options(query: str) -> list[dict[str, str]]:
    """Parse lettered MCQ options from the standard Stage2 query text."""
    options: list[dict[str, str]] = []
    in_options = False
    for line in str(query or "").splitlines():
        if line.strip().lower().startswith("options:"):
            in_options = True
            continue
        if not in_options:
            continue
        match = re.match(r"^\s*([A-Z])[\.\):]\s*(.+?)\s*$", line)
        if not match:
            continue
        options.append({"letter": match.group(1), "text": match.group(2)})
    return options


def _normalize_visual_support(value: object) -> str:
    """Normalize Patch Inspect VLM visual support labels."""
    text = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    return text if text in {"supported", "not_supported", "equivocal", "not_assessable"} else "not_assessable"


def _normalize_image_quality(value: object) -> str:
    """Normalize Patch Inspect image quality labels."""
    text = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    return text if text in {"adequate", "limited", "poor", "not_assessable"} else "not_assessable"


def _normalize_uncertainty(value: object) -> str:
    """Normalize uncertainty labels."""
    text = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    return text if text in {"low", "moderate", "high"} else "high"


def _string_list(value: object) -> list[str]:
    """Normalize a VLM list-like field into strings."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if not isinstance(value, list):
        return [str(value)]
    return _dedupe(str(item) for item in value)


def _evidence_units_from_payload(
    payload: dict[str, Any],
    *,
    selected_unit_ids: set[str],
) -> list[PatchInspectionUnitEvidence]:
    """Normalize and validate VLM unit-level evidence."""
    raw_units = payload.get("evidence_units", [])
    if not isinstance(raw_units, list):
        return []
    evidence_units: list[PatchInspectionUnitEvidence] = []
    for raw in raw_units:
        if not isinstance(raw, dict):
            continue
        unit_id = str(raw.get("unit_id", "")).strip()
        if unit_id not in selected_unit_ids:
            continue
        evidence_units.append(
            PatchInspectionUnitEvidence(
                unit_id=unit_id,
                magnification=str(raw.get("magnification", "")),
                inspection_role=str(raw.get("inspection_role", "")),
                finding=str(raw.get("finding", "")),
                supports_claim=bool(raw.get("supports_claim", False)),
            )
        )
    return evidence_units


def _option_assessments_from_payload(
    payload: dict[str, Any],
    *,
    valid_options: set[str],
) -> dict[str, OptionAssessment]:
    """Validate finding-level option assessments without inferring missing evidence."""
    if not valid_options:
        return {}
    raw_assessments = payload.get("option_assessments", {})
    if not isinstance(raw_assessments, dict):
        return {}
    output: dict[str, OptionAssessment] = {}
    for raw_letter, raw_assessment in raw_assessments.items():
        letter = str(raw_letter).strip().upper()
        if letter not in valid_options or not isinstance(raw_assessment, dict):
            continue
        findings: list[EvidenceFinding] = []
        seen: set[tuple[str, str, int, str]] = set()
        raw_findings = raw_assessment.get("findings", [])
        if isinstance(raw_findings, list):
            for raw in raw_findings:
                if not isinstance(raw, dict):
                    continue
                text = str(raw.get("text", "")).strip()
                polarity = str(raw.get("polarity", "")).strip().lower()
                specificity = str(raw.get("specificity", "")).strip().lower()
                try:
                    strength = int(raw.get("strength", 0))
                    confidence = float(raw.get("confidence", 0.0))
                except (TypeError, ValueError):
                    continue
                if not text or polarity not in {"positive", "negative"}:
                    continue
                if specificity not in {"specific", "compatible", "absence_only"}:
                    continue
                if strength not in {-2, -1, 1, 2}:
                    continue
                if (polarity == "positive") != (strength > 0):
                    continue
                morphology_basis = str(raw.get("morphology_basis", "")).strip()
                is_absence_finding = bool(
                    re.match(
                        r"^\s*(?:no\b|without\b|absence\s+of\b|absent\b|"
                        r"lack(?:s|ing)?\s+of\b|"
                        r".{0,80}\bnot\s+(?:seen|identified|observed|visualized|present)\b|"
                        r"fail(?:s|ed)?\s+to\s+(?:show|demonstrate)\b)",
                        text.lower(),
                    )
                )
                if is_absence_finding:
                    # Missing morphology is only weak negative evidence for this option.
                    # A positive defining morphology may still contrast against alternatives
                    # later in its sentence (for example, "solid sheets lacking lumina").
                    if polarity == "positive":
                        continue
                    specificity = "absence_only"
                    strength = -1
                if specificity == "absence_only":
                    if polarity != "negative":
                        continue
                    strength = -1
                confidence = max(0.0, min(1.0, confidence))
                key = (" ".join(text.lower().split()), polarity, strength, specificity)
                if key in seen:
                    continue
                seen.add(key)
                findings.append(
                    EvidenceFinding(
                        text=text,
                        polarity=polarity,
                        strength=strength,
                        specificity=specificity,
                        confidence=confidence,
                        morphology_basis=morphology_basis,
                    )
                )
        try:
            overall = int(raw_assessment.get("overall_support_level", 0))
        except (TypeError, ValueError):
            overall = 0
        output[letter] = OptionAssessment(
            findings=findings,
            overall_support_level=max(-2, min(2, overall)),
        )
    return output


def _verification_status_from_visual_support(
    *,
    visual_support: str,
    supporting_claims: list[str],
    contradicting_claims: list[str],
    units: list[PatchCropInspectionRecord],
) -> str:
    """Map claim-specific VLM support to the internal verification status."""
    if visual_support == "supported" and (supporting_claims or units):
        return "verified"
    if visual_support == "not_supported":
        return "contradicted"
    if visual_support == "not_assessable" or not units:
        return "not_assessable"
    if contradicting_claims:
        return "contradicted"
    return "not_verified"


def _confidence_from_vlm_payload(
    payload: dict[str, Any],
    *,
    visual_support: str,
    uncertainty: str,
    image_quality: str,
) -> float:
    """Return inspect confidence based on visual evidence, not retrieval scores."""
    try:
        value = float(payload.get("confidence", 0.0))
    except (TypeError, ValueError):
        value = 0.0
    if value <= 0:
        value = 0.72 if visual_support in {"supported", "not_supported"} else 0.35
    if uncertainty == "high":
        value = min(value, 0.45)
    if image_quality in {"poor", "not_assessable"}:
        value = min(value, 0.35)
    if visual_support in {"equivocal", "not_assessable"}:
        value = min(value, 0.5)
    return max(0.0, min(1.0, value))


def _format_magnification(value: float) -> str:
    """Format a magnification float for prompts and evidence JSON."""
    if float(value).is_integer():
        return f"{int(value)}x"
    return f"{value:g}x"


def _region_by_id(database: WSIStaticDatabase, region_id: str) -> RegionCaptionRecord | None:
    """Return a region record by id."""
    for record in database.region_caption_index:
        if record.region_id == region_id:
            return record
    return None


def _retrieval_notes_from_region_and_units(
    region: RegionCaptionRecord | None,
    units: list[PatchCropInspectionRecord],
) -> list[str]:
    """Build non-diagnostic retrieval notes from static crop/patch records."""
    notes: list[str] = []
    if region is not None:
        if region.pathology_entities:
            notes.append("Stage 1 VLM region entities: " + ", ".join(region.pathology_entities[:4]))
        top_concepts = sorted(region.conch_concept_scores, key=lambda item: item.score, reverse=True)[:3]
        if top_concepts:
            notes.append(
                "CONCH retrieval cues only: "
                + ", ".join(
                    f"{_display_concept(item.concept)}={item.score:.2f}/{item.retrieval_strength}"
                    for item in top_concepts
                )
            )
    tag_counts: dict[str, int] = {}
    unit_type_counts: dict[str, int] = {}
    role_counts: dict[str, int] = {}
    for unit in units:
        unit_type_counts[unit.unit_type] = unit_type_counts.get(unit.unit_type, 0) + 1
        role_counts[unit.inspection_role] = role_counts.get(unit.inspection_role, 0) + 1
        for tag in unit.morphology_tags:
            tag_counts[tag] = tag_counts.get(tag, 0) + 1
    if tag_counts:
        ranked = sorted(tag_counts.items(), key=lambda item: item[1], reverse=True)
        notes.append("precomputed local morphology tags: " + ", ".join(f"{name}({count})" for name, count in ranked[:4]))
    if units:
        type_text = ", ".join(f"{name}={count}" for name, count in sorted(unit_type_counts.items()))
        role_text = ", ".join(f"{name}={count}" for name, count in sorted(role_counts.items()))
        notes.append(
            f"retrieved {len(units)} local inspection unit(s) under the ROI "
            f"({type_text}; roles: {role_text}); morphology is not verified unless findings are produced below"
        )
    if units and not tag_counts:
        notes.append("inspection units retrieved but not morphologically verified by a local model or inspect-time VLM")
    return notes


def _inspection_observation(
    unit: PatchCropInspectionRecord,
    *,
    query_terms: set[str],
    region: RegionCaptionRecord | None,
) -> LocalInspectionObservation:
    """Build one reasoning-friendly local crop/patch observation."""
    morphology_findings = [
        f"precomputed morphology tag: {tag}"
        for tag in unit.morphology_tags
    ] or ["inspection unit retrieved; no morphology model or inspect-time VLM finding available"]
    if unit.cell_level_features:
        cellular_findings = [f"{name}={value:.3f}" for name, value in sorted(unit.cell_level_features.items())]
    elif unit.inspection_role == "architecture":
        cellular_findings = ["architecture-level crop; cellular features not expected"]
    else:
        cellular_findings = ["cell-level features not precomputed"]
    support_terms = set()
    for tag in unit.morphology_tags:
        support_terms.update(_tokenize(tag))
    overlap = query_terms & support_terms
    supporting_claims = []
    if overlap:
        supporting_claims.append(
            f"local morphology tag in {unit.inspection_unit_id} supports query terms: {', '.join(sorted(overlap))}"
        )
    elif unit.morphology_tags and not query_terms:
        supporting_claims.append(
            f"precomputed local morphology in {unit.inspection_unit_id} provides {unit.inspection_role} context for "
            f"{', '.join(unit.morphology_tags[:3])}"
        )
    contradicting_claims = []
    if unit.artifact_ratio >= 0.5:
        contradicting_claims.append(f"inspection unit {unit.inspection_unit_id} has high artifact ratio")
    uncertainty = "low" if unit.tissue_ratio >= 0.7 and unit.artifact_ratio <= 0.1 else "moderate"
    if unit.tissue_ratio < 0.2 or unit.artifact_ratio > 0.4:
        uncertainty = "high"
    return LocalInspectionObservation(
        inspection_unit_id=unit.inspection_unit_id,
        unit_type=unit.unit_type,
        inspection_role=unit.inspection_role,
        parent_crop_id=unit.parent_crop_id,
        level0_bbox=unit.level0_bbox,
        coordinate=_bbox_to_text(unit.level0_bbox),
        magnification=unit.magnification,
        image_reference=unit.representative_image_path,
        morphology_findings=morphology_findings,
        cellular_findings=cellular_findings,
        supporting_claims=supporting_claims,
        contradicting_claims=contradicting_claims,
        uncertainty=uncertainty,
    )


def _inspection_uncertainty(
    units: list[PatchCropInspectionRecord],
    supporting_claims: list[str],
    contradicting_claims: list[str],
    verification_status: str,
) -> str:
    """Summarize uncertainty for the inspected local unit set."""
    if contradicting_claims or not units:
        return "high"
    if verification_status in {"not_verified", "not_assessable"}:
        return "high"
    has_architecture = any(unit.inspection_role == "architecture" for unit in units)
    has_detail = any(unit.inspection_role in {"fine_morphology", "cellular_detail"} for unit in units)
    if has_architecture and has_detail and supporting_claims:
        return "low"
    return "moderate"


def _verification_status(
    supporting_claims: list[str],
    contradicting_claims: list[str],
    units: list[PatchCropInspectionRecord],
) -> str:
    """Classify whether Patch Inspect produced true local morphology evidence."""
    if contradicting_claims:
        return "contradicted"
    if supporting_claims:
        return "verified"
    if units:
        return "not_verified"
    return "not_assessable"


def _inspection_confidence(
    *,
    units: list[PatchCropInspectionRecord],
    supporting_claims: list[str],
    contradicting_claims: list[str],
    uncertainty: str,
    verification_status: str,
) -> float:
    """Return confidence from true local morphology evidence, not static retrieval."""
    if verification_status == "not_assessable":
        return 0.05
    if verification_status == "not_verified":
        return 0.22 if units else 0.05
    base = 0.45 + 0.12 * len(supporting_claims) - 0.18 * len(contradicting_claims)
    if any(unit.inspection_role == "architecture" for unit in units):
        base += 0.05
    if any(unit.inspection_role in {"fine_morphology", "cellular_detail"} for unit in units):
        base += 0.05
    if uncertainty == "low":
        base += 0.05
    if uncertainty == "high":
        base -= 0.18
    return max(0.05, min(0.95, base))


def _inspection_unit_sort_key(unit: PatchCropInspectionRecord) -> tuple[int, str]:
    """Prefer architecture context before fine-detail local units."""
    role_order = {
        "architecture": 0,
        "fine_morphology": 1,
        "cellular_detail": 2,
        "artifact_qc": 3,
    }
    return role_order.get(unit.inspection_role, 9), unit.inspection_unit_id


def _global_slide_summary(
    *,
    tissue_layout: str,
    patterns: list[str],
    entities: list[str],
    qc_notes: str,
    suggested_roi_ids: list[str],
) -> str:
    """Compose a DVD-style global browse observation."""
    pattern_text = ", ".join(patterns[:4]) or "no dominant tissue pattern indexed"
    entity_text = ", ".join(entities[:5]) or "no candidate pathology entity indexed"
    roi_text = ", ".join(suggested_roi_ids[:5]) or "no ROI available"
    layout = tissue_layout or "Global tissue layout is not specified in the registry."
    qc = qc_notes or "computed QC notes are unavailable"
    return (
        f"{layout} Major indexed patterns include {pattern_text}. "
        f"Candidate pathology entities include {entity_text}. "
        f"{qc}. Suggested ROIs/search anchors: {roi_text}."
    )


def _browse_spatial_records(
    records: list[RegionCaptionRecord],
    *,
    top_k: int,
) -> list[RegionCaptionRecord]:
    """Select static regions across the slide without using question keywords."""
    candidates = [
        record
        for record in records
        if record.linked_inspection_unit_ids
    ]
    if len(candidates) <= top_k:
        return candidates
    min_x = min(record.level0_bbox.center()[0] for record in candidates)
    max_x = max(record.level0_bbox.center()[0] for record in candidates)
    min_y = min(record.level0_bbox.center()[1] for record in candidates)
    max_y = max(record.level0_bbox.center()[1] for record in candidates)
    width = max(1.0, max_x - min_x)
    height = max(1.0, max_y - min_y)
    selected: list[RegionCaptionRecord] = []
    remaining = sorted(
        candidates,
        key=lambda record: (
            record.index_role != "primary",
            -len(record.caption_for_retrieval or ""),
            record.region_id,
        ),
    )
    while remaining and len(selected) < top_k:
        if not selected:
            best = remaining[0]
        else:
            best = max(
                remaining,
                key=lambda record: min(
                    (
                        ((record.level0_bbox.center()[0] - prior.level0_bbox.center()[0]) / width) ** 2
                        + ((record.level0_bbox.center()[1] - prior.level0_bbox.center()[1]) / height) ** 2
                    ) ** 0.5
                    for prior in selected
                ),
            )
        selected.append(best)
        remaining = [record for record in remaining if record.region_id != best.region_id]
    return selected


def _browse_region_payload(record: RegionCaptionRecord) -> dict[str, Any]:
    """Render one static low-magnification region for global reasoning."""
    top_concepts = sorted(
        record.conch_concept_scores,
        key=lambda item: item.score,
        reverse=True,
    )[:3]
    return {
        "region_id": record.region_id,
        "coordinate": _bbox_to_text(record.level0_bbox),
        "magnification": _format_magnification(record.magnification),
        "caption": (
            record.caption_for_retrieval
            or record.structured_caption.histology_caption
            or ""
        ),
        "selection_source": record.selection_source,
        "index_role": record.index_role,
        "trigger_concept": record.trigger_concept,
        "trigger_family": record.trigger_family,
        "selection_policy": record.selection_policy,
        "caption_status": "captioned" if record.caption_for_retrieval else "embedding_only",
        "top_concept_cues": [
            {"concept": item.concept, "score": round(float(item.score), 6)}
            for item in top_concepts
        ],
        "available_inspection_unit_ids": record.linked_inspection_unit_ids,
    }


def _browse_matched_entities(query: str, entities: list[Any]) -> list[str]:
    """Match stable registry entities to the current browse question."""
    query_terms = _tokenize(query)
    if not query_terms:
        return []
    return [
        entity.entity
        for entity in entities
        if _tokenize(
            f"{entity.entity} {entity.spatial_distribution}"
        ) & query_terms
    ]


def _browse_spatial_coverage(
    region_ids: list[str],
    *,
    records_by_id: dict[str, RegionCaptionRecord],
    database: WSIStaticDatabase,
) -> dict[str, Any]:
    """Summarize coarse 3x3 spatial zones covered by selected static regions."""
    thumbnail = next(
        (
            unit
            for unit in database.slide_registry.pyramid_units
            if unit.unit_type == "thumbnail"
        ),
        None,
    )
    if thumbnail is not None:
        slide_width = max(1, thumbnail.level0_bbox.width)
        slide_height = max(1, thumbnail.level0_bbox.height)
    else:
        slide_width = max(
            (
                record.level0_bbox.x + record.level0_bbox.width
                for record in records_by_id.values()
            ),
            default=1,
        )
        slide_height = max(
            (
                record.level0_bbox.y + record.level0_bbox.height
                for record in records_by_id.values()
            ),
            default=1,
        )
    zones: list[str] = []
    for region_id in region_ids:
        record = records_by_id.get(region_id)
        if record is None:
            continue
        center_x, center_y = record.level0_bbox.center()
        column = min(2, max(0, int(3 * center_x / slide_width)))
        row = min(2, max(0, int(3 * center_y / slide_height)))
        zones.append(f"row_{row + 1}_col_{column + 1}")
    covered = _dedupe(zones)
    return {
        "grid": "3x3_level0",
        "covered_zones": covered,
        "covered_zone_count": len(covered),
        "total_zone_count": 9,
        "coverage_fraction": round(len(covered) / 9.0, 6),
        "selected_region_count": len(region_ids),
    }


def _query_related_browse_observation(
    *,
    query: str,
    mode: str,
    matched_entities: list[str],
    representative_regions: list[dict[str, Any]],
    spatial_coverage: dict[str, Any],
    fallback_summary: str,
) -> str:
    """Compose an auditable query-related observation from static metadata."""
    if not query:
        return fallback_summary
    lines = [
        f"Query-conditioned global browse for: {query}",
        f"Browse mode={mode}; matched registry entities={matched_entities or ['none']}.",
        (
            "Spatial coverage="
            f"{spatial_coverage.get('covered_zone_count', 0)}/"
            f"{spatial_coverage.get('total_zone_count', 9)} coarse zones; "
            f"selected_regions={spatial_coverage.get('selected_region_count', 0)}."
        ),
    ]
    for region in representative_regions:
        caption = str(region.get("caption") or "").strip()
        if caption:
            evidence = caption
        else:
            cues = ", ".join(
                f"{item['concept']}={item['score']:.3f}"
                for item in region.get("top_concept_cues", [])
            )
            evidence = f"no static VLM caption; retrieval cues: {cues or 'none'}"
        lines.append(
            f"- {region['region_id']} ({region['coordinate']}): {evidence} "
            f"[{region['caption_status']}; source={region['selection_source']}]"
        )
    return "\n".join(lines)


def _available_search_directions(registry) -> list[str]:
    """Return high-level search directions from the global registry."""
    directions = []
    directions.extend(entity.entity for entity in registry.candidate_diagnostic_entities)
    directions.extend(registry.major_tissue_patterns)
    directions.extend(registry.available_roi_ids[:3])
    return _dedupe(directions)[:10]


def _matched_entities(entities: list[str], query_terms: set[str]) -> list[str]:
    """Return entities that overlap the query."""
    return [
        entity
        for entity in entities
        if _tokenize(entity) & query_terms
    ]


def _retrieval_reason(
    *,
    record: RegionCaptionRecord,
    query: str,
    matched_fields: list[str],
    query_concepts: list[ConceptScore],
    why_matches: list[str],
    query_concept_margin: float | None,
) -> str:
    """Build a human-readable retrieval reason."""
    concept_text = ", ".join(
        f"{_display_concept(item.concept)}={item.score:.3f}, rank={item.concept_rank}, "
        f"query_strength={_query_specific_conch_strength([item], query_concept_margin=query_concept_margin)}"
        for item in query_concepts[:3]
    )
    visible_fields = [
        field
        for field in matched_fields
        if not field.startswith("conch_retrieval:")
    ]
    conch_fields = [
        field.removeprefix("conch_retrieval:")
        for field in matched_fields
        if field.startswith("conch_retrieval:")
    ]
    visible_clause = (
        f"Visible Stage 1 VLM evidence matched via {', '.join(visible_fields)}. "
        if visible_fields
        else "No visible Stage 1 VLM caption/entity match was found for this query. "
    )
    conch_clause = ""
    if concept_text:
        margin_text = "unknown" if query_concept_margin is None else f"{query_concept_margin:.3f}"
        query_strength = _query_specific_conch_strength(
            query_concepts,
            query_concept_margin=query_concept_margin,
        )
        if query_strength == "weak":
            lead = "CONCH provides only a weak or non-supportive query-specific retrieval cue here"
        else:
            lead = f"CONCH provides a {query_strength} query-specific retrieval cue here"
        conch_clause = (
            f"{lead}: {concept_text}; query_concept_margin={margin_text}. "
            "This cue ranks the ROI for inspection and does not verify the finding. "
        )
    elif conch_fields:
        conch_clause = "CONCH matched the query as a retrieval cue, but no query concept score was available. "
    matched_text = "; ".join(why_matches) if why_matches else "ranked by indexed region retrieval signals"
    return (
        f"{record.region_id} retrieved for '{query}'. "
        f"{visible_clause}{conch_clause}"
        f"Retrieval details: {matched_text}. "
        "Evidence status: requires Patch Inspect for local morphology verification."
    )


def _caption_evidence(record: RegionCaptionRecord, matched_fields: list[str]) -> list[str]:
    """Return visible caption evidence snippets from Stage 1 VLM fields."""
    evidence = []
    if "caption_for_retrieval" in matched_fields or "structured_caption" in matched_fields:
        evidence.append(record.structured_caption.histology_caption)
    return _dedupe(evidence)


def _entity_evidence(record: RegionCaptionRecord, query_terms: set[str]) -> list[str]:
    """Return visible entity matches from Stage 1 VLM entity extraction."""
    return _matched_entities(record.pathology_entities, query_terms)


def _conch_retrieval_cues(
    query_concepts: list[ConceptScore],
    *,
    query_concept_margin: float | None,
) -> list[str]:
    """Return non-diagnostic CONCH retrieval cue descriptions."""
    cues = []
    margin_text = "unknown" if query_concept_margin is None else f"{query_concept_margin:.3f}"
    for item in query_concepts:
        query_strength = _query_specific_conch_strength([item], query_concept_margin=query_concept_margin)
        if query_strength == "weak" and float(item.score) < 0.05:
            lead = "CONCH does not provide positive query-specific support"
        else:
            lead = f"CONCH provides a {query_strength} query-specific retrieval cue"
        cues.append(
            f"{lead} for {_display_concept(item.concept)} "
            f"(score={item.score:.3f}, rank={item.concept_rank}, query_strength={query_strength}, "
            f"top_margin={item.top1_top2_margin}, entropy={item.concept_entropy}, query_margin={margin_text}); "
            "requires VLM/patch-level verification."
        )
    return cues


def _conch_query_match_reason(item: ConceptScore) -> str:
    """Explain a CONCH concept overlap without promoting it to diagnostic support."""
    return (
        f"CONCH query concept overlap for {_display_concept(item.concept)} "
        f"(query_score={item.score:.3f}, rank={item.concept_rank}); retrieval cue only"
    )


def _query_specific_conch_strength(
    query_concepts: list[ConceptScore],
    *,
    query_concept_margin: float | None,
) -> str:
    """Classify strength using only query-matched concept scores, not the ROI's top concept."""
    if not query_concepts:
        return "weak"
    query_score = max(float(item.score) for item in query_concepts)
    best_rank = min(int(item.concept_rank or 999) for item in query_concepts)
    margin = float(query_concept_margin) if query_concept_margin is not None else -1.0
    if query_score >= 0.30 and best_rank <= 3 and margin >= 0.05:
        return "strong"
    if query_score >= 0.12 and best_rank <= 4 and margin >= -0.05:
        return "moderate"
    return "weak"


def _query_concept_margin(scores: list[ConceptScore], query_concepts: list[ConceptScore]) -> float | None:
    """Return query concept separation from the strongest non-query concept."""
    if not query_concepts or not scores:
        return None
    query_names = {item.concept for item in query_concepts}
    query_score = max(float(item.score) for item in query_concepts)
    other_score = max([float(item.score) for item in scores if item.concept not in query_names] or [0.0])
    return round(query_score - other_score, 6)


def _display_concept(concept: str) -> str:
    """Return method-facing concept names without deleting internal vocabulary classes."""
    return "adipose_soft_tissue" if concept == "fat_soft_tissue" else concept


def _bbox_to_text(bbox) -> str:
    """Format level-0 coordinates."""
    return f"x={bbox.x}, y={bbox.y}, w={bbox.width}, h={bbox.height}"


def _dedupe(values) -> list[str]:
    """Deduplicate values while preserving order."""
    output: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value).strip()
        if not text or text in seen:
            continue
        output.append(text)
        seen.add(text)
    return output


def _normalize_token(token: str) -> str:
    """Normalize one token or entity."""
    return token.lower().strip().replace("-", "_").replace(" ", "_")


def _structured_caption_polarity_terms(record: RegionCaptionRecord) -> tuple[set[str], set[str]]:
    """Tokenize structured caption fields while separating explicit negation."""
    caption = record.structured_caption
    parts: list[str] = [
        caption.histology_caption,
        caption.necrosis,
        caption.artifact,
        caption.caption_for_retrieval,
    ]
    parts.extend(caption.architecture)
    parts.extend(caption.stroma)
    parts.extend(caption.inflammation)
    parts.extend(caption.candidate_entities)
    positive_terms: set[str] = set()
    negative_terms: set[str] = set()
    for part in parts:
        positive, negative = _text_polarity_terms(str(part))
        positive_terms.update(positive)
        negative_terms.update(negative)
    return positive_terms - negative_terms, negative_terms


_LEXICAL_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "for", "from",
    "has", "have", "in", "into", "is", "it", "its", "of", "on", "or", "that", "the",
    "their", "these", "this", "to", "was", "were", "which", "with", "within", "without",
    "what", "where", "whether", "cell", "cells", "arranged", "arrangement", "feature",
    "features", "identified", "observed", "present", "representative", "seen", "show",
    "showing", "shows", "specific", "structure", "structures", "visual", "visible",
}

_TUMOR_CONTEXT_TERMS = {
    "cancer", "carcinoma", "lesion", "lesional", "malignancy", "malignant",
    "neoplasm", "neoplastic", "tumor", "tumour",
}

_LOW_INFORMATION_QUERY_TERMS = {
    "architecture", "architectural", "cytologic", "cytology", "distinct", "heterogeneity",
    "interface", "morphologic", "morphology", "pattern", "patterns", "predominant", "region",
    "regions", "rich", "spatially",
}

_NEGATION_RE = re.compile(
    r"\b(no|not|without|absent|absence of|lack of|lacking|negative for|not identified|not seen)\b",
    re.I,
)


def _text_polarity_terms(text: str) -> tuple[set[str], set[str]]:
    """Return positive and explicitly negated lexical terms from short pathology text."""
    positive: set[str] = set()
    negative: set[str] = set()
    clauses = re.split(r"[.;]|\bbut\b|\bhowever\b", text, flags=re.IGNORECASE)
    for clause in clauses:
        if not clause.strip():
            continue
        terms = _tokenize(_NEGATION_RE.sub(" ", clause))
        if _NEGATION_RE.search(clause):
            negative.update(terms)
        else:
            positive.update(terms)
    return positive - negative, negative


def _tokenize(text: str) -> set[str]:
    """Tokenize informative terms for lightweight lexical search."""
    raw = re.findall(r"[A-Za-z0-9_]+", text.lower())
    terms = {
        _normalize_token(token)
        for token in raw
        if token not in _LEXICAL_STOPWORDS and len(token) > 1
    }
    expanded = set(terms)
    for term in terms:
        expanded.update(
            part
            for part in term.split("_")
            if part and part not in _LEXICAL_STOPWORDS and len(part) > 1
        )
    return expanded
