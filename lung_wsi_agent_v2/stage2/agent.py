"""Agentic search runner for Stage 2."""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol
from uuid import uuid4

from lung_wsi_agent_v2.config import AppConfig
from lung_wsi_agent_v2.morphology import (
    MorphologyEvidenceFamily,
    MorphologyEvidenceStatus,
    infer_direct_query_evidence_family,
    morphology_search_spec,
)
from lung_wsi_agent_v2.io import write_json
from lung_wsi_agent_v2.schemas import (
    BoundingBox,
    BrowseResult,
    DynamicEvidenceBank,
    DynamicEvidenceItem,
    MorphologyEvidenceNeed,
    PatchInspectionResult,
    RegionSearchHit,
    WSIStaticDatabase,
)
from lung_wsi_agent_v2.stage2.tools import (
    PatchInspectTool,
    RegionSearchTool,
    SlideLevelBrowseTool,
    Stage2ToolContext,
)

ToolActionName = Literal["slide_level_browse", "region_search", "patch_inspect"]
# The ReAct planner is the sole diagnostic decision-maker; ``finish`` carries
# its answer and evidence references instead of invoking a second answer head.
PlannerActionName = Literal["slide_level_browse", "region_search", "patch_inspect", "finish"]

ClaimPolarityStatus = Literal[
    "no_local_inspection",
    "positive_supported",
    "negative_supported_in_inspected_regions",
    "negative_with_residual_uncertainty",
    "mixed",
    "indeterminate",
    "not_assessable",
]


@dataclass(frozen=True)
class AgentRunResult:
    """Result paths and in-memory objects from an agent run."""

    evidence_bank: DynamicEvidenceBank
    answer: dict
    evidence_bank_path: Path
    answer_path: Path


@dataclass(frozen=True)
class AgentAction:
    """One dynamic planner decision (a database tool or terminal FINISH)."""

    tool_name: PlannerActionName
    rationale: str
    search_query: str = ""
    browse_query: str = ""
    browse_mode: str = "hybrid"
    browse_top_k: int = 8
    browse_query_visual: bool = False
    region_id: str = ""
    sub_query: str = ""
    inspection_strategy: str = ""
    action_id: str = ""
    expected_evidence: str = ""
    target_evidence_family: str = ""
    finish_payload: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CandidateAction:
    """One validated action candidate exposed to the planner."""

    action_id: str
    tool_name: PlannerActionName
    arguments: dict[str, Any] = field(default_factory=dict)
    rationale: str = ""
    expected_evidence: str = ""
    tags: list[str] = field(default_factory=list)
    target_evidence_family: str = ""


@dataclass(frozen=True)
class ReflectionMetrics:
    """Reflection signals used to gate dynamic tool use."""

    tool_confidence: float
    cross_mag_consistency: float
    positive_cross_mag_consistency: float
    negative_cross_mag_consistency: float
    claim_polarity_status: ClaimPolarityStatus
    claim_entropy: float
    coverage_factor: float
    evidence_sufficient: bool
    human_review_recommended: bool
    # Auditable ROI-coverage gate for the terminal FINISH action (independent of the
    # quality/confidence-based ``evidence_sufficient`` signal).
    distinct_target_rois: int = 0
    required_target_rois: int = 0
    coverage_complete: bool = False
    coverage_gaps: list[str] = field(default_factory=list)
    conflicting_findings: list[str] = field(default_factory=list)
    unresolved_evidence_targets: list[str] = field(default_factory=list)
    morphology_evidence_needs: list[MorphologyEvidenceNeed] = field(default_factory=list)
    needs_new_region_search: bool = False
    needs_higher_magnification: bool = False
    no_new_evidence_last_step: bool = False
    remaining_step_budget: int = 0
    option_conflict: bool = False
    option_top: str = ""
    option_second: str = ""
    option_scores: dict[str, Any] = field(default_factory=dict)
    option_conflict_details: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class ClaimPolaritySummary:
    """Polarity-aware summary for the user claim in inspected local units."""

    status: ClaimPolarityStatus
    positive_regions: list[str]
    negative_regions: list[str]
    equivocal_regions: list[str]
    not_assessable_regions: list[str]
    inspected_region_count: int
    inspected_unit_count: int
    summary: str


@dataclass(frozen=True)
class StateSummary:
    """Compact state visible to the bounded planner."""

    user_query: str
    pass_id: int
    pass_objective: str
    browsed: bool
    browse_queries: list[str]
    searched_queries: list[str]
    retrieved_roi_ids: list[str]
    inspected_roi_ids: list[str]
    provisional_claims: list[str]
    uncertainty: str
    conflicts: list[str]
    claim_polarity_status: ClaimPolarityStatus
    positive_regions: list[str]
    negative_regions: list[str]
    equivocal_regions: list[str]
    remaining_step_budget: int
    confirmed_visual_evidence: list[str] = field(default_factory=list)
    current_diagnostic_hypotheses: list[str] = field(default_factory=list)
    conflicting_findings: list[str] = field(default_factory=list)
    unresolved_evidence_targets: list[str] = field(default_factory=list)
    available_uninspected_candidate_count: int = 0
    available_morphology_augmented_count: int = 0
    remaining_action_budget: int = 0
    remaining_patch_inspection_budget: int = 0
    option_conflict: bool = False
    option_ranking: list[dict[str, Any]] = field(default_factory=list)
    option_conflict_details: list[dict[str, Any]] = field(default_factory=list)
    tool_observation_history: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class PlannerDecision:
    """Auditable bounded-planner decision."""

    selected_action: AgentAction
    planner_name: str
    state_summary: StateSummary
    reflection_metrics: ReflectionMetrics
    candidate_actions: list[CandidateAction]
    validator_status: Literal["accepted", "fallback"]
    validator_message: str = ""
    fallback_used: bool = False


@dataclass(frozen=True)
class TerminationDecision:
    """Controller-level terminal decision outside the bounded planner action space."""

    status: Literal["stop", "human_review", "budget_exhausted"]
    reason: str
    state_summary: StateSummary
    reflection_metrics: ReflectionMetrics
    candidate_actions: list[CandidateAction]
    source: str = "termination_policy"


@dataclass(frozen=True)
class DiagnosticPassSummary:
    """Pass-level reflection summary for multi-pass diagnostic search."""

    pass_id: int
    pass_objective: str
    start_step: int
    end_step: int
    actions: list[dict[str, Any]]
    pass_summary: str
    reflection_metrics: ReflectionMetrics
    status: Literal["continue", "stop", "human_review", "budget_exhausted"]
    next_pass_reason: str
    unresolved_evidence_targets: list[str] = field(default_factory=list)
    recommended_next_searches: list[str] = field(default_factory=list)


class Planner(Protocol):
    """Protocol for bounded planners that can only select from candidate actions."""

    name: str

    def select_action(
        self,
        *,
        state_summary: StateSummary,
        metrics: ReflectionMetrics,
        candidates: list[CandidateAction],
    ) -> AgentAction:
        """Select one action from a restricted candidate set."""


@dataclass(frozen=True)
class CompetingSearchPlan:
    """Evidence-grounded hypotheses and one query that discriminates between them."""

    hypotheses: list[str]
    search_query: str
    rationale: str = ""


class SearchQueryGenerator(Protocol):
    """Generate open H&E retrieval queries without routing by benchmark task label."""

    def initial_queries(self, query: str, browse_result: BrowseResult | None = None) -> list[str]:
        """Return two to four visual retrieval phrases for the original question."""

    def competing_plan(
        self,
        *,
        query: str,
        state: "AgentState",
        metrics: ReflectionMetrics,
    ) -> CompetingSearchPlan | None:
        """Return a contrastive search plan when observed evidence is inconsistent."""


class RuleBasedSearchQueryGenerator:
    """Offline fallback that stays morphology-neutral before local evidence exists."""

    def initial_queries(self, query: str, browse_result: BrowseResult | None = None) -> list[str]:
        return _neutral_initial_queries(query, browse_result)

    def competing_plan(
        self,
        *,
        query: str,
        state: "AgentState",
        metrics: ReflectionMetrics,
    ) -> CompetingSearchPlan | None:
        search_query = _option_discriminator_search_query(state)
        if not search_query:
            search_query = _alternative_search_query(query, state)
        if not search_query:
            return None
        return CompetingSearchPlan(
            hypotheses=[
                option
                for option in (metrics.option_top, metrics.option_second)
                if option
            ],
            search_query=search_query,
            rationale="Search visible discriminating morphology for the top conflicting options.",
        )


class LLMSearchQueryGenerator:
    """Use the planner LLM to generate open visual queries and competing hypotheses."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: str | None,
        temperature: float,
        timeout: int,
        fallback: SearchQueryGenerator | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        self.temperature = temperature
        self.timeout = timeout
        self.fallback = fallback or RuleBasedSearchQueryGenerator()
        self._initial_cache: dict[str, list[str]] = {}
        self._competing_cache: dict[str, CompetingSearchPlan | None] = {}

    def initial_queries(self, query: str, browse_result: BrowseResult | None = None) -> list[str]:
        cache_key = query.strip()
        if cache_key in self._initial_cache:
            return list(self._initial_cache[cache_key])
        payload = {
            "question": query,
            "instruction": (
                "Generate 2 to 4 short retrieval phrases for a prebuilt H&E WSI region index. "
                "This is the initial search before any local ROI evidence exists. Keep every phrase non-committal: "
                "do not introduce a named diagnosis, subtype, or architectural pattern unless that exact concept "
                "already appears in the user's question. Search representative lesional architecture, spatially "
                "distinct morphology, tumor-stroma interface, tissue quality, or heterogeneity as appropriate. "
                "Do not route by a benchmark category, assume an answer, enumerate a fixed differential, or use "
                "IHC, molecular, staging, treatment, or clinical features. Return JSON only: "
                "{\"queries\": [\"...\", \"...\"]}."
            ),
        }
        try:
            response = self._chat_json(
                system_prompt=(
                    "You translate pathology visual questions into concise, hypothesis-neutral H&E retrieval "
                    "phrases. Before local evidence, you never introduce a candidate diagnosis or pattern that "
                    "the question itself did not name. You do not use benchmark task labels."
                ),
                payload=payload,
            )
            queries = _filter_noncommittal_initial_queries(
                query,
                _sanitize_generated_queries(response.get("queries"), limit=4),
            )
            if len(queries) < 2:
                queries = _dedupe([*queries, *self.fallback.initial_queries(query, browse_result)])[:4]
        except Exception:
            queries = self.fallback.initial_queries(query, browse_result)
        if len(queries) < 2:
            queries = _dedupe([*queries, *_neutral_initial_queries(query, browse_result)])
        self._initial_cache[cache_key] = queries[:4]
        return list(self._initial_cache[cache_key])

    def competing_plan(
        self,
        *,
        query: str,
        state: "AgentState",
        metrics: ReflectionMetrics,
    ) -> CompetingSearchPlan | None:
        evidence = _competing_evidence_summary(state)
        cache_key = json.dumps([query, evidence], ensure_ascii=True, sort_keys=True)
        if cache_key in self._competing_cache:
            return self._competing_cache[cache_key]
        payload = {
            "question": query,
            "observed_evidence": evidence,
            "reflection_metrics": asdict(metrics),
            "instruction": (
                "The inspected H&E evidence is inconsistent or equivocal. Infer 2 or 3 plausible competing "
                "morphology hypotheses from the observations themselves, without using a fixed task-specific "
                "differential. Then generate exactly one short region-search phrase containing the concrete H&E "
                "features that best distinguish the strongest alternatives. Search for both supporting and "
                "contradicting evidence. Do not use IHC, molecular, staging, treatment, or clinical information. "
                "Return JSON only: {\"hypotheses\": [\"H1\", \"H2\"], "
                "\"search_query\": \"...\", \"rationale\": \"...\"}."
            ),
        }
        try:
            response = self._chat_json(
                system_prompt=(
                    "You are the contrastive-search component of a general H&E WSI ReAct planner. "
                    "Ground every hypothesis and discriminator in the supplied visual evidence."
                ),
                payload=payload,
            )
            hypotheses = _sanitize_generated_queries(response.get("hypotheses"), limit=3)
            search_queries = _sanitize_generated_queries([response.get("search_query")], limit=1)
            plan = (
                CompetingSearchPlan(
                    hypotheses=hypotheses,
                    search_query=search_queries[0],
                    rationale=str(response.get("rationale") or "").strip(),
                )
                if len(hypotheses) >= 2 and search_queries
                else None
            )
        except Exception:
            plan = self.fallback.competing_plan(query=query, state=state, metrics=metrics)
        self._competing_cache[cache_key] = plan
        return plan

    def _chat_json(self, *, system_prompt: str, payload: dict[str, Any]) -> dict[str, Any]:
        from openai import OpenAI

        client = OpenAI(
            api_key=self.api_key or _resolve_planner_api_key(),
            base_url=self.base_url,
            timeout=self.timeout,
        )
        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=True, indent=2)},
            ],
            temperature=self.temperature,
        )
        content = response.choices[0].message.content
        if not content:
            raise RuntimeError("empty LLM search-query response")
        return _extract_json_object(str(content))


@dataclass
class AgentState:
    """Mutable observe-reason-act state for one query."""

    browse_result: BrowseResult | None = None
    browse_results: dict[str, BrowseResult] = field(default_factory=dict)
    search_results: dict[str, list[RegionSearchHit]] = field(default_factory=dict)
    search_roles: dict[str, str] = field(default_factory=dict)
    inspections: dict[str, PatchInspectionResult] = field(default_factory=dict)
    trace: list[dict] = field(default_factory=list)
    pass_summaries: list[DiagnosticPassSummary] = field(default_factory=list)
    human_review_reason: str = ""
    # Frozen ROI coverage anchor set (Browse suggested + initial neutral retrieval
    # inspectable ROIs). Once frozen it cannot be shrunk by later competing searches,
    # so a narrow discriminative query can add evidence but never lower required coverage.
    coverage_anchor_roi_ids: list[str] | None = None
    termination_reason: str = ""
    last_evidence_sufficient: bool = False
    finish_payload: dict[str, Any] | None = None


class CandidateActionGenerator:
    """Generate legal database actions from the current state."""

    def __init__(self, query_generator: SearchQueryGenerator | None = None) -> None:
        self.query_generator = query_generator or RuleBasedSearchQueryGenerator()

    def generate(
        self,
        *,
        query: str,
        state: AgentState,
        context: Stage2ToolContext,
        metrics: ReflectionMetrics,
        step: int,
        max_steps: int,
        answer_action_enabled: bool = False,
    ) -> list[CandidateAction]:
        """Return candidate actions the planner is allowed to choose.

        When ``answer_action_enabled`` is set (real ReAct loop with an LLM planner),
        a terminal FINISH candidate is exposed once coverage is complete so the
        planner can return its decision with exact evidence references.
        """
        candidates: list[CandidateAction] = []

        if state.browse_result is None:
            candidates.append(
                CandidateAction(
                    action_id="browse:query_context",
                    tool_name="slide_level_browse",
                    arguments={"query": query, "mode": "hybrid", "top_k": 8},
                    rationale=(
                        "Browse static slide and region metadata in relation to the user question; "
                        "the planner may refine query, mode, and top_k."
                    ),
                    expected_evidence="Query-related global context, representative regions, spatial coverage, and visual references.",
                    tags=["global_context", "coverage"],
                )
            )
        elif (
            len(state.browse_results) < 2
            and state.search_results
            and not metrics.evidence_sufficient
        ):
            candidates.append(
                CandidateAction(
                    action_id="browse:reassess_context",
                    tool_name="slide_level_browse",
                    arguments={
                        "query": query,
                        "mode": "hybrid",
                        "top_k": 8,
                        "query_visual": bool(
                            context.app_config is not None
                            and context.app_config.stage2.query_time_global_visual
                        ),
                    },
                    rationale=(
                        "Build a query-conditioned refreshed global view from Stage 1 global assets "
                        "and query-relevant candidate-bank/primary ROIs when current evidence is insufficient."
                    ),
                    expected_evidence=(
                        "A query-specific low/intermediate-magnification visual observation over newly "
                        "retrieved candidate-bank regions, with an explicit recommendation on whether PatchInspect is needed."
                    ),
                    tags=["global_context", "query_visual", "candidate_bank", "evidence_gap"],
                )
            )

        if not _is_global_only_query(query):
            for search_query in self.query_generator.initial_queries(query, state.browse_result):
                # Direct morphology phrases are deferred to the structured evidence-family
                # path after global context and primary tumor-rich inspection.
                if infer_direct_query_evidence_family(search_query) is not None:
                    continue
                if search_query not in state.search_results:
                    candidates.append(
                        CandidateAction(
                            action_id=f"search:{_safe_action_id(search_query)}",
                            tool_name="region_search",
                            arguments={"query": search_query},
                            rationale=f"Retrieve regions relevant to '{search_query}'.",
                            expected_evidence=(
                                "Ranked ROI retrieval bundle with visible VLM caption/entity evidence, "
                                "weak CONCH retrieval cues, and linked inspection units."
                            ),
                            tags=["search", "claim_resolution"],
                        )
                    )

        if state.browse_result is not None and not state.search_results and not _is_global_only_query(query):
            browse_query = _browse_suggested_query(state.browse_result)
            if browse_query:
                candidates.append(
                    CandidateAction(
                        action_id=f"search:browse_suggested:{_safe_action_id(browse_query)}",
                        tool_name="region_search",
                        arguments={"query": browse_query},
                        rationale=f"Follow Browse-suggested search direction '{browse_query}'.",
                        expected_evidence="ROI evidence bundle linked to the global registry subject.",
                        tags=["search", "browse_suggested"],
                    )
                )

        for hit in _ranked_uninspected_hits(state):
            if _roi_exists(context.database, hit.region_id):
                candidates.append(
                    CandidateAction(
                        action_id=f"inspect:{hit.region_id}",
                        tool_name="patch_inspect",
                        arguments={
                            "region_id": hit.region_id,
                            "sub_query": _default_inspection_sub_query(query),
                        },
                        rationale=f"Inspect retrieved local crops/patches in {hit.region_id} for morphology verification.",
                        expected_evidence=(
                            "Open visual answer plus architecture-level and fine-morphology findings with explicit "
                            "positive, negative, equivocal, or not-assessable polarity."
                        ),
                        tags=["inspect", "cross_mag_verification", "open_vqa"],
                    )
                )

        candidates.extend(
            _morphology_evidence_search_candidates(
                state=state,
                context=context,
                metrics=metrics,
                max_candidates=(
                    (
                        context.app_config.stage2.max_morphology_search_candidates_per_step
                        if context.app_config is not None
                        else 2
                    )
                    if metrics.remaining_step_budget >= 2
                    else 0
                ),
            )
        )

        if _needs_competing_evidence(state, metrics):
            competing_plan = self.query_generator.competing_plan(query=query, state=state, metrics=metrics)
            if competing_plan and competing_plan.search_query not in state.search_results:
                hypothesis_text = "; ".join(competing_plan.hypotheses)
                candidates.append(
                    CandidateAction(
                        action_id=f"search:competing:{_safe_action_id(competing_plan.search_query)}",
                        tool_name="region_search",
                        arguments={"query": competing_plan.search_query},
                        rationale=(
                            competing_plan.rationale
                            or f"Resolve observed evidence conflict between: {hypothesis_text}."
                        ),
                        expected_evidence=(
                            "Contrastive H&E evidence that supports one current hypothesis while contradicting "
                            "the strongest competitor."
                        ),
                        tags=["search", "competing_evidence", "conflict_resolution", "claim_resolution"],
                    )
                )

        if metrics.claim_entropy > 0.62 and state.search_results:
            alternative_query = _alternative_search_query(query, state)
            if alternative_query and alternative_query not in state.search_results:
                candidates.append(
                    CandidateAction(
                        action_id=f"search:alternative:{_safe_action_id(alternative_query)}",
                        tool_name="region_search",
                        arguments={"query": alternative_query},
                        rationale="Claim entropy is high; search a related diagnostic entity for disambiguation.",
                        expected_evidence="Alternative ROI evidence that can reduce uncertainty.",
                        tags=["search", "entropy_reduction"],
                    )
                )

        if (
            answer_action_enabled
            and _has_pixel_grounded_evidence(state)
            and (metrics.coverage_complete or _has_sufficient_query_visual(state))
        ):
            candidates.append(
                CandidateAction(
                    action_id="finish:emit",
                    tool_name="finish",
                    arguments={
                        "answer_mode": (
                            "letter"
                            if _question_option_letters(query)
                            else "phrase"
                        ),
                        "allowed_answers": _question_option_letters(query),
                    },
                    rationale=(
                        "Local ROI coverage is complete or the query-specific refreshed global visual tool "
                        "explicitly judged its architecture/distribution evidence sufficient. "
                        f"Local coverage={metrics.distinct_target_rois}/{metrics.required_target_rois}; "
                        "finish with exact evidence references only when further "
                        "tool calls would not change the decision. If evidence conflicts, finish may still "
                        "return a provisional low-confidence answer with human review requested."
                    ),
                    expected_evidence="Final decision linked to already observed regions and inspection units.",
                    tags=["finish", "terminate"],
                )
            )

        return _dedupe_candidates(candidates)


class RuleBasedPlanner:
    """Deterministic fallback planner over a candidate action set."""

    name = "rule_based_fallback"

    def select_action(
        self,
        *,
        state_summary: StateSummary,
        metrics: ReflectionMetrics,
        candidates: list[CandidateAction],
    ) -> AgentAction:
        """Select one candidate using deterministic reflection gates."""
        if not candidates:
            raise RuntimeError("No legal tool action is available.")

        action = _candidate_by_tag(candidates, "competing_evidence")
        if action is not None:
            return _action_from_candidate(
                action,
                "Observed evidence is inconsistent; search morphology that distinguishes the current hypotheses.",
            )

        if not metrics.evidence_sufficient:
            action = _candidate_by_tag(candidates, "cross_mag_verification")
            if action is not None:
                return _action_from_candidate(
                    action,
                    "A retrieved ROI still lacks local polarity-aware morphology verification.",
                )

        if metrics.cross_mag_consistency < 0.45:
            action = _candidate_by_tag(candidates, "cross_mag_verification")
            if action is not None:
                return _action_from_candidate(action, "Cross-magnification consistency is low; inspect a retrieved ROI.")

        if not metrics.evidence_sufficient and metrics.needs_new_region_search:
            action = _candidate_by_tag(candidates, "evidence_gap")
            if action is not None:
                return _action_from_candidate(
                    action,
                    "A relevant morphology evidence family remains unresolved; retrieve a new region.",
                )

        if metrics.claim_entropy > 0.62:
            action = _candidate_by_tag(candidates, "entropy_reduction") or _candidate_by_tool(candidates, "region_search")
            if action is not None:
                return _action_from_candidate(action, "Claim entropy is high; gather alternative regional evidence.")

        if metrics.coverage_factor < 0.35:
            action = _candidate_by_tag(candidates, "coverage") or _candidate_by_tag(candidates, "browse_suggested")
            if action is not None:
                return _action_from_candidate(action, "Spatial coverage is limited; gather broader context.")

        if metrics.tool_confidence < 0.55:
            action = _candidate_by_tool(candidates, "patch_inspect") or _candidate_by_tool(candidates, "region_search")
            if action is not None:
                return _action_from_candidate(action, "Tool confidence is low; request stronger evidence.")

        for tool_name in ("region_search", "patch_inspect", "slide_level_browse"):
            action = _candidate_by_tool(candidates, tool_name)
            if action is not None:
                return _action_from_candidate(action, action.rationale)
        return _action_from_candidate(candidates[0], candidates[0].rationale)


class LLMGuidedPlanner:
    """LLM selector constrained to the candidate action set."""

    name = "llm_guided_bounded"

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: str | None,
        temperature: float,
        timeout: int,
        fallback: Planner | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        self.temperature = temperature
        self.timeout = timeout
        self.fallback = fallback or RuleBasedPlanner()

    def select_action(
        self,
        *,
        state_summary: StateSummary,
        metrics: ReflectionMetrics,
        candidates: list[CandidateAction],
    ) -> AgentAction:
        """Ask an LLM to select one candidate action; fallback on any failure."""
        if not candidates:
            raise RuntimeError("No legal planner candidate is available.")
        try:
            selected = self._select_candidate_with_llm(
                state_summary=state_summary,
                metrics=metrics,
                candidates=candidates,
            )
            return _action_from_candidate(
                selected,
                selected.rationale or "LLM selected this legal candidate action.",
            )
        except Exception as exc:
            fallback_action = self.fallback.select_action(
                state_summary=state_summary,
                metrics=metrics,
                candidates=candidates,
            )
            return AgentAction(
                tool_name=fallback_action.tool_name,
                rationale=f"LLM planner unavailable or invalid; fallback used. {fallback_action.rationale} ({exc})",
                search_query=fallback_action.search_query,
                browse_query=fallback_action.browse_query,
                browse_mode=fallback_action.browse_mode,
                browse_top_k=fallback_action.browse_top_k,
                browse_query_visual=fallback_action.browse_query_visual,
                region_id=fallback_action.region_id,
                inspection_strategy=fallback_action.inspection_strategy,
                action_id=fallback_action.action_id,
                expected_evidence=fallback_action.expected_evidence,
                target_evidence_family=fallback_action.target_evidence_family,
                finish_payload=fallback_action.finish_payload,
            )

    def _select_candidate_with_llm(
        self,
        *,
        state_summary: StateSummary,
        metrics: ReflectionMetrics,
        candidates: list[CandidateAction],
    ) -> CandidateAction:
        """Call an OpenAI-compatible planner endpoint and return a candidate."""
        from openai import OpenAI

        api_key = self.api_key or _resolve_planner_api_key()
        client = OpenAI(api_key=api_key, base_url=self.base_url, timeout=self.timeout)
        payload = {
            "state_summary": asdict(state_summary),
            "reflection_metrics": asdict(metrics),
            "candidate_actions": [asdict(candidate) for candidate in candidates],
            "instruction": (
                "You are running a ReAct loop over a prebuilt pathology WSI database. Select exactly one "
                "action_id from candidate_actions. The action space is: slide_level_browse, region_search, "
                "patch_inspect, and (when offered) the terminal 'finish' action. You are the sole diagnostic "
                "decision-maker: choose finish only when the collected tool observation history already supports "
                "an answer and further calls would not change it. For a patch_inspect action you MAY provide a "
                "free-form 'sub_query' string: "
                "the exact open visual sub-question you want answered from that region's crops/patches "
                "(e.g. 'Do these patches show keratin pearls or intercellular bridges?'). For a "
                "slide_level_browse action you SHOULD provide a concise 'browse_query', choose browse_mode from "
                "semantic, spatial_coverage, or hybrid, and choose browse_top_k from 1 through 32. Use semantic "
                "for focused concepts, spatial_coverage for extent/heterogeneity, and hybrid when both matter. "
                "A browse candidate tagged query_visual builds a refreshed low/intermediate-magnification visual "
                "package from the Stage 1 thumbnail plus query-relevant candidate-bank/primary ROI pointers. "
                "Choose it when static global text may have omitted query-specific architecture or distribution; "
                "choose PatchInspect when cellular detail or local verification is required. For finish, return a "
                "finish_payload with answer, answer_text, confidence "
                "(low/moderate/high), supporting_region_ids, supporting_unit_ids, evidence_summary, "
                "unresolved_evidence, and human_review_recommended. Every referenced region/unit must appear in "
                "the observation history. When option_conflict is true, confidence must be low and "
                "human_review_recommended must be true. Do not invent ROI IDs or tool names. Return JSON only: "
                "{\"selected_action_id\": \"...\", \"browse_query\": \"...\", "
                "\"browse_mode\": \"hybrid\", \"browse_top_k\": 8, \"sub_query\": \"...\", "
                "\"finish_payload\": {\"answer\": \"A\", \"answer_text\": \"...\", "
                "\"confidence\": \"moderate\", \"supporting_region_ids\": [], "
                "\"supporting_unit_ids\": [], \"evidence_summary\": \"...\", "
                "\"unresolved_evidence\": [], \"human_review_recommended\": false}, "
                "\"rationale\": \"...\", \"expected_evidence\": \"...\"}."
            ),
        }
        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a bounded pathology WSI database ReAct planner. You can only select one "
                        "action from the provided candidate list: slide_level_browse, region_search, "
                        "patch_inspect, or the terminal finish action when it is present. You cannot access "
                        "raw WSI data, invent regions/tools, or bypass the Evidence Bank. For patch_inspect "
                        "you may attach an open-ended visual sub_query to ask about the region's crops/patches. "
                        "For slide_level_browse you choose a question-conditioned query, browse mode, and top_k; "
                        "some candidates additionally offer a refreshed visual package built from candidate-bank "
                        "ROI pointers. A finish action is your final decision over the same "
                        "tool history; no later model will reinterpret images or choose different crops."
                    ),
                },
                {"role": "user", "content": json.dumps(payload, ensure_ascii=True, indent=2)},
            ],
            temperature=self.temperature,
        )
        content = response.choices[0].message.content
        if not content:
            raise RuntimeError("empty LLM planner response")
        decision = _extract_json_object(str(content))
        action_id = str(decision.get("selected_action_id") or decision.get("selected_action") or "")
        selected = next((candidate for candidate in candidates if candidate.action_id == action_id), None)
        if selected is None:
            raise ValueError(f"LLM selected action outside candidate set: {action_id}")
        arguments = dict(selected.arguments)
        if selected.tool_name == "patch_inspect":
            llm_sub_query = str(decision.get("sub_query") or "").strip()
            if llm_sub_query:
                arguments["sub_query"] = llm_sub_query
        elif selected.tool_name == "slide_level_browse":
            browse_query = str(decision.get("browse_query") or arguments.get("query") or "").strip()
            browse_mode = str(decision.get("browse_mode") or arguments.get("mode") or "hybrid").strip()
            browse_top_k = int(decision.get("browse_top_k") or arguments.get("top_k") or 8)
            if browse_query:
                arguments["query"] = browse_query
            if browse_mode in {"semantic", "spatial_coverage", "hybrid"}:
                arguments["mode"] = browse_mode
            arguments["top_k"] = max(1, min(32, browse_top_k))
        elif selected.tool_name == "finish":
            payload_value = decision.get("finish_payload")
            if not isinstance(payload_value, dict):
                raise ValueError("finish action requires a JSON finish_payload object")
            arguments["finish_payload"] = _normalize_finish_payload(payload_value)
        return CandidateAction(
            action_id=selected.action_id,
            tool_name=selected.tool_name,
            arguments=arguments,
            rationale=str(decision.get("rationale") or selected.rationale),
            expected_evidence=str(decision.get("expected_evidence") or selected.expected_evidence),
            tags=selected.tags,
            target_evidence_family=selected.target_evidence_family,
        )

    def answer_from_evidence(
        self,
        *,
        query: str,
        evidence_text: str,
        answer_mode: str,
        allowed_answers: list[str],
    ) -> dict[str, Any]:
        """Force a terminal answer from accumulated evidence (DVD ``M.answer(H)``).

        This is used when the step budget is exhausted without a self-initiated finish. The
        same Orchestrator LLM reasons over the already-collected textual evidence only; it does
        not receive images or call any tool. Returns a normalized finish payload. Raises on any
        transport/parse failure so the caller can fall back to deterministic aggregation.
        """
        from openai import OpenAI

        if answer_mode == "letter":
            answer_instruction = (
                "Return 'answer' as exactly one uppercase option letter chosen from allowed_answers, "
                "and set 'answer_text' to a short justification phrase."
            )
        else:
            if answer_mode == "report":
                answer_instruction = (
                    "Set 'answer_text' and 'answer' to the same 2-5 sentence report. "
                    "First describe the main supported H&E morphology, then state the most likely "
                    "diagnosis. Preserve uncertainty and do not invent unsupported findings."
                )
            else:
                answer_instruction = (
                    "Set 'answer_text' to a concise answer phrase and set 'answer' to the same phrase."
                )
        api_key = self.api_key or _resolve_planner_api_key()
        client = OpenAI(api_key=api_key, base_url=self.base_url, timeout=self.timeout)
        payload = {
            "user_query": query,
            "answer_mode": answer_mode,
            "allowed_answers": allowed_answers,
            "accumulated_evidence": evidence_text,
            "instruction": (
                "The Stage 2 step budget is exhausted and you did not call finish. Give your final "
                "diagnostic answer now using ONLY the accumulated tool observation evidence above. "
                "Do not request more tools, do not invent ROI IDs, and do not assume any image you "
                "have not already inspected. " + answer_instruction + " Every supporting_region_id "
                "and supporting_unit_id must appear in the accumulated evidence. If the structured "
                "option evidence is conflicting or insufficient, set confidence to 'low' and "
                "human_review_recommended to true. Return JSON only: {\"answer\": \"...\", "
                "\"answer_text\": \"...\", \"confidence\": \"low|moderate|high\", "
                "\"supporting_region_ids\": [], \"supporting_unit_ids\": [], "
                "\"evidence_summary\": \"...\", \"unresolved_evidence\": [], "
                "\"human_review_recommended\": false}."
            ),
        }
        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are the orchestrator of a bounded pathology WSI database ReAct loop. "
                        "The action budget is spent; you can no longer access raw WSI data, call "
                        "tools, or reinterpret images. Reason only over the accumulated textual "
                        "evidence and emit one final answer. No later model will reinterpret images "
                        "or choose crops."
                    ),
                },
                {"role": "user", "content": json.dumps(payload, ensure_ascii=True, indent=2)},
            ],
            temperature=self.temperature,
        )
        content = response.choices[0].message.content
        if not content:
            raise RuntimeError("empty forced-answer LLM response")
        normalized = _normalize_finish_payload(_extract_json_object(str(content)))
        if answer_mode in {"phrase", "report"} and not normalized["answer"]:
            normalized["answer"] = normalized["answer_text"]
        return normalized


class ActionValidator:
    """Deterministic safety gate for bounded planner outputs."""

    def validate(
        self,
        *,
        action: AgentAction,
        candidates: list[CandidateAction],
        state: AgentState,
        context: Stage2ToolContext,
        metrics: ReflectionMetrics,
        step: int,
        max_steps: int,
    ) -> tuple[bool, str]:
        """Return whether the selected action is legal and safe."""
        candidate = _candidate_for_action(action, candidates)
        if candidate is None:
            return False, "selected action is not in the candidate set"
        if step > max_steps:
            return False, "step budget exceeded"
        if (
            action.tool_name == "finish"
            and not metrics.coverage_complete
            and not _has_sufficient_query_visual(state)
        ):
            return False, (
                "finish requires complete local ROI coverage or an explicitly sufficient "
                "query-specific refreshed global visual observation "
                f"(local={metrics.distinct_target_rois}/{metrics.required_target_rois})"
            )
        if action.tool_name == "finish":
            payload = action.finish_payload
            if not payload:
                return False, "finish requires a structured finish_payload"
            answer = str(payload.get("answer") or "").strip()
            if not answer:
                return False, "finish_payload.answer must be non-empty"
            allowed_answers = [
                str(item)
                for item in (candidate.arguments.get("allowed_answers", []) if candidate else [])
            ]
            if allowed_answers and answer not in allowed_answers:
                return False, f"finish answer must be one of: {allowed_answers}"
            confidence = str(payload.get("confidence") or "")
            if confidence not in {"low", "moderate", "high"}:
                return False, "finish confidence must be low, moderate, or high"
            supporting_regions = {
                str(item)
                for item in payload.get("supporting_region_ids", [])
            }
            supporting_units = {
                str(item)
                for item in payload.get("supporting_unit_ids", [])
            }
            known_regions = {
                hit.region_id
                for hits in state.search_results.values()
                for hit in hits
            }
            known_regions.update(
                inspection.region_id
                for inspection in state.inspections.values()
            )
            for result in state.browse_results.values():
                known_regions.update(result.representative_region_ids)
                known_regions.update(result.suggested_roi_ids)
            if state.browse_result is not None:
                known_regions.update(state.browse_result.representative_region_ids)
                known_regions.update(state.browse_result.suggested_roi_ids)
            if supporting_regions - known_regions:
                return False, "finish references region IDs absent from tool observations"
            known_units = {
                unit_id
                for inspection in state.inspections.values()
                for unit_id in inspection.inspected_unit_ids
            }
            if supporting_units - known_units:
                return False, "finish references unit IDs that were not inspected"
            if metrics.required_target_rois > 0 and not supporting_regions:
                return False, "local finish must cite at least one supporting region"
            if metrics.option_conflict and (
                confidence != "low"
                or not bool(payload.get("human_review_recommended"))
            ):
                return False, "conflicting option evidence requires low confidence and human review"
        if action.tool_name == "slide_level_browse":
            if not action.browse_query.strip():
                return False, "slide_level_browse requires a non-empty query"
            if action.browse_mode not in {"semantic", "spatial_coverage", "hybrid"}:
                return False, f"unsupported browse mode: {action.browse_mode}"
            if not 1 <= action.browse_top_k <= 32:
                return False, "slide_level_browse top_k must be between 1 and 32"
            if _browse_state_key(
                action.browse_query,
                action.browse_mode,
                action.browse_top_k,
                action.browse_query_visual,
            ) in state.browse_results:
                return False, "the same query-conditioned browse was already executed"
        if action.tool_name == "region_search" and not action.search_query:
            return False, "region_search requires a non-empty query"
        if action.tool_name == "patch_inspect":
            if not action.region_id:
                return False, "patch_inspect requires region_id"
            if not _roi_exists(context.database, action.region_id):
                return False, f"region_id does not exist in database: {action.region_id}"
            if _inspection_attempt_key(action) in state.inspections:
                return False, f"region_id was already inspected: {action.region_id}"
        return True, "accepted"


class AgenticSearchRunner:
    """Dynamic observe-reason-act loop using Browse, Search, and Inspect tools."""

    def __init__(
        self,
        *,
        browse_tool: SlideLevelBrowseTool | None = None,
        search_tool: RegionSearchTool | None = None,
        inspect_tool: PatchInspectTool | None = None,
        planner: Planner | None = None,
        fallback_planner: Planner | None = None,
        candidate_generator: CandidateActionGenerator | None = None,
        validator: ActionValidator | None = None,
        app_config: AppConfig | None = None,
    ) -> None:
        self.browse_tool = browse_tool or SlideLevelBrowseTool()
        self.search_tool = search_tool or RegionSearchTool()
        self.inspect_tool = inspect_tool or PatchInspectTool()
        self.fallback_planner = fallback_planner or RuleBasedPlanner()
        self.planner = planner or self.fallback_planner
        self.candidate_generator = candidate_generator or CandidateActionGenerator()
        self.validator = validator or ActionValidator()
        self.app_config = app_config
        # Only the LLM-guided planner drives a real ReAct loop with a FINISH action;
        # rule-only termination stays under deterministic controller policy.
        self.answer_action_enabled = isinstance(self.planner, LLMGuidedPlanner)

    @classmethod
    def from_config(cls, config: AppConfig) -> "AgenticSearchRunner":
        """Create a runner with the configured bounded planner."""
        fallback = RuleBasedPlanner()
        planner: Planner = fallback
        query_generator: SearchQueryGenerator = RuleBasedSearchQueryGenerator()
        if config.stage2.planner_mode == "llm_guided":
            planner = LLMGuidedPlanner(
                model=config.stage2.planner_model,
                base_url=config.stage2.planner_base_url,
                api_key=config.stage2.planner_api_key,
                temperature=config.stage2.planner_temperature,
                timeout=config.stage2.planner_timeout,
                fallback=fallback,
            )
            query_generator = LLMSearchQueryGenerator(
                model=config.stage2.planner_model,
                base_url=config.stage2.planner_base_url,
                api_key=config.stage2.planner_api_key,
                temperature=config.stage2.planner_temperature,
                timeout=config.stage2.planner_timeout,
            )
        return cls(
            planner=planner,
            fallback_planner=fallback,
            candidate_generator=CandidateActionGenerator(query_generator=query_generator),
            app_config=config,
        )

    def run(
        self,
        *,
        database: WSIStaticDatabase,
        query: str,
        output_dir: str | Path,
        source_database_path: str | None = None,
        query_mode: str = "",
        top_k_regions: int = 3,
        inspection_units_per_region: int = 3,
        optional_vlm_on_inspect: bool = False,
        max_agent_steps: int = 6,
        max_diagnostic_passes: int = 2,
        max_steps_per_pass: int = 3,
    ) -> AgentRunResult:
        """Run one query-time multi-pass dynamic diagnostic search."""
        run_dir = Path(output_dir) / "agent_runs" / f"run_{uuid4().hex[:8]}"
        run_dir.mkdir(parents=True, exist_ok=True)
        context = Stage2ToolContext(
            database=database,
            app_config=self.app_config,
            inspection_image_dir=str(run_dir / "patch_inspect_vlm_inputs"),
        )
        bank = DynamicEvidenceBank(
            case_id=database.case_id,
            slide_id=database.slide_id,
            query=query,
            source_database_path=source_database_path,
        )
        state = AgentState()
        global_step = 0
        terminal = False

        for pass_id in range(1, max_diagnostic_passes + 1):
            if global_step >= max_agent_steps:
                state.human_review_reason = "Global Stage 2 step budget was exhausted before another pass could start."
                state.termination_reason = "budget_exhausted"
                break
            pass_objective = _pass_objective(query=query, state=state, pass_id=pass_id)
            pass_start_step = global_step + 1
            pass_trace_start = len(state.trace)
            terminal_action = ""

            for pass_step in range(1, max_steps_per_pass + 1):
                if global_step >= max_agent_steps:
                    terminal_action = "budget_exhausted"
                    break
                global_step += 1
                decision = self._decide_next_action(
                    query=query,
                    state=state,
                    context=context,
                    step=global_step,
                    max_steps=max_agent_steps,
                    remaining_pass_step_budget=max_steps_per_pass - pass_step + 1,
                    pass_id=pass_id,
                    pass_objective=pass_objective,
                )
                if isinstance(decision, TerminationDecision):
                    state.termination_reason = decision.status
                    state.last_evidence_sufficient = decision.reflection_metrics.evidence_sufficient
                    if decision.status == "human_review":
                        state.human_review_reason = decision.reason
                    state.trace.append(
                        {
                            "pass_id": pass_id,
                            "pass_objective": pass_objective,
                            "pass_step": pass_step,
                            "step": global_step,
                            "action": decision.status,
                            "source": decision.source,
                            "rationale": decision.reason,
                            "reflection_metrics": asdict(decision.reflection_metrics),
                            "candidate_actions": [asdict(candidate) for candidate in decision.candidate_actions],
                        }
                    )
                    terminal_action = decision.status
                    terminal = True
                    break

                action = decision.selected_action
                bank.add_planner_trace(
                    _planner_decision_to_dict(
                        decision,
                        step=global_step,
                        pass_id=pass_id,
                        pass_objective=pass_objective,
                    )
                )

                if action.tool_name == "finish":
                    state.finish_payload = dict(action.finish_payload)
                    state.termination_reason = "planner_finish"
                    state.last_evidence_sufficient = decision.reflection_metrics.evidence_sufficient
                    state.trace.append(
                        {
                            "pass_id": pass_id,
                            "pass_objective": pass_objective,
                            "pass_step": pass_step,
                            "step": global_step,
                            "action": "finish",
                            "source": "react_planner",
                            "planner": decision.planner_name,
                            "rationale": action.rationale,
                            "observation": "Orchestrator finished from the collected tool observation history.",
                            "finish_payload": state.finish_payload,
                            "reflection_metrics": asdict(decision.reflection_metrics),
                        }
                    )
                    terminal_action = "stop"
                    terminal = True
                    break

                if action.tool_name == "slide_level_browse":
                    browse_result = self.browse_tool.run(
                        context,
                        query=action.browse_query or query,
                        mode=action.browse_mode,
                        top_k=action.browse_top_k,
                        query_visual=action.browse_query_visual,
                    )
                    state.browse_result = browse_result
                    state.browse_results[
                        _browse_state_key(
                            browse_result.query,
                            browse_result.mode,
                            browse_result.top_k,
                            browse_result.query_visual_called,
                        )
                    ] = browse_result
                    finding = (
                        browse_result.query_related_observation
                        or browse_result.global_slide_summary
                    )
                    state.trace.append(
                        {
                            "pass_id": pass_id,
                            "pass_objective": pass_objective,
                            "pass_step": pass_step,
                            "step": global_step,
                            "action": action.tool_name,
                            "rationale": action.rationale,
                            "planner": decision.planner_name,
                            "input": {
                                "query": browse_result.query,
                                "mode": browse_result.mode,
                                "top_k": browse_result.top_k,
                                "query_visual": browse_result.query_visual_called,
                            },
                            "observation": finding,
                        }
                    )
                    bank.add_item(
                        DynamicEvidenceItem(
                            evidence_id=f"E{global_step:03d}_browse",
                            tool_name="slide_level_browse",
                            pass_id=pass_id,
                            pass_objective=pass_objective,
                            agent_step=global_step,
                            query=browse_result.query,
                            finding=finding,
                            observation=finding,
                            rationale=action.rationale,
                            confidence=0.78,
                            linked_static_ids=[database.slide_registry.slide_id, *browse_result.suggested_roi_ids],
                            payload=browse_result.model_dump(mode="json"),
                        )
                    )
                    continue

                if action.tool_name == "region_search":
                    search_query = action.search_query or query
                    hits = self.search_tool.run(
                        context,
                        query=search_query,
                        top_k=top_k_regions,
                        target_evidence_family=action.target_evidence_family or None,
                    )
                    state.search_results[search_query] = hits
                    state.search_roles[search_query] = _search_role_from_action(action)
                    finding = _search_finding(search_query, hits)
                    state.trace.append(
                        {
                            "pass_id": pass_id,
                            "pass_objective": pass_objective,
                            "pass_step": pass_step,
                            "step": global_step,
                            "action": action.tool_name,
                            "rationale": action.rationale,
                            "planner": decision.planner_name,
                            "input": {
                                "query": search_query,
                                "role": state.search_roles[search_query],
                                "target_evidence_family": action.target_evidence_family or None,
                            },
                            "observation": finding,
                        }
                    )
                    bank.add_item(
                        DynamicEvidenceItem(
                            evidence_id=f"E{global_step:03d}_region_search",
                            tool_name="region_search",
                            pass_id=pass_id,
                            pass_objective=pass_objective,
                            agent_step=global_step,
                            query=search_query,
                            finding=finding,
                            observation=finding,
                            rationale=action.rationale,
                            confidence=_search_confidence(hits),
                            evidence_type=_search_evidence_type(hits),
                            evidence_tags=_search_evidence_tags(hits),
                            linked_static_ids=[hit.region_id for hit in hits],
                            retrieval_metadata={
                                "target_evidence_family": action.target_evidence_family or None,
                                "hits": [
                                    {
                                        "region_id": hit.region_id,
                                        "selection_source": hit.selection_source,
                                        "matched_morphology_concept": hit.matched_morphology_concept,
                                        "morphology_score": hit.morphology_score,
                                        "morphology_bonus": hit.morphology_bonus,
                                        "base_search_score": hit.base_search_score,
                                        "final_search_score": hit.final_search_score,
                                        "rank": hit.rank,
                                    }
                                    for hit in hits
                                ],
                            },
                            payload={
                                "search_query": search_query,
                                "hits": [hit.model_dump(mode="json") for hit in hits],
                            },
                        )
                    )
                    continue

                if action.tool_name == "patch_inspect":
                    attempt_key = _inspection_attempt_key(action)
                    inspection = self.inspect_tool.run(
                        context,
                        action.region_id,
                        query=query,
                        sub_query=action.sub_query,
                        max_units=inspection_units_per_region,
                        optional_vlm_on_inspect=optional_vlm_on_inspect,
                        inspection_strategy=action.inspection_strategy,
                    )
                    state.inspections[attempt_key] = inspection
                    finding = _inspection_finding(inspection)
                    state.trace.append(
                        {
                            "pass_id": pass_id,
                            "pass_objective": pass_objective,
                            "pass_step": pass_step,
                            "step": global_step,
                            "action": action.tool_name,
                            "rationale": action.rationale,
                            "planner": decision.planner_name,
                            "input": {
                                "region_id": action.region_id,
                                "inspection_strategy": action.inspection_strategy or "initial",
                                "attempt_key": attempt_key,
                            },
                            "observation": finding,
                        }
                    )
                    bank.add_item(
                        DynamicEvidenceItem(
                            evidence_id=f"E{global_step:03d}_patch_inspect_{_safe_action_id(attempt_key)}",
                            tool_name="patch_inspect",
                            pass_id=pass_id,
                            pass_objective=pass_objective,
                            agent_step=global_step,
                            query=query,
                            finding=finding,
                            observation=finding,
                            rationale=action.rationale,
                            confidence=inspection.confidence,
                            evidence_type=_inspection_evidence_type(inspection),
                            evidence_tags=_inspection_evidence_tags(inspection),
                            linked_static_ids=[action.region_id, *inspection.inspected_unit_ids],
                            confirmed_visual_evidence=(
                                {
                                    "source": "patch_inspect",
                                    "region_id": inspection.region_id,
                                    "inspected_unit_ids": inspection.inspected_unit_ids,
                                    "architecture_findings": inspection.architecture_findings,
                                    "fine_morphology_findings": inspection.fine_morphology_findings,
                                    "supporting_claims": inspection.supporting_claims,
                                    "contradicting_claims": inspection.contradicting_claims,
                                    "confidence": inspection.confidence,
                                }
                                if inspection.verification_status in {"verified", "contradicted"}
                                else {}
                            ),
                            payload=inspection.model_dump(mode="json"),
                        )
                    )

            pass_summary = _diagnostic_pass_summary(
                query=query,
                state=state,
                database=database,
                pass_id=pass_id,
                pass_objective=pass_objective,
                start_step=pass_start_step,
                end_step=global_step,
                actions=state.trace[pass_trace_start:],
                terminal_action=terminal_action,
                max_passes=max_diagnostic_passes,
                max_steps=max_agent_steps,
                app_config=self.app_config,
            )
            state.pass_summaries.append(pass_summary)
            bank.add_diagnostic_pass(asdict(pass_summary))
            state.last_evidence_sufficient = pass_summary.reflection_metrics.evidence_sufficient
            if pass_summary.status in {"stop", "human_review", "budget_exhausted"}:
                state.termination_reason = state.termination_reason or pass_summary.status
            if pass_summary.status == "human_review":
                state.human_review_reason = pass_summary.next_pass_reason
            if terminal or pass_summary.status in {"stop", "human_review", "budget_exhausted"}:
                break

        answer = self._final_answer(query=query, state=state, query_mode=query_mode)
        evidence_bank_path = bank.save_json(run_dir / "evidence_bank.json")
        answer_path = write_json(answer, run_dir / "answer.json")
        return AgentRunResult(
            evidence_bank=bank,
            answer=answer,
            evidence_bank_path=evidence_bank_path,
            answer_path=answer_path,
        )

    def _decide_next_action(
        self,
        *,
        query: str,
        state: AgentState,
        context: Stage2ToolContext,
        step: int,
        max_steps: int,
        remaining_pass_step_budget: int,
        pass_id: int,
        pass_objective: str,
    ) -> PlannerDecision | TerminationDecision:
        """Bounded decision: terminate by policy or select one database tool action."""
        summary = _state_summary(
            query=query,
            state=state,
            database=context.database,
            max_steps=max_steps,
            step=step,
            remaining_pass_step_budget=remaining_pass_step_budget,
            pass_id=pass_id,
            pass_objective=pass_objective,
        )
        metrics = _reflection_metrics(
            query=query,
            state=state,
            database=context.database,
            remaining_step_budget=summary.remaining_step_budget,
            app_config=self.app_config,
        )
        candidates = self.candidate_generator.generate(
            query=query,
            state=state,
            context=context,
            metrics=metrics,
            step=step,
            max_steps=max_steps,
            answer_action_enabled=self.answer_action_enabled,
        )
        terminal = _termination_decision_from_policy(
            summary=summary,
            metrics=metrics,
            candidates=candidates,
            answer_action_enabled=self.answer_action_enabled,
        )
        if terminal is not None:
            return terminal

        selected = self.planner.select_action(
            state_summary=summary,
            metrics=metrics,
            candidates=candidates,
        )
        is_valid, message = self.validator.validate(
            action=selected,
            candidates=candidates,
            state=state,
            context=context,
            metrics=metrics,
            step=step,
            max_steps=max_steps,
        )
        if is_valid:
            return PlannerDecision(
                selected_action=selected,
                planner_name=self.planner.name,
                state_summary=summary,
                reflection_metrics=metrics,
                candidate_actions=candidates,
                validator_status="accepted",
                validator_message=message,
                fallback_used=False,
            )

        fallback = self.fallback_planner.select_action(
            state_summary=summary,
            metrics=metrics,
            candidates=candidates,
        )
        fallback_valid, fallback_message = self.validator.validate(
            action=fallback,
            candidates=candidates,
            state=state,
            context=context,
            metrics=metrics,
            step=step,
            max_steps=max_steps,
        )
        if not fallback_valid:
            return TerminationDecision(
                status="human_review",
                reason=f"No validated tool action remained after planner failure: {message}; {fallback_message}",
                state_summary=summary,
                reflection_metrics=metrics,
                candidate_actions=candidates,
            )
        return PlannerDecision(
            selected_action=fallback,
            planner_name=self.fallback_planner.name,
            state_summary=summary,
            reflection_metrics=metrics,
            candidate_actions=candidates,
            validator_status="fallback",
            validator_message=f"{message}; fallback: {fallback_message}",
            fallback_used=True,
        )

    def _final_answer(self, *, query: str, state: AgentState, query_mode: str = "") -> dict:
        """Validate and serialize the Orchestrator decision without re-diagnosis."""
        answer_mode = self._answer_contract_mode(query, query_mode)
        if state.finish_payload is not None:
            result = self._format_finish_answer(
                query=query,
                state=state,
                query_mode=query_mode,
            )
        else:
            forced_payload = self._forced_orchestrator_answer(
                query=query,
                state=state,
                query_mode=query_mode,
            )
            if forced_payload is not None:
                state.finish_payload = forced_payload
                result = self._format_finish_answer(
                    query=query,
                    state=state,
                    query_mode=query_mode,
                    answer_head="orchestrator_forced_finish",
                )
            else:
                result = self._deterministic_finish_fallback(
                    query=query,
                    state=state,
                    query_mode=query_mode,
                )
        result.setdefault("answer_mode", answer_mode)
        latest_metrics = (
            state.pass_summaries[-1].reflection_metrics
            if state.pass_summaries
            else None
        )
        evidence_sufficient = (
            latest_metrics.evidence_sufficient
            if latest_metrics is not None
            else state.last_evidence_sufficient
        )
        final_aggregation = _aggregate_roi_evidence(
            list(state.inspections.values()),
            region_bboxes=_region_bboxes_for_state(state),
            dominant_pattern=_is_dominant_pattern_query(query),
            **_option_aggregation_kwargs(self.app_config),
        )
        if final_aggregation["conflict"]:
            evidence_sufficient = False
        result.setdefault("answer_head_roi_aggregation", final_aggregation)
        result["option_scores"] = final_aggregation["option_scores"]
        result["option_conflict"] = final_aggregation["conflict"]
        result["option_conflict_details"] = final_aggregation["conflict_details"]
        result["termination_reason"] = (
            state.termination_reason
            or (state.pass_summaries[-1].status if state.pass_summaries else "completed")
        )
        result["evidence_sufficient"] = evidence_sufficient
        result["unresolved_evidence_targets"] = (
            list(latest_metrics.unresolved_evidence_targets)
            if latest_metrics is not None
            else []
        )
        finish_payload = (
            _normalize_finish_payload(state.finish_payload)
            if state.finish_payload is not None
            else None
        )
        result["answer_confidence"] = (
            finish_payload["confidence"]
            if finish_payload is not None
            else "low" if not evidence_sufficient else "moderate"
        )
        result["human_review_required"] = bool(
            (finish_payload or {}).get("human_review_recommended")
            or (
                final_aggregation["conflict"]
                and result["termination_reason"] in {"human_review", "budget_exhausted"}
            )
        )
        if result["human_review_required"] and not result.get("human_review_reason"):
            result["human_review_reason"] = (
                "Structured option evidence remains conflicting after the available search budget."
            )
        result["budget_state"] = {
            "termination_reason": result["termination_reason"],
            "diagnostic_passes_used": len(state.pass_summaries),
            "budget_exhausted": result["termination_reason"] == "budget_exhausted",
        }
        return result

    def _format_finish_answer(
        self,
        *,
        query: str,
        state: AgentState,
        query_mode: str,
        answer_head: str = "orchestrator_finish",
    ) -> dict[str, Any]:
        """Format an already-made Orchestrator finish decision."""
        payload = _normalize_finish_payload(state.finish_payload or {})
        forced = answer_head == "orchestrator_forced_finish"
        database_boundary = (
            "Stage 2 Orchestrator answered from the complete tool observation history after the "
            "step budget was exhausted without a self-initiated finish; it did not view new images "
            "or invoke a second diagnostic model."
            if forced
            else (
                "Stage 2 Orchestrator made the final decision from the complete tool "
                "observation history; final serialization did not reselect crops or "
                "invoke a second diagnostic model."
            )
        )
        return {
            "query": query,
            "answer": payload["answer"],
            "answer_text": payload["answer_text"],
            "answer_head": answer_head,
            "answer_head_mode": self._answer_mode_from_query(query, query_mode),
            "answer_head_raw": payload["answer"],
            "answer_head_num_crops": 0,
            "answer_head_crop_labels": [],
            "answer_head_crop_regions": [],
            "answer_head_evidence": payload["evidence_summary"],
            "supporting_regions": payload["supporting_region_ids"],
            "inspected_units": payload["supporting_unit_ids"],
            "tool_trace": state.trace,
            "diagnostic_passes": [asdict(summary) for summary in state.pass_summaries],
            "evidence_sufficiency": answer_head,
            "human_review_reason": (
                "; ".join(payload["unresolved_evidence"])
                if payload["human_review_recommended"]
                else ""
            ),
            "finish_payload": payload,
            "database_boundary": database_boundary,
        }

    def _deterministic_finish_fallback(
        self,
        *,
        query: str,
        state: AgentState,
        query_mode: str,
    ) -> dict[str, Any]:
        """Answer without a second model when the loop ends before finish."""
        if self._answer_mode_from_query(query, query_mode) != "letter":
            result = self._compose_answer(query=query, state=state)
            result["answer_head"] = "missing_finish_deterministic_fallback"
            return result
        aggregation = _aggregate_roi_evidence(
            list(state.inspections.values()),
            region_bboxes=_region_bboxes_for_state(state),
            dominant_pattern=_is_dominant_pattern_query(query),
            **_option_aggregation_kwargs(self.app_config),
        )
        top_option = str(aggregation.get("top_option") or "")
        allowed = _question_option_letters(query)
        if not top_option or (allowed and top_option not in allowed):
            result = self._compose_answer(query=query, state=state)
            result["answer_head"] = "missing_finish_deterministic_fallback"
            return result
        option = aggregation["option_scores"].get(top_option, {})
        supporting_regions = list(option.get("supporting_roi_ids", []))
        supporting_units = _dedupe(
            unit_id
            for inspection in state.inspections.values()
            if inspection.region_id in supporting_regions
            for unit_id in inspection.inspected_unit_ids
        )
        return {
            "query": query,
            "answer": top_option,
            "answer_text": "",
            "answer_head": "missing_finish_deterministic_fallback",
            "answer_head_mode": "letter",
            "answer_head_raw": top_option,
            "answer_head_num_crops": 0,
            "answer_head_crop_labels": [],
            "answer_head_crop_regions": [],
            "answer_head_evidence": (
                "No Orchestrator finish payload was available; selected the deterministic "
                f"top option {top_option} from the complete structured ROI aggregation."
            ),
            "supporting_regions": supporting_regions,
            "inspected_units": supporting_units,
            "tool_trace": state.trace,
            "diagnostic_passes": [asdict(summary) for summary in state.pass_summaries],
            "evidence_sufficiency": "deterministic_fallback",
            "human_review_reason": (
                "Structured option evidence remains conflicting."
                if aggregation["conflict"]
                else "The loop ended without an explicit Orchestrator finish decision."
            ),
            "database_boundary": (
                "Fallback used structured Evidence Bank aggregation only; no images were "
                "reselected and no second diagnostic model was called."
            ),
        }

    def _forced_orchestrator_answer(
        self,
        *,
        query: str,
        state: AgentState,
        query_mode: str,
    ) -> dict[str, Any] | None:
        """DVD-style M.answer(H): force the Orchestrator LLM to answer from accumulated evidence.

        Only runs in the real ReAct loop (LLM-guided planner). When the loop ends without a
        self-initiated finish, the same Orchestrator LLM is asked once more to emit its final
        answer over the accumulated textual tool-observation evidence. It does not view new
        images or invoke a second diagnostic model. Returns ``None`` (so the caller falls back
        to deterministic aggregation) when the planner is rule-based, no evidence exists, the
        call fails, or the answer violates the MCQ option contract.
        """
        if not isinstance(self.planner, LLMGuidedPlanner):
            return None
        answer_mode = self._answer_mode_from_query(query, query_mode)
        allowed_answers = _question_option_letters(query) if answer_mode == "letter" else []
        evidence_text = self._render_evidence_for_answer(
            query=query, state=state, query_mode=query_mode
        )
        if not evidence_text.strip():
            return None
        try:
            payload = self.planner.answer_from_evidence(
                query=query,
                evidence_text=evidence_text,
                answer_mode=answer_mode,
                allowed_answers=allowed_answers,
            )
        except Exception:
            return None
        answer = str(payload.get("answer") or "").strip()
        if answer_mode == "letter":
            answer = answer.upper()
            if not answer or (allowed_answers and answer not in allowed_answers):
                return None
            payload["answer"] = answer
        elif not answer and not str(payload.get("answer_text") or "").strip():
            return None
        return payload

    @staticmethod
    def _answer_contract_mode(query: str, query_mode: str) -> str:
        """Return the unified answer contract mode: close, phrase-open, or report-open."""
        return "close" if AgenticSearchRunner._answer_mode_from_query(query, query_mode) == "letter" else "open"

    @staticmethod
    def _answer_mode_from_query(query: str, query_mode: str) -> str:
        """Return "letter" for MCQ answering, else "phrase"."""
        if query_mode == "question":
            return "letter"
        if query_mode == "report":
            return "report"
        if query_mode in {"open", "focus"}:
            return "phrase"
        text = query.lower()
        if "options:" in text and "uppercase letter" in text:
            return "letter"
        return "phrase"

    def _render_evidence_for_answer(self, *, query: str, state: AgentState, query_mode: str = "") -> str:
        """Serialize browse, retrieval, and ROI-aggregated inspection evidence.

        Query-conditioned Browse observations are retained in every answer mode.
        The generic whole-slide summary remains excluded from close MCQ mode because it
        can be dominated by non-diagnostic tissue; the question-related Browse output
        instead exposes selected static captions, entities, and spatial coverage.
        """
        lines: list[str] = []
        close_mode = self._answer_mode_from_query(query, query_mode) == "letter"
        browse_results = list(state.browse_results.values())
        if not browse_results and state.browse_result is not None:
            browse_results = [state.browse_result]
        for browse_result in browse_results:
            observation = (
                browse_result.query_related_observation
                or ("" if close_mode else browse_result.global_slide_summary)
            ).strip()
            if observation:
                lines.append(
                    "Query-related global Browse observation "
                    f"(mode={browse_result.mode}, query={browse_result.query or query}): "
                    f"{observation}"
                )
        if (
            not close_mode
            and state.browse_result is not None
            and state.browse_result.global_slide_summary
            and state.browse_result.global_slide_summary
            not in {
                result.query_related_observation
                for result in browse_results
            }
        ):
            lines.append(f"Generic global slide context: {state.browse_result.global_slide_summary}")
        hits = [hit for results in state.search_results.values() for hit in results]
        target_hits = _query_relevant_hits(query=query, state=state, hits=hits)
        inspections = list(state.inspections.values())
        target_inspections = _query_relevant_inspections(
            query=query,
            inspections=inspections,
            target_hits=target_hits,
        )
        ranked_hits = sorted(target_hits, key=lambda hit: hit.score, reverse=True)
        for hit in ranked_hits[:5]:
            caption = (hit.caption or hit.matched_caption or "").strip()
            reason = (hit.retrieval_reason or "").strip()
            piece = f"Region {hit.region_id} ({hit.coordinate}): {caption}"
            if reason:
                piece += f" [retrieval cue: {reason}]"
            lines.append(piece)
        aggregation = _aggregate_roi_evidence(
            target_inspections,
            region_bboxes=_region_bboxes_for_state(state),
            dominant_pattern=_is_dominant_pattern_query(query),
            **_option_aggregation_kwargs(self.app_config),
        )
        if aggregation["roi_count"]:
            lines.append(
                "Cross-ROI evidence aggregation (each distinct ROI contributes at most once per theme): "
                f"{aggregation['roi_count']} ROI(s), polarity={aggregation['polarity_counts']}."
            )
            for theme in aggregation["consensus_themes"][:6]:
                lines.append(
                    f"Consensus theme: {theme['theme']} | support_rois={theme['supporting_roi_ids']} "
                    f"| contradict_rois={theme['contradicting_roi_ids']} | score={theme['score']:.3f}."
                )
            lines.append("ROI-level evidence summaries:")
            for roi in aggregation["roi_summaries"][:6]:
                lines.append(
                    f"- {roi['region_id']}: weight={roi['weight']:.3f}, "
                    f"visual_support={roi['visual_support']}, uncertainty={roi['uncertainty']}; "
                    f"supports={'; '.join(roi['supporting_evidence'][:3]) or 'none'}; "
                    f"contradicts={'; '.join(roi['contradicting_evidence'][:2]) or 'none'}; "
                    f"morphology={'; '.join(roi['morphology'][:2]) or 'none'}."
                )
            if aggregation["option_ranking"]:
                if aggregation["dominant_pattern"]:
                    lines.append(
                        "Dominant-pattern sampled-area aggregation (preferred for this question; "
                        "negative findings do not create area for competitors): "
                        + "; ".join(
                            f"{item['option']}={item['area_fraction']:.3f} "
                            f"(effective_area={item['effective_area']:.1f}, "
                            f"support_rois={item['supporting_roi_ids']})"
                            for item in aggregation["dominant_pattern_ranking"]
                        )
                    )
                lines.append(
                    "Option-level aggregate scores: "
                    + "; ".join(
                        f"{item['option']}={item['score']:.3f} "
                        f"(positive={item['positive_score']:.3f}, negative={item['negative_score']:.3f})"
                        for item in aggregation["option_ranking"]
                    )
                )
                lines.append(
                    f"Option conflict={aggregation['conflict']}; "
                    f"top={aggregation['top_option'] or 'none'}; "
                    f"second={aggregation['second_option'] or 'none'}; "
                    f"absolute_margin={aggregation['absolute_margin']:.3f}; "
                    f"relative_margin={aggregation['relative_margin']:.3f}."
                )
                for detail in aggregation["conflict_details"][:6]:
                    lines.append(f"Option conflict detail: {json.dumps(detail, ensure_ascii=True)}")
        return "\n".join(lines)

    def _answer_crop_selection(self, *, query: str, state: AgentState, max_crops: int, query_mode: str = "") -> list[dict[str, Any]]:
        """Select balanced architecture/detail images across up to three distinct ROIs."""
        if max_crops <= 0:
            return []
        hits = [hit for results in state.search_results.values() for hit in results]
        target_hits = _query_relevant_hits(query=query, state=state, hits=hits)
        inspections = list(state.inspections.values())
        if not inspections:
            return []
        relevant = _query_relevant_inspections(
            query=query,
            inspections=inspections,
            target_hits=target_hits,
        )
        aggregation = _aggregate_roi_evidence(
            relevant,
            region_bboxes=_region_bboxes_for_state(state),
            dominant_pattern=_is_dominant_pattern_query(query),
            **_option_aggregation_kwargs(self.app_config),
        )
        max_rois = min(4 if aggregation["conflict"] else 3, max_crops)
        selected_inspections = _select_conflict_balanced_answer_inspections(
            relevant,
            target_hits,
            aggregation=aggregation,
            max_rois=max_rois,
        )
        candidates = {
            inspection.region_id: _inspection_image_candidates(inspection)
            for inspection in selected_inspections
        }
        selection: list[dict[str, Any]] = []
        seen_paths: set[str] = set()

        def add_one(region_id: str, roles: set[str] | None) -> bool:
            for item in candidates.get(region_id, []):
                if item["path"] in seen_paths:
                    continue
                if roles is not None and item["role"] not in roles:
                    continue
                seen_paths.add(item["path"])
                selection.append(item)
                return True
            return False

        # First give every ROI one architecture view, then one fine-detail view.
        for roles in ({"architecture"}, {"fine_morphology", "cellular_detail"}):
            for inspection in selected_inspections:
                if len(selection) >= max_crops:
                    return selection
                add_one(inspection.region_id, roles)

        # Fill any remaining slots round-robin without allowing one ROI to monopolize them.
        while len(selection) < max_crops:
            added = False
            for inspection in selected_inspections:
                if len(selection) >= max_crops:
                    break
                added = add_one(inspection.region_id, None) or added
            if not added:
                break
        return selection

    def _answer_crop_paths(self, *, query: str, state: AgentState, max_crops: int) -> list[str]:
        """Backward-compatible path-only view of balanced crop selection."""
        return [item["path"] for item in self._answer_crop_selection(query=query, state=state, max_crops=max_crops)]

    def _llm_answer_head(self, *, query: str, state: AgentState, query_mode: str = "") -> dict:
        """Legacy helper retained for compatibility; finalization never calls it."""
        from lung_wsi_agent_v2.stage2.tools import _vlm_config_from_context
        from lung_wsi_agent_v2.vlm.describe import answer_vqa, growth_pattern_answer_max_tokens

        stage2_cfg = self.app_config.stage2  # answer_head=="llm" implies app_config present
        mode = self._answer_mode_from_query(query, query_mode)
        evidence_text = self._render_evidence_for_answer(query=query, state=state, query_mode=query_mode)
        crop_selection = self._answer_crop_selection(
            query=query, state=state, max_crops=stage2_cfg.answer_head_max_crops, query_mode=query_mode
        )
        crop_paths = [item["path"] for item in crop_selection]
        crop_labels = [item["label"] for item in crop_selection]
        context = Stage2ToolContext(database=None, app_config=self.app_config)  # type: ignore[arg-type]
        vlm_cfg = _vlm_config_from_context(context)
        if mode == "letter":
            max_tokens = stage2_cfg.answer_head_max_tokens_letter
        else:
            # Growth-pattern single/additional contracts use a very short query-specific budget.
            max_tokens = growth_pattern_answer_max_tokens(query, stage2_cfg.answer_head_max_tokens_phrase)
        raw = answer_vqa(
            query,
            evidence_text,
            crop_paths,
            vlm_cfg,
            mode=mode,
            image_labels=crop_labels,
            max_tokens=max_tokens,
        )
        answer_text = str(raw).strip()

        hits = [hit for results in state.search_results.values() for hit in results]
        target_hits = _query_relevant_hits(query=query, state=state, hits=hits)
        target_inspections = _query_relevant_inspections(
            query=query,
            inspections=list(state.inspections.values()),
            target_hits=target_hits,
        )
        supporting_regions = _dedupe(hit.region_id for hit in target_hits)
        inspected_units = _dedupe(
            unit_id
            for inspection in target_inspections
            for unit_id in inspection.inspected_unit_ids
        )
        review_reason = _final_human_review_reason(state)
        aggregation = _aggregate_roi_evidence(
            target_inspections,
            region_bboxes=_region_bboxes_for_state(state),
            dominant_pattern=_is_dominant_pattern_query(query),
            **_option_aggregation_kwargs(self.app_config),
        )
        return {
            "query": query,
            "answer": answer_text,
            "answer_head": "llm",
            "answer_head_mode": mode,
            "answer_head_raw": str(raw),
            "answer_head_num_crops": len(crop_paths),
            "answer_head_crop_labels": crop_labels,
            "answer_head_crop_regions": _dedupe(item["region_id"] for item in crop_selection),
            "answer_head_evidence": evidence_text,
            "answer_head_roi_aggregation": aggregation,
            "option_scores": aggregation["option_scores"],
            "option_conflict": aggregation["conflict"],
            "option_conflict_details": aggregation["conflict_details"],
            "supporting_regions": supporting_regions,
            "inspected_units": inspected_units,
            "tool_trace": state.trace,
            "diagnostic_passes": [asdict(summary) for summary in state.pass_summaries],
            "evidence_sufficiency": "llm_answer_head",
            "human_review_reason": review_reason,
            "database_boundary": (
                "Stage 2 dynamically selected tools over the prebuilt database; CONCH was treated "
                "as retrieval only. The final answer was produced by an LLM answer head over the "
                "collected morphology evidence and agent-selected H&E crops (visual morphology only)."
            ),
        }

    def _compose_answer(
        self,
        *,
        query: str,
        state: AgentState,
    ) -> dict:
        """Compose a compact agent answer from retrieved evidence."""
        hits = [hit for results in state.search_results.values() for hit in results]
        inspections = list(state.inspections.values())
        target_hits = _query_relevant_hits(query=query, state=state, hits=hits)
        target_inspections = _query_relevant_inspections(
            query=query,
            inspections=inspections,
            target_hits=target_hits,
        )
        supporting_regions = _dedupe(hit.region_id for hit in target_hits)
        inspected_units = _dedupe(
            unit_id
            for inspection in target_inspections
            for unit_id in inspection.inspected_unit_ids
        )
        if not hits and not target_inspections:
            review_reason = _final_human_review_reason(state)
            answer = (
                state.browse_result.global_slide_summary
                if state.browse_result is not None
                else "No matching indexed ROI was found in the Stage 1 database."
            )
            return {
                "query": query,
                "answer": answer,
                "supporting_regions": supporting_regions,
                "inspected_units": inspected_units,
                "tool_trace": state.trace,
                "diagnostic_passes": [asdict(summary) for summary in state.pass_summaries],
                "evidence_sufficiency": (
                    "human_review"
                    if review_reason
                    else "global-context-only" if state.browse_result else "no-region-hit"
                ),
                "human_review_reason": review_reason,
                "database_boundary": "Stage 2 dynamically selected tools over the prebuilt Stage 1 database.",
            }
        ranked_hits = sorted(target_hits, key=lambda hit: hit.score, reverse=True)
        best = ranked_hits[0] if ranked_hits else None
        review_reason = _final_human_review_reason(state)
        polarity_summary = _claim_polarity_summary(target_inspections)
        positive_consistency = _positive_cross_mag_consistency(target_inspections, target_hits)
        negative_consistency = _negative_cross_mag_consistency(target_inspections, target_hits)
        positive_sufficient = _has_sufficient_verified_evidence(
            state,
            query=query,
            inspections=target_inspections,
        )
        negative_sufficient = _has_sufficient_negative_evidence(
            state,
            query=query,
            inspections=target_inspections,
            target_hits=target_hits,
            negative_cross_mag_consistency=negative_consistency,
        )
        is_subtype_query = _is_subtype_differential_query(query)
        subtype_impression = _subtype_impression_from_inspections(
            query=query,
            inspections=target_inspections,
        )
        subtype_region_count = len({inspection.region_id for inspection in target_inspections})
        if is_subtype_query and subtype_impression is not None and subtype_region_count >= 3:
            evidence_sufficiency = "subtype-suggestive-limited"
        elif is_subtype_query and review_reason and target_inspections:
            evidence_sufficiency = "human_review_required"
        elif is_subtype_query and target_inspections:
            evidence_sufficiency = "differential-limited"
        elif review_reason:
            evidence_sufficiency = "human_review"
        elif positive_sufficient:
            evidence_sufficiency = "verified"
        elif negative_sufficient:
            evidence_sufficiency = "negative-verified-limited"
        else:
            evidence_sufficiency = "insufficient"
        conch_cues = [
            cue
            for hit in ranked_hits[:3]
            for cue in hit.conch_retrieval_cues[:1]
        ]
        alternative_note = (
            " Alternative searches were recorded in the tool trace but are not treated as direct evidence "
            "for the user claim."
            if len(target_hits) < len(hits)
            else ""
        )
        if evidence_sufficiency in {
            "subtype-suggestive-limited",
            "differential-limited",
            "human_review_required",
        }:
            subtype_report = _subtype_report_summary(
                query=query,
                state=state,
                inspections=target_inspections,
                subtype_impression=subtype_impression,
            )
            answer_text = _subtype_answer_text(
                evidence_sufficiency=evidence_sufficiency,
                subtype_report=subtype_report,
                review_reason=review_reason,
                alternative_note=alternative_note,
            )
            return {
                "query": query,
                "answer": answer_text,
                "supporting_regions": supporting_regions,
                "inspected_units": inspected_units,
                "tool_trace": state.trace,
                "diagnostic_passes": [asdict(summary) for summary in state.pass_summaries],
                "evidence_sufficiency": evidence_sufficiency,
                "claim_polarity": asdict(polarity_summary),
                "subtype_impression": subtype_impression,
                "subtype_decision_status": evidence_sufficiency,
                "most_likely_subtype": subtype_report["most_likely_subtype"],
                "confidence": subtype_report["confidence"],
                "differential": subtype_report["differential"],
                "supporting_morphology": subtype_report["supporting_morphology"],
                "contradicting_morphology": subtype_report["contradicting_morphology"],
                "remaining_uncertainty": subtype_report["remaining_uncertainty"],
                "focused_reinspection_performed": subtype_report["focused_reinspection_performed"],
                "subtype_evidence_matrix": subtype_report["subtype_evidence_matrix"],
                "human_review_reason": review_reason,
                "database_boundary": (
                    "Stage 2 dynamically selected tools and treated CONCH as retrieval only; subtype answers "
                    "are limited morphology-based suggestions from inspected tumor-rich candidate regions and "
                    "must not be read as final diagnosis without pathology review/IHC."
                ),
            }
        if evidence_sufficiency == "negative-verified-limited":
            status_text = "; ".join(
                f"{inspection.region_id}: {inspection.visual_support}, uncertainty={inspection.uncertainty}, "
                f"image_quality={inspection.image_quality}"
                for inspection in target_inspections[:5]
            )
            answer_text = (
                "Patch Inspect found no local visual support for the queried claim in the inspected candidate "
                f"ROI(s): {status_text or 'none'}. "
                f"The polarity-aware evidence status is {polarity_summary.status}: "
                f"{polarity_summary.summary} "
                "This is a bounded negative result for the Stage 1 retrieved and locally inspected candidate "
                "regions, not a whole-slide exclusion. "
                "CONCH was used only as ROI retrieval cues, not as diagnostic evidence. "
                f"Positive cross-magnification consistency={positive_consistency:.2f}; "
                f"negative cross-magnification consistency={negative_consistency:.2f}. "
                f"{' '.join(conch_cues[:2])}{alternative_note}"
            ).strip()
            return {
                "query": query,
                "answer": answer_text,
                "supporting_regions": supporting_regions,
                "inspected_units": inspected_units,
                "tool_trace": state.trace,
                "diagnostic_passes": [asdict(summary) for summary in state.pass_summaries],
                "evidence_sufficiency": evidence_sufficiency,
                "claim_polarity": asdict(polarity_summary),
                "human_review_reason": review_reason,
                "database_boundary": (
                    "Stage 2 dynamically selected tools and treated CONCH as retrieval only; bounded negative "
                    "answers are limited to retrieved and inspected candidate regions."
                ),
            }
        if evidence_sufficiency in {"human_review", "insufficient"}:
            if target_inspections and any(inspection.optional_vlm_called for inspection in target_inspections):
                status_text = "; ".join(
                    f"{inspection.region_id}: {inspection.visual_support}, uncertainty={inspection.uncertainty}, "
                    f"image_quality={inspection.image_quality}"
                    for inspection in target_inspections[:3]
                )
                inspected_text = (
                    f" Patch Inspect performed query-time visual verification on {len(inspected_units)} "
                    f"local crop/patch unit(s): {status_text}. "
                    "No sufficient cross-magnification local morphology verified the claim."
                )
            else:
                inspected_text = (
                    f" Patch Inspect retrieved {len(inspected_units)} local crop/patch unit(s), "
                    "but no patch/crop-level morphology verified the claim."
                    if target_inspections
                    else " Patch Inspect has not verified the claim."
                )
            review_text = (
                f" Human review recommended: {review_reason}"
                if review_reason
                else ""
            )
            answer_text = (
                "Current evidence is inconclusive. "
                "CONCH was used only as ROI retrieval cues, not as diagnostic evidence. "
                f"{inspected_text} "
                f"Claim polarity status: {polarity_summary.status}. "
                f"Candidate retrieved regions for the user claim include {', '.join(supporting_regions[:5]) or 'none'}. "
                f"{' '.join(conch_cues[:2])}{alternative_note}{review_text}"
            ).strip()
            return {
                "query": query,
                "answer": answer_text,
                "supporting_regions": supporting_regions,
                "inspected_units": inspected_units,
                "tool_trace": state.trace,
                "diagnostic_passes": [asdict(summary) for summary in state.pass_summaries],
                "evidence_sufficiency": evidence_sufficiency,
                "claim_polarity": asdict(polarity_summary),
                "human_review_reason": review_reason,
                "database_boundary": (
                    "Stage 2 dynamically selected tools and treated CONCH as retrieval only; "
                    "diagnostic evidence requires cross-magnification local verification."
                ),
            }
        verified_inspections = [
            inspection
            for inspection in target_inspections
            if inspection.verification_status == "verified" and inspection.supporting_claims
        ]
        verified_units = _dedupe(
            unit_id
            for inspection in verified_inspections
            for unit_id in inspection.inspected_unit_ids
        )
        inspection_text = (
            f" Patch Inspect verified {len(verified_units)} query-specific local crop/patch inspection unit(s)."
            if verified_inspections
            else " No local crop/patch inspection was needed for this query."
        )
        support_text = "; ".join(
            claim
            for inspection in verified_inspections
            for claim in inspection.supporting_claims[:3]
        )
        contradiction_text = "; ".join(
            claim
            for inspection in verified_inspections
            for claim in inspection.contradicting_claims[:3]
        )
        morphology_text = "; ".join(
            finding
            for inspection in verified_inspections
            for finding in inspection.morphology_findings[:3]
        )
        evidence_detail = ""
        if support_text:
            evidence_detail += f" Supporting morphology: {support_text}."
        if contradiction_text:
            evidence_detail += f" Contradicting/absent morphology: {contradiction_text}."
        if not support_text and morphology_text:
            evidence_detail += f" Morphology noted: {morphology_text}."
        browse_text = (
            f" Global context: {state.browse_result.global_slide_summary}"
            if state.browse_result is not None
            else ""
        )
        if best is not None:
            answer_text = (
                f"Query-specific cross-magnification evidence is strongest at {best.region_id} "
                f"({best.coordinate}). {best.retrieval_reason}{inspection_text}"
                f"{evidence_detail}{browse_text}"
            )
        else:
            verified_regions = _dedupe(inspection.region_id for inspection in verified_inspections)
            answer_text = (
                "Patch Inspect produced query-specific local visual evidence, but no matching Region Search "
                f"hit was available for the user claim. Verified regions: {', '.join(verified_regions) or 'none'}."
                f"{inspection_text}{evidence_detail}{browse_text}"
            )
        return {
            "query": query,
            "answer": answer_text,
            "supporting_regions": supporting_regions,
            "inspected_units": verified_units,
            "tool_trace": state.trace,
            "diagnostic_passes": [asdict(summary) for summary in state.pass_summaries],
            "evidence_sufficiency": evidence_sufficiency,
            "claim_polarity": asdict(polarity_summary),
            "human_review_reason": review_reason,
            "database_boundary": (
                "Stage 2 dynamically selected tools over the prebuilt database; CONCH was treated as "
                "retrieval only, and diagnostic evidence required local cross-magnification verification."
            ),
        }


def _pass_objective(*, query: str, state: AgentState, pass_id: int) -> str:
    """Choose the objective for one diagnostic search pass."""
    if pass_id == 1:
        if _is_global_only_query(query):
            return "Pass 1: establish global slide analyzability, QC, tissue context, and available search directions."
        return "Pass 1: localize query-relevant regions and obtain initial cross-magnification verification."

    latest_summary = state.pass_summaries[-1] if state.pass_summaries else None
    latest_metrics = latest_summary.reflection_metrics if latest_summary is not None else None
    if latest_summary is not None and latest_summary.unresolved_evidence_targets:
        targets = ", ".join(latest_summary.unresolved_evidence_targets[:3])
        return (
            f"Pass {pass_id}: resolve remaining evidence gaps ({targets}) using ordinary "
            "RegionSearch and PatchInspect under the remaining budget."
        )
    if latest_metrics is not None:
        if latest_metrics.option_conflict:
            return (
                f"Pass {pass_id}: resolve structured option conflict between "
                f"{latest_metrics.option_top or 'the leading option'} and "
                f"{latest_metrics.option_second or 'its strongest competitor'} in a new ROI."
            )
        if latest_metrics.cross_mag_consistency < 0.45:
            return f"Pass {pass_id}: resolve cross-magnification inconsistency by inspecting retrieved ROIs or competing regions."
        if latest_metrics.claim_polarity_status in {
            "negative_supported_in_inspected_regions",
            "negative_with_residual_uncertainty",
        }:
            return f"Pass {pass_id}: check whether negative local evidence covers the remaining retrieved candidate ROIs."
        if latest_metrics.claim_entropy > 0.62:
            return f"Pass {pass_id}: reduce claim entropy by searching alternative diagnostic entities or spatially distinct ROIs."
        if latest_metrics.coverage_factor < 0.35:
            return f"Pass {pass_id}: improve spatial coverage using global browse and spatially diverse ROI search."
        if latest_metrics.tool_confidence < 0.55:
            return f"Pass {pass_id}: strengthen low-confidence evidence with higher-quality region or patch evidence."
    return f"Pass {pass_id}: refine unresolved claims and decide whether evidence is sufficient or human review is needed."


def _termination_decision_from_policy(
    *,
    summary: StateSummary,
    metrics: ReflectionMetrics,
    candidates: list[CandidateAction],
    answer_action_enabled: bool = False,
) -> TerminationDecision | None:
    """Return controller-level termination outside the planner action space.

    In ReAct (answer-enabled) mode the loop terminates through the coverage-gated FINISH
    action selected by the planner, so the controller does not auto-stop on
    ``evidence_sufficient``; it still enforces budget/human-review terminations. In
    rule-only mode the deterministic controller keeps stopping on ``evidence_sufficient``.
    """
    if not answer_action_enabled and metrics.evidence_sufficient:
        return TerminationDecision(
            status="stop",
            reason="Reflection policy found evidence sufficient under the current evidence rules.",
            state_summary=summary,
            reflection_metrics=metrics,
            candidate_actions=candidates,
        )
    if summary.remaining_step_budget <= 0:
        return TerminationDecision(
            status="budget_exhausted",
            reason="Stage 2 step budget was exhausted before evidence sufficiency.",
            state_summary=summary,
            reflection_metrics=metrics,
            candidate_actions=candidates,
        )
    if metrics.human_review_recommended and not candidates:
        return TerminationDecision(
            status="human_review",
            reason="Reflection policy recommends human review and no further database tool action is available.",
            state_summary=summary,
            reflection_metrics=metrics,
            candidate_actions=candidates,
        )
    if not candidates:
        return TerminationDecision(
            status="human_review",
            reason="No legal database tool action remains before evidence sufficiency.",
            state_summary=summary,
            reflection_metrics=metrics,
            candidate_actions=candidates,
        )
    return None


def _diagnostic_pass_summary(
    *,
    query: str,
    state: AgentState,
    database: WSIStaticDatabase,
    pass_id: int,
    pass_objective: str,
    start_step: int,
    end_step: int,
    actions: list[dict[str, Any]],
    terminal_action: str,
    max_passes: int,
    max_steps: int,
    app_config: AppConfig | None = None,
) -> DiagnosticPassSummary:
    """Build a pass-level reflection summary and next-pass decision."""
    metrics = _reflection_metrics(
        query=query,
        state=state,
        database=database,
        remaining_step_budget=max(0, max_steps - end_step),
        app_config=app_config,
    )
    action_names = [str(action.get("action", "")) for action in actions if action.get("action")]
    summary = _pass_summary_text(
        pass_id=pass_id,
        objective=pass_objective,
        action_names=action_names,
        metrics=metrics,
    )
    if terminal_action == "human_review":
        status = "human_review"
        next_reason = state.human_review_reason or "Termination policy requested human review."
    elif terminal_action == "budget_exhausted":
        status = "budget_exhausted"
        next_reason = "Global step budget was exhausted during this pass."
    elif metrics.evidence_sufficient:
        status = "stop"
        next_reason = "Pass-level reflection found evidence sufficient; no further pass is needed."
    elif terminal_action == "stop":
        status = "stop"
        next_reason = "Termination policy stopped after bounded search."
    elif pass_id >= max_passes:
        status = "human_review"
        next_reason = "Maximum diagnostic passes reached before evidence sufficiency."
    elif end_step >= max_steps:
        status = "budget_exhausted"
        next_reason = "Global step budget reached before a new diagnostic pass could start."
    else:
        status = "continue"
        next_reason = _next_pass_reason(metrics)
    return DiagnosticPassSummary(
        pass_id=pass_id,
        pass_objective=pass_objective,
        start_step=start_step,
        end_step=end_step,
        actions=actions,
        pass_summary=summary,
        reflection_metrics=metrics,
        status=status,
        next_pass_reason=next_reason,
        unresolved_evidence_targets=list(metrics.unresolved_evidence_targets),
        recommended_next_searches=[
            need.recommended_search_query for need in metrics.morphology_evidence_needs[:2]
        ],
    )


def _pass_summary_text(
    *,
    pass_id: int,
    objective: str,
    action_names: list[str],
    metrics: ReflectionMetrics,
) -> str:
    """Return a compact pass-level summary."""
    action_text = ", ".join(action_names) if action_names else "no tool action"
    return (
        f"Pass {pass_id} objective: {objective} Actions: {action_text}. "
        f"Reflection: tool_confidence={metrics.tool_confidence:.2f}, "
        f"cross_mag_consistency={metrics.cross_mag_consistency:.2f}, "
        f"positive_cross_mag_consistency={metrics.positive_cross_mag_consistency:.2f}, "
        f"negative_cross_mag_consistency={metrics.negative_cross_mag_consistency:.2f}, "
        f"claim_polarity={metrics.claim_polarity_status}, "
        f"claim_entropy={metrics.claim_entropy:.2f}, coverage_factor={metrics.coverage_factor:.2f}."
    )


def _next_pass_reason(metrics: ReflectionMetrics) -> str:
    """Explain why another pass should run."""
    if metrics.option_conflict:
        return (
            "Next pass should search discriminating morphology for the top two options "
            "and inspect a spatially independent ROI."
        )
    if metrics.morphology_evidence_needs:
        families = ", ".join(need.family.value for need in metrics.morphology_evidence_needs[:3])
        return f"Next pass should resolve the highest-priority evidence families: {families}."
    if metrics.cross_mag_consistency < 0.45:
        return "Next pass should prioritize high-magnification inspection or conflict-resolution ROIs."
    if metrics.claim_polarity_status in {
        "negative_supported_in_inspected_regions",
        "negative_with_residual_uncertainty",
    }:
        return "Next pass should inspect any remaining retrieved ROI before reporting bounded negative evidence."
    if metrics.claim_entropy > 0.62:
        return "Next pass should search alternative diagnostic entities to reduce claim entropy."
    if metrics.coverage_factor < 0.35:
        return "Next pass should improve global/spatial coverage."
    if metrics.tool_confidence < 0.55:
        return "Next pass should seek higher-confidence evidence."
    return "Next pass should refine unresolved claims under the remaining budget."


def _state_summary(
    *,
    query: str,
    state: AgentState,
    database: WSIStaticDatabase,
    max_steps: int,
    step: int,
    remaining_pass_step_budget: int,
    pass_id: int,
    pass_objective: str,
) -> StateSummary:
    """Summarize current agent state for the bounded planner."""
    hits = [hit for results in state.search_results.values() for hit in results]
    inspected = list(state.inspections.values())
    target_hits = _query_relevant_hits(query=query, state=state, hits=hits)
    target_inspections = _query_relevant_inspections(
        query=query,
        inspections=inspected,
        target_hits=target_hits,
    )
    polarity_summary = _claim_polarity_summary(target_inspections)
    option_aggregation = _aggregate_roi_evidence(
        target_inspections,
        region_bboxes=_region_bboxes_for_state(state, database),
        dominant_pattern=_is_dominant_pattern_query(query),
    )
    conflicts = [
        claim
        for inspection in inspected
        for claim in inspection.contradicting_claims
    ]
    conflicts.extend(
        str(detail.get("type", "option_conflict"))
        for detail in option_aggregation["conflict_details"]
    )
    provisional_claims = []
    if state.browse_result is not None:
        provisional_claims.extend(
            f"global entity: {entity.entity} ({entity.confidence})"
            for entity in state.browse_result.candidate_pathology_entities[:5]
        )
    provisional_claims.extend(
        f"{hit.region_id}: {hit.retrieval_reason}"
        for hit in sorted(hits, key=lambda item: item.score, reverse=True)[:5]
    )
    provisional_claims.extend(
        f"{inspection.region_id}: {'; '.join(inspection.supporting_claims[:2])}"
        for inspection in inspected
        if inspection.supporting_claims
    )
    uncertainty = _overall_uncertainty(inspected, hits)
    confirmed_visual_evidence = _confirmed_visual_evidence(inspected)
    morphology_needs = _derive_morphology_evidence_needs(
        query=query,
        state=state,
        database=database,
    )
    inspected_ids = {inspection.region_id for inspection in inspected}
    uninspected_records = [
        record
        for record in database.region_caption_index
        if record.region_id not in inspected_ids and record.linked_inspection_unit_ids
    ]
    return StateSummary(
        user_query=query,
        pass_id=pass_id,
        pass_objective=pass_objective,
        browsed=state.browse_result is not None,
        browse_queries=[
            f"{result.mode}: {result.query}"
            for result in state.browse_results.values()
        ],
        searched_queries=list(state.search_results.keys()),
        retrieved_roi_ids=_dedupe(hit.region_id for hit in hits),
        inspected_roi_ids=_dedupe(inspection.region_id for inspection in state.inspections.values()),
        provisional_claims=provisional_claims[:8],
        uncertainty=uncertainty,
        conflicts=conflicts[:5],
        claim_polarity_status=polarity_summary.status,
        positive_regions=polarity_summary.positive_regions,
        negative_regions=polarity_summary.negative_regions,
        equivocal_regions=polarity_summary.equivocal_regions,
        remaining_step_budget=min(
            max(0, max_steps - step + 1),
            max(0, remaining_pass_step_budget),
        ),
        confirmed_visual_evidence=confirmed_visual_evidence[:12],
        current_diagnostic_hypotheses=_current_diagnostic_hypotheses(inspected)[:8],
        conflicting_findings=conflicts[:8],
        unresolved_evidence_targets=[need.family.value for need in morphology_needs],
        available_uninspected_candidate_count=len(uninspected_records),
        available_morphology_augmented_count=sum(
            1 for record in uninspected_records if record.trigger_family == "morphology"
        ),
        remaining_action_budget=min(
            max(0, max_steps - step + 1),
            max(0, remaining_pass_step_budget),
        ),
        remaining_patch_inspection_budget=min(
            max(0, max_steps - step + 1),
            max(0, remaining_pass_step_budget),
        ),
        option_conflict=option_aggregation["conflict"],
        option_ranking=option_aggregation["option_ranking"][:2],
        option_conflict_details=option_aggregation["conflict_details"][:8],
        tool_observation_history=[
            {
                "action": str(item.get("action", "")),
                "input": item.get("input", {}),
                "observation": str(item.get("observation", ""))[:6000],
            }
            for item in state.trace[-12:]
            if item.get("action") in {
                "slide_level_browse",
                "region_search",
                "patch_inspect",
            }
        ],
    )


def _reflection_metrics(
    *,
    query: str,
    state: AgentState,
    database: WSIStaticDatabase,
    remaining_step_budget: int,
    app_config: AppConfig | None = None,
) -> ReflectionMetrics:
    """Compute bounded planner reflection metrics from collected evidence."""
    hits = [hit for results in state.search_results.values() for hit in results]
    inspections = list(state.inspections.values())
    target_hits = _query_relevant_hits(query=query, state=state, hits=hits)
    target_inspections = _query_relevant_inspections(
        query=query,
        inspections=inspections,
        target_hits=target_hits,
    )
    option_aggregation = _aggregate_roi_evidence(
        target_inspections,
        region_bboxes=_region_bboxes_for_state(state, database),
        dominant_pattern=_is_dominant_pattern_query(query),
        **_option_aggregation_kwargs(app_config),
    )
    polarity_summary = _claim_polarity_summary(target_inspections)
    tool_confidence = _tool_confidence(state, hits, inspections)
    positive_cross_mag_consistency = _positive_cross_mag_consistency(target_inspections, target_hits)
    negative_cross_mag_consistency = _negative_cross_mag_consistency(target_inspections, target_hits)
    cross_mag_consistency = max(positive_cross_mag_consistency, negative_cross_mag_consistency)
    if _needs_patch_verification(query) and target_hits and not target_inspections:
        cross_mag_consistency = min(cross_mag_consistency, 0.3)
    claim_entropy = _claim_entropy(hits)
    coverage_factor = _coverage_factor(state, database)
    distinct_target_rois, required_target_rois, coverage_complete = _coverage_status(
        query, state, database
    )
    evidence_sufficient = _evidence_sufficient(
        query=query,
        state=state,
        tool_confidence=tool_confidence,
        cross_mag_consistency=cross_mag_consistency,
        positive_cross_mag_consistency=positive_cross_mag_consistency,
        negative_cross_mag_consistency=negative_cross_mag_consistency,
        required_distinct=required_target_rois,
    )
    human_review = (
        remaining_step_budget <= 0
        and not evidence_sufficient
    ) or (
        bool(target_inspections)
        and max(positive_cross_mag_consistency, negative_cross_mag_consistency) < 0.25
        and claim_entropy > 0.65
    )
    morphology_needs = _derive_morphology_evidence_needs(
        query=query,
        state=state,
        database=database,
    )
    if morphology_needs:
        evidence_sufficient = False
        human_review = human_review or remaining_step_budget <= 0
    if option_aggregation["conflict"]:
        evidence_sufficient = False
        human_review = human_review or remaining_step_budget <= 0
    conflicts = [
        claim
        for inspection in target_inspections
        for claim in inspection.contradicting_claims
    ]
    conflicts.extend(
        str(detail.get("type", "option_conflict"))
        for detail in option_aggregation["conflict_details"]
    )
    coverage_gaps: list[str] = []
    if not coverage_complete:
        coverage_gaps.append(
            f"inspected {distinct_target_rois} of {required_target_rois} required target regions"
        )
    if morphology_needs:
        coverage_gaps.append("unresolved morphology evidence remains")
    has_uninspected_hit = bool(_ranked_uninspected_hits(state))
    return ReflectionMetrics(
        tool_confidence=round(tool_confidence, 6),
        cross_mag_consistency=round(cross_mag_consistency, 6),
        positive_cross_mag_consistency=round(positive_cross_mag_consistency, 6),
        negative_cross_mag_consistency=round(negative_cross_mag_consistency, 6),
        claim_polarity_status=polarity_summary.status,
        claim_entropy=round(claim_entropy, 6),
        coverage_factor=round(coverage_factor, 6),
        evidence_sufficient=evidence_sufficient,
        human_review_recommended=human_review,
        distinct_target_rois=distinct_target_rois,
        required_target_rois=required_target_rois,
        coverage_complete=coverage_complete,
        coverage_gaps=coverage_gaps,
        conflicting_findings=conflicts[:8],
        unresolved_evidence_targets=[need.family.value for need in morphology_needs],
        morphology_evidence_needs=morphology_needs,
        needs_new_region_search=bool(morphology_needs) and not has_uninspected_hit,
        needs_higher_magnification=has_uninspected_hit,
        no_new_evidence_last_step=_no_new_evidence_last_step(state),
        remaining_step_budget=remaining_step_budget,
        option_conflict=option_aggregation["conflict"],
        option_top=option_aggregation["top_option"],
        option_second=option_aggregation["second_option"],
        option_scores=option_aggregation["option_scores"],
        option_conflict_details=option_aggregation["conflict_details"],
    )


def _tool_confidence(
    state: AgentState,
    hits: list[RegionSearchHit],
    inspections: list[PatchInspectionResult],
) -> float:
    """Estimate current confidence from browse/search/inspect outputs."""
    if inspections:
        return max(inspection.confidence for inspection in inspections)
    if hits:
        visible_hits = sum(1 for hit in hits if hit.caption_evidence or hit.entity_evidence)
        conch_only_hits = len(hits) - visible_hits
        return min(0.62, 0.28 + 0.08 * visible_hits + 0.03 * conch_only_hits)
    if state.browse_result is not None:
        return 0.72 if state.browse_result.qc_status == "pass" else 0.45
    return 0.0


def _cross_mag_consistency(
    inspections: list[PatchInspectionResult],
    hits: list[RegionSearchHit],
) -> float:
    """Return legacy overall consistency as the stronger positive or negative local signal."""
    if not inspections:
        return 0.3 if hits else 0.0
    return max(
        _positive_cross_mag_consistency(inspections, hits),
        _negative_cross_mag_consistency(inspections, hits),
    )


def _positive_cross_mag_consistency(
    inspections: list[PatchInspectionResult],
    hits: list[RegionSearchHit],
) -> float:
    """Score agreement for positive support of the active claim."""
    if not inspections:
        return 0.0
    hits_by_region = {hit.region_id: hit for hit in hits}
    values = []
    for inspection in inspections:
        hit = hits_by_region.get(inspection.region_id)
        region_visible = bool(hit and (hit.caption_evidence or hit.entity_evidence))
        local_positive = _inspection_supports_positive_claim(inspection)
        if local_positive and region_visible:
            value = 0.85
        elif local_positive:
            value = 0.65
        elif inspection.visual_support == "equivocal":
            value = 0.25
        elif inspection.verification_status == "not_assessable":
            value = 0.1
        else:
            value = 0.0
        if local_positive and not _inspection_has_cross_mag_units(inspection):
            value = max(0.0, value - 0.1)
        values.append(value)
    return sum(values) / len(values)


def _negative_cross_mag_consistency(
    inspections: list[PatchInspectionResult],
    hits: list[RegionSearchHit],
) -> float:
    """Score cross-magnification consistency for absence/refutation of the active claim."""
    if not inspections:
        return 0.0
    values = []
    for inspection in inspections:
        if _inspection_supports_negative_claim(inspection):
            value = 0.85 if _inspection_has_cross_mag_units(inspection) else 0.7
            if inspection.uncertainty == "moderate":
                value = min(value, 0.72)
            if inspection.uncertainty == "high":
                value = min(value, 0.45)
        elif inspection.visual_support == "equivocal":
            value = 0.45
        elif inspection.verification_status == "not_assessable":
            value = 0.1
        elif _inspection_supports_positive_claim(inspection):
            value = 0.0
        else:
            value = 0.2
        values.append(value)
    return sum(values) / len(values)


def _claim_polarity_summary(inspections: list[PatchInspectionResult]) -> ClaimPolaritySummary:
    """Summarize whether local inspections support or refute the active claim."""
    positive_regions = [
        inspection.region_id
        for inspection in inspections
        if _inspection_supports_positive_claim(inspection)
    ]
    negative_regions = [
        inspection.region_id
        for inspection in inspections
        if _inspection_supports_negative_claim(inspection)
    ]
    not_assessable_regions = [
        inspection.region_id
        for inspection in inspections
        if inspection.verification_status == "not_assessable" or inspection.visual_support == "not_assessable"
    ]
    equivocal_regions = [
        inspection.region_id
        for inspection in inspections
        if inspection.region_id not in positive_regions
        and inspection.region_id not in negative_regions
        and inspection.region_id not in not_assessable_regions
    ]
    if not inspections:
        status: ClaimPolarityStatus = "no_local_inspection"
    elif positive_regions and (negative_regions or equivocal_regions):
        status = "mixed"
    elif positive_regions:
        status = "positive_supported"
    elif negative_regions and equivocal_regions:
        status = "negative_with_residual_uncertainty"
    elif negative_regions:
        status = "negative_supported_in_inspected_regions"
    elif not_assessable_regions and not equivocal_regions:
        status = "not_assessable"
    else:
        status = "indeterminate"

    inspected_units = sum(len(inspection.inspected_unit_ids) for inspection in inspections)
    summary = (
        f"positive_regions={', '.join(positive_regions) or 'none'}; "
        f"negative_regions={', '.join(negative_regions) or 'none'}; "
        f"equivocal_regions={', '.join(equivocal_regions) or 'none'}; "
        f"not_assessable_regions={', '.join(not_assessable_regions) or 'none'}"
    )
    return ClaimPolaritySummary(
        status=status,
        positive_regions=positive_regions,
        negative_regions=negative_regions,
        equivocal_regions=equivocal_regions,
        not_assessable_regions=not_assessable_regions,
        inspected_region_count=len(inspections),
        inspected_unit_count=inspected_units,
        summary=summary,
    )


def _inspection_supports_positive_claim(inspection: PatchInspectionResult) -> bool:
    """Return whether local inspection positively supports the queried claim."""
    return (
        inspection.verification_status == "verified"
        and bool(inspection.supporting_claims)
        and inspection.uncertainty in {"low", "moderate"}
        and inspection.image_quality not in {"poor", "not_assessable"}
    )


def _inspection_supports_negative_claim(inspection: PatchInspectionResult) -> bool:
    """Return whether local inspection provides reliable negative evidence for the claim."""
    return (
        inspection.verification_status == "contradicted"
        and inspection.visual_support == "not_supported"
        and inspection.uncertainty in {"low", "moderate"}
        and inspection.image_quality not in {"poor", "not_assessable"}
    )


def _inspection_has_cross_mag_units(inspection: PatchInspectionResult) -> bool:
    """Return whether an inspection includes both architecture and fine/detail units."""
    roles = {record.inspection_role for record in inspection.inspection_records}
    if roles:
        return "architecture" in roles and bool(roles & {"fine_morphology", "cellular_detail"})
    unit_ids = inspection.inspected_unit_ids
    has_crop = any("_C" in unit_id for unit_id in unit_ids)
    has_patch = any("_P" in unit_id for unit_id in unit_ids)
    return has_crop and has_patch


def _claim_entropy(hits: list[RegionSearchHit]) -> float:
    """Estimate uncertainty in ranked region claims."""
    if not hits:
        return 0.8
    scores = [max(0.0, float(hit.score)) for hit in hits]
    total = sum(scores)
    if total <= 0:
        return 0.8
    probabilities = [score / total for score in scores]
    if len(probabilities) == 1:
        return 0.1
    import math

    entropy = -sum(p * math.log(p + 1e-12) for p in probabilities)
    return min(1.0, entropy / math.log(len(probabilities)))


def _coverage_factor(state: AgentState, database: WSIStaticDatabase) -> float:
    """Estimate spatial/ROI coverage of current evidence."""
    available = max(1, len(database.slide_registry.available_roi_ids))
    covered = set()
    if state.browse_result is not None:
        covered.update(state.browse_result.suggested_roi_ids[:3])
    covered.update(
        hit.region_id
        for results in state.search_results.values()
        for hit in results
    )
    covered.update(inspection.region_id for inspection in state.inspections.values())
    return min(1.0, len(covered) / available)


def _final_human_review_reason(state: AgentState) -> str:
    """Return final human-review reason from state or pass summaries."""
    if state.human_review_reason:
        return state.human_review_reason
    for summary in reversed(state.pass_summaries):
        if summary.status == "human_review":
            return summary.next_pass_reason or "Human review recommended by pass-level reflection."
    return ""


def _subtype_impression_from_inspections(
    *,
    query: str,
    inspections: list[PatchInspectionResult],
) -> dict[str, Any] | None:
    """Aggregate morphology-based subtype suggestions without treating them as final diagnosis."""
    if not _is_subtype_differential_query(query) or not inspections:
        return None

    subtype_scores: dict[str, float] = {
        "adenocarcinoma": 0.0,
        "squamous_cell_carcinoma": 0.0,
        "small_cell_carcinoma": 0.0,
        "other_or_indeterminate": 0.0,
    }
    subtype_regions: dict[str, list[str]] = {key: [] for key in subtype_scores}
    supporting_by_region: dict[str, list[str]] = {}
    contradicting_by_region: dict[str, list[str]] = {}

    grouped_inspections: dict[str, list[PatchInspectionResult]] = {}
    for inspection in inspections:
        grouped_inspections.setdefault(inspection.region_id, []).append(inspection)

    for region_id, region_inspections in grouped_inspections.items():
        usable_inspections = [
            inspection
            for inspection in region_inspections
            if inspection.image_quality not in {"poor", "not_assessable"} and inspection.uncertainty != "high"
        ]
        if not usable_inspections:
            continue
        support_items = _dedupe(
            item
            for inspection in usable_inspections
            for item in [
                *inspection.supporting_claims,
                *inspection.morphology_findings,
                *inspection.architecture_findings,
                *inspection.fine_morphology_findings,
            ]
        )
        contradiction_items = _dedupe(
            item
            for inspection in usable_inspections
            for item in inspection.contradicting_claims
        )
        support_text = " ".join(support_items).lower()
        contradiction_text = " ".join(contradiction_items).lower()

        region_scores = {
            "adenocarcinoma": _adenocarcinoma_support_score(support_text),
            "squamous_cell_carcinoma": _squamous_support_score(support_text),
            "small_cell_carcinoma": _small_cell_support_score(support_text),
            "other_or_indeterminate": _other_subtype_support_score(support_text),
        }
        top_subtype, top_score = max(region_scores.items(), key=lambda item: item[1])
        if top_score < 1.0:
            continue

        subtype_scores[top_subtype] += top_score
        subtype_regions[top_subtype].append(region_id)
        if top_subtype == "adenocarcinoma":
            supporting_by_region[region_id] = _subtype_support_items(
                support_items,
                include_terms=[
                    "adenocarcinoma",
                    "gland",
                    "acinar",
                    "papillary",
                    "lepidic",
                    "lumina",
                    "luminal",
                    "nsc",
                ],
            )
        elif top_subtype == "squamous_cell_carcinoma":
            supporting_by_region[region_id] = _subtype_support_items(
                support_items,
                include_terms=["squamous", "keratin", "intercellular bridge"],
            )
        elif top_subtype == "small_cell_carcinoma":
            supporting_by_region[region_id] = _subtype_support_items(
                support_items,
                include_terms=["small cell", "small blue", "nuclear molding", "crush"],
            )
        else:
            supporting_by_region[region_id] = support_items[:2]
        contradicting_by_region[region_id] = contradiction_items

    top_subtype, top_score = max(subtype_scores.items(), key=lambda item: item[1])
    top_regions = _dedupe(subtype_regions[top_subtype])
    if top_score < 2.5 or len(top_regions) < 2:
        return None

    competing_scores = {
        subtype: score
        for subtype, score in subtype_scores.items()
        if subtype != top_subtype and score > 0
    }
    if competing_scores and max(competing_scores.values()) >= top_score * 0.75:
        return None

    confidence = "moderate" if len(top_regions) >= 2 else "low"
    supporting_morphology = _dedupe(
        item
        for region_id in top_regions
        for item in supporting_by_region.get(region_id, [])
    )
    contradicting_morphology = _dedupe(
        item
        for items in contradicting_by_region.values()
        for item in items
        if _mentions_subtype_alternative(item, top_subtype) or _mentions_top_subtype_limitation(item, top_subtype)
    )
    differential = [
        {
            "subtype": subtype,
            "support_level": _subtype_support_level(score, _dedupe(subtype_regions[subtype])),
            "supporting_regions": _dedupe(subtype_regions[subtype]),
        }
        for subtype, score in sorted(subtype_scores.items(), key=lambda item: item[1], reverse=True)
    ]
    return {
        "most_likely_subtype": top_subtype,
        "confidence": confidence,
        "supporting_regions": top_regions,
        "differential": differential,
        "supporting_morphology": supporting_morphology,
        "contradicting_morphology": contradicting_morphology,
        "needs_human_review_or_ihc": True,
        "boundary": (
            "Morphology-based suggestion from inspected tumor-rich candidate regions; not a final diagnosis."
        ),
    }


def _subtype_report_summary(
    *,
    query: str,
    state: AgentState,
    inspections: list[PatchInspectionResult],
    subtype_impression: dict[str, Any] | None,
) -> dict[str, Any]:
    """Build the structured subtype report payload for answer.json."""
    matrix = _subtype_evidence_matrix(query=query, inspections=inspections)
    differential = (
        subtype_impression["differential"]
        if subtype_impression is not None
        else _subtype_differential_from_matrix(matrix)
    )
    most_likely_subtype = (
        subtype_impression["most_likely_subtype"]
        if subtype_impression is not None
        else _most_likely_subtype_from_differential(differential)
    )
    confidence = (
        subtype_impression["confidence"]
        if subtype_impression is not None
        else _subtype_confidence_from_matrix(matrix, most_likely_subtype)
    )
    supporting_morphology = (
        subtype_impression["supporting_morphology"]
        if subtype_impression is not None
        else _subtype_supporting_morphology_from_matrix(matrix, most_likely_subtype)
    )
    contradicting_morphology = (
        subtype_impression["contradicting_morphology"]
        if subtype_impression is not None
        else _subtype_contradicting_morphology_from_matrix(matrix, most_likely_subtype)
    )
    focused_reinspection = _focused_reinspection_performed(state)
    remaining_uncertainty = _subtype_remaining_uncertainty(
        inspections=inspections,
        matrix=matrix,
        most_likely_subtype=most_likely_subtype,
        subtype_impression=subtype_impression,
    )
    return {
        "most_likely_subtype": most_likely_subtype,
        "confidence": confidence,
        "differential": differential,
        "supporting_morphology": supporting_morphology,
        "contradicting_morphology": contradicting_morphology,
        "remaining_uncertainty": remaining_uncertainty,
        "focused_reinspection_performed": focused_reinspection,
        "subtype_evidence_matrix": matrix,
    }


def _subtype_answer_text(
    *,
    evidence_sufficiency: str,
    subtype_report: dict[str, Any],
    review_reason: str,
    alternative_note: str,
) -> str:
    """Render subtype-specific answer text from structured report fields."""
    impression = subtype_report.get("most_likely_subtype") or "indeterminate subtype"
    confidence = subtype_report.get("confidence") or "uncertain"
    support_text = "; ".join(subtype_report.get("supporting_morphology", [])[:4])
    against_text = "; ".join(subtype_report.get("contradicting_morphology", [])[:4])
    uncertainty_text = "; ".join(subtype_report.get("remaining_uncertainty", [])[:4])
    focused_items = subtype_report.get("focused_reinspection_performed", [])
    focused_text = "; ".join(
        f"{item['region_id']}: {item['inspection_strategy']}"
        for item in focused_items[:4]
    )
    differential_text = "; ".join(
        f"{item['subtype']}: {item['support_level']}"
        for item in subtype_report.get("differential", [])
    )
    review_text = (
        f" Human review/IHC remains recommended: {review_reason}"
        if review_reason
        else " Human review/IHC remains recommended before final diagnosis."
    )
    if evidence_sufficiency == "subtype-suggestive-limited":
        lead = (
            f"Morphology-based impression favors {impression} with {confidence} confidence "
            "within the inspected tumor-rich candidate ROI(s)."
        )
    elif evidence_sufficiency == "human_review_required":
        lead = (
            "Subtype remains unresolved after bounded review; human pathologist review/IHC is required "
            f"before choosing among the differential. Current morphology leans toward {impression} "
            f"with {confidence} confidence."
        )
    else:
        lead = (
            "Current evidence supports a limited morphology-based differential but is not sufficient for a "
            f"subtype-suggestive conclusion. Most likely morphology-based direction: {impression} "
            f"({confidence} confidence)."
        )
    return (
        f"{lead} Supporting morphology: {support_text or 'not explicitly summarized'}. "
        f"Contradicting/absent morphology for alternatives: {against_text or 'not explicitly summarized'}. "
        f"Differential support: {differential_text or 'not available'}. "
        f"Remaining uncertainty: {uncertainty_text or 'not explicitly summarized'}. "
        f"Focused reinspection performed: {focused_text or 'none recorded'}. "
        "This is not a final diagnosis; CONCH was used only as ROI retrieval cues, not diagnostic evidence."
        f"{alternative_note}{review_text}"
    ).strip()


def _subtype_evidence_matrix(
    *,
    query: str,
    inspections: list[PatchInspectionResult],
) -> list[dict[str, Any]]:
    """Return one structured subtype evidence row per inspected ROI."""
    if not _is_subtype_differential_query(query):
        return []
    grouped: dict[str, list[PatchInspectionResult]] = {}
    for inspection in inspections:
        grouped.setdefault(inspection.region_id, []).append(inspection)
    return [
        _subtype_region_evidence_row(region_id=region_id, inspections=region_inspections)
        for region_id, region_inspections in grouped.items()
    ]


def _subtype_region_evidence_row(
    *,
    region_id: str,
    inspections: list[PatchInspectionResult],
) -> dict[str, Any]:
    """Summarize subtype-discriminating evidence for one ROI."""
    support_items = _dedupe(
        item
        for inspection in inspections
        for item in [
            *inspection.supporting_claims,
            *inspection.morphology_findings,
            *inspection.architecture_findings,
            *inspection.fine_morphology_findings,
            *inspection.cellular_findings,
        ]
    )
    contradiction_items = _dedupe(
        item
        for inspection in inspections
        for item in inspection.contradicting_claims
    )
    support_text = " ".join(support_items).lower()
    contradiction_text = " ".join(contradiction_items).lower()
    uncertainty = _combined_uncertainty(inspections)
    confidence = max((inspection.confidence for inspection in inspections), default=0.0)
    return {
        "region_id": region_id,
        "adenocarcinoma_support": _adenocarcinoma_support_status(support_text, contradiction_text),
        "squamous_support": _squamous_support_status(support_text, contradiction_text),
        "small_cell_support": _small_cell_support_status(support_text, contradiction_text),
        "nsclc_support": _nsclc_support_status(support_text, contradiction_text),
        "glandular_architecture": _feature_status(
            support_text=support_text,
            contradiction_text=contradiction_text,
            present_terms=("gland-forming", "glandular", "gland-like", "acinar", "papillary", "lepidic"),
            absent_terms=("no gland", "lack of gland", "absence of gland", "without gland", "no acinar"),
            uncertain_terms=("not definitive", "poorly formed gland", "cannot assess gland"),
        ),
        "mucin_or_lumina": _feature_status(
            support_text=support_text,
            contradiction_text=contradiction_text,
            present_terms=("mucin", "lumina", "lumen", "luminal"),
            absent_terms=("no mucin", "lack of mucin", "absence of mucin", "no lumina", "no lumen"),
            uncertain_terms=("absence of definitive mucin", "not definitive", "cannot assess mucin"),
        ),
        "keratinization_or_bridges": _feature_status(
            support_text=support_text,
            contradiction_text=contradiction_text,
            present_terms=("keratinization", "keratin pearl", "intercellular bridge", "squamous nest"),
            absent_terms=("no keratin", "lack of keratin", "absence of keratin", "no intercellular", "no squamous"),
            uncertain_terms=("minimal keratin", "not definitive"),
        ),
        "nuclear_molding_or_crush": _feature_status(
            support_text=support_text,
            contradiction_text=contradiction_text,
            present_terms=("nuclear molding", "crush artifact", "small blue", "high mitotic", "high n:c"),
            absent_terms=(
                "no nuclear molding",
                "absence of nuclear molding",
                "nuclear molding is not evident",
                "no crush",
                "absence of crush",
                "crush artifact is not evident",
                "no small blue",
                "absence of small cell",
                "absence of classic features",
                "small cell carcinoma is less likely",
                "small cell carcinoma is unlikely",
                "sclc is less likely",
                "argues against sclc",
            ),
            uncertain_terms=("minimal nuclear molding", "not definitive"),
        ),
        "cell_level_features": _cell_level_feature_summary(inspections),
        "confidence": round(confidence, 6),
        "uncertainty": uncertainty,
        "uncertainty_reason": _roi_uncertainty_reason(
            uncertainty=uncertainty,
            confidence=confidence,
            support_text=support_text,
            contradiction_text=contradiction_text,
        ),
        "key_morphology": _dedupe([*support_items[:3], *contradiction_items[:3]])[:6],
        "inspected_units": _dedupe(
            unit_id
            for inspection in inspections
            for unit_id in inspection.inspected_unit_ids
        ),
    }


def _adenocarcinoma_support_status(support_text: str, contradiction_text: str) -> str:
    """Classify ROI-level adenocarcinoma support."""
    if _adenocarcinoma_support_score(support_text) >= 1.0:
        return "supportive"
    if any(term in contradiction_text for term in ("not adenocarcinoma", "no adenocarcinoma")):
        return "absent"
    if any(term in contradiction_text for term in ("no gland", "absence of gland", "no mucin")):
        return "equivocal"
    return "equivocal"


def _squamous_support_status(support_text: str, contradiction_text: str) -> str:
    """Classify ROI-level squamous carcinoma support."""
    combined_text = f"{support_text} {contradiction_text}"
    if _squamous_support_score(support_text) >= 1.0:
        return "supportive"
    if _mentions_absent_squamous(combined_text):
        return "absent"
    return "equivocal"


def _small_cell_support_status(support_text: str, contradiction_text: str) -> str:
    """Classify ROI-level small cell carcinoma support."""
    combined_text = f"{support_text} {contradiction_text}"
    if _small_cell_support_score(support_text) >= 1.0:
        return "supportive"
    if _mentions_absent_small_cell(combined_text):
        return "absent"
    return "equivocal"


def _nsclc_support_status(support_text: str, contradiction_text: str) -> str:
    """Classify ROI-level non-small-cell carcinoma support."""
    if any(term in support_text for term in ("non-small cell", "nsc", "adenocarcinoma", "squamous")):
        return "supportive"
    if _small_cell_support_score(support_text) >= 1.0 and "non-small cell" not in support_text:
        return "absent"
    if _mentions_absent_small_cell(contradiction_text):
        return "supportive"
    return "equivocal"


def _feature_status(
    *,
    support_text: str,
    contradiction_text: str,
    present_terms: tuple[str, ...],
    absent_terms: tuple[str, ...],
    uncertain_terms: tuple[str, ...],
) -> str:
    """Classify a morphology feature as present, absent, or equivocal."""
    combined_text = f"{support_text} {contradiction_text}"
    if any(term in support_text for term in present_terms) and not any(term in support_text for term in absent_terms):
        return "present"
    if any(term in combined_text for term in uncertain_terms):
        return "equivocal"
    if any(term in contradiction_text for term in absent_terms):
        return "absent"
    return "equivocal"


def _mentions_absent_squamous(text: str) -> bool:
    """Return whether text states squamous morphology is absent."""
    return any(
        term in text
        for term in (
            "no squamous",
            "no evidence of squamous",
            "no clear evidence of squamous",
            "lack of squamous",
            "absence of squamous",
            "no keratin",
            "no definitive keratin",
            "no overt keratin",
            "lack of keratin",
            "absence of keratin",
            "absent keratin",
            "no intercellular",
            "no definitive intercellular",
            "without keratin",
            "without squamous",
            "squamous cell carcinoma is unlikely",
            "squamous cell carcinoma is less likely",
            "scc is unlikely",
            "scc is less likely",
            "scc unlikely",
            "scc less likely",
            "rules out squamous",
            "argues against squamous",
            "argues against scc",
            "against scc",
            "squamous features are not evident",
            "squamous differentiation is not evident",
        )
    )


def _mentions_absent_small_cell(text: str) -> bool:
    """Return whether text states small-cell morphology is absent."""
    return any(
        term in text
        for term in (
            "no small cell",
            "no small-cell",
            "no small blue",
            "no features of small cell",
            "no features of small-cell",
            "absence of small cell",
            "absence of small-cell",
            "absence of classic features",
            "absence of classic small cell",
            "absence of classic small-cell",
            "small cell carcinoma is unlikely",
            "small-cell carcinoma is unlikely",
            "small cell carcinoma is less likely",
            "small-cell carcinoma is less likely",
            "small cell carcinoma is excluded",
            "small-cell carcinoma is excluded",
            "sclc is unlikely",
            "sclc is less likely",
            "sclc unlikely",
            "sclc less likely",
            "excludes small cell",
            "rules out small cell",
            "argues against small cell",
            "argues against sclc",
            "against sclc",
            "no nuclear molding",
            "absence of nuclear molding",
            "no crush",
            "absence of crush",
            "nuclear molding is not evident",
            "crush artifact is not evident",
            "without nuclear molding",
            "without crush",
        )
    )


def _combined_uncertainty(inspections: list[PatchInspectionResult]) -> str:
    """Combine uncertainty labels across inspection attempts for one ROI."""
    labels = {inspection.uncertainty for inspection in inspections}
    if "high" in labels:
        return "high"
    if "moderate" in labels:
        return "moderate"
    if "low" in labels:
        return "low"
    return "high"


def _roi_uncertainty_reason(
    *,
    uncertainty: str,
    confidence: float,
    support_text: str,
    contradiction_text: str,
) -> str:
    """Explain the main unresolved issue for one ROI row."""
    combined_text = f"{support_text} {contradiction_text}"
    if uncertainty == "high":
        return "ROI inspection remains high uncertainty."
    if confidence < 0.65:
        return "ROI confidence is below the subtype-suggestion threshold."
    if any(term in combined_text for term in ("not definitive", "cannot assess", "prevents final")):
        return "Subtype-discriminating morphology is described as not definitive."
    return "No major ROI-level uncertainty beyond final pathology/IHC confirmation."


def _cell_level_feature_summary(inspections: list[PatchInspectionResult]) -> dict[str, Any]:
    """Aggregate structured cell-level features attached to inspected patch records."""
    feature_maps = [
        record.cell_level_features
        for inspection in inspections
        for record in inspection.inspection_records
        if record.cell_level_features
    ]
    if not feature_maps:
        return {"available": False}
    nuclei_counts = _numeric_feature_values(feature_maps, "stardist_nuclei_count")
    area_fractions = _numeric_feature_values(feature_maps, "stardist_nuclear_area_fraction")
    variation_scores = _numeric_feature_values(feature_maps, "stardist_nuclear_variation_score")
    review_scores = _numeric_feature_values(feature_maps, "stardist_tile_review_priority_score")
    return {
        "available": True,
        "source_unit_count": len(feature_maps),
        "stardist_nuclei_count_mean": _rounded_mean(nuclei_counts),
        "stardist_nuclear_area_fraction_mean": _rounded_mean(area_fractions),
        "stardist_nuclear_variation_score_mean": _rounded_mean(variation_scores),
        "stardist_tile_review_priority_score_mean": _rounded_mean(review_scores),
    }


def _numeric_feature_values(feature_maps: list[dict[str, float]], key: str) -> list[float]:
    """Return numeric feature values for one key."""
    values: list[float] = []
    for features in feature_maps:
        value = features.get(key)
        if isinstance(value, int | float):
            values.append(float(value))
    return values


def _rounded_mean(values: list[float]) -> float | None:
    """Return a rounded mean or None when no values are available."""
    if not values:
        return None
    return round(sum(values) / len(values), 6)


def _subtype_differential_from_matrix(matrix: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build differential support levels from ROI evidence rows."""
    subtype_fields = {
        "adenocarcinoma": "adenocarcinoma_support",
        "squamous_cell_carcinoma": "squamous_support",
        "small_cell_carcinoma": "small_cell_support",
    }
    differential = []
    for subtype, field_name in subtype_fields.items():
        supporting_regions = [row["region_id"] for row in matrix if row.get(field_name) == "supportive"]
        equivocal_regions = [row["region_id"] for row in matrix if row.get(field_name) == "equivocal"]
        absent_regions = [row["region_id"] for row in matrix if row.get(field_name) == "absent"]
        differential.append(
            {
                "subtype": subtype,
                "support_level": _matrix_support_level(supporting_regions, equivocal_regions),
                "supporting_regions": supporting_regions,
                "equivocal_regions": equivocal_regions,
                "absent_regions": absent_regions,
            }
        )
    differential.append(
        {
            "subtype": "other_or_indeterminate",
            "support_level": "low" if matrix and all(not row.get("key_morphology") for row in matrix) else "none",
            "supporting_regions": [],
            "equivocal_regions": [row["region_id"] for row in matrix if row.get("nsclc_support") == "equivocal"],
            "absent_regions": [],
        }
    )
    return sorted(
        differential,
        key=lambda item: (_support_level_rank(item["support_level"]), len(item["supporting_regions"])),
        reverse=True,
    )


def _matrix_support_level(supporting_regions: list[str], equivocal_regions: list[str]) -> str:
    """Map matrix row counts to a support label."""
    if len(supporting_regions) >= 2:
        return "moderate"
    if len(supporting_regions) == 1:
        return "low"
    if equivocal_regions:
        return "equivocal"
    return "none"


def _support_level_rank(level: str) -> int:
    """Rank report support labels for sorting."""
    return {
        "moderate": 4,
        "low": 3,
        "equivocal": 2,
        "none": 1,
    }.get(level, 0)


def _most_likely_subtype_from_differential(differential: list[dict[str, Any]]) -> str | None:
    """Return the strongest subtype name from a differential list."""
    for item in differential:
        if item["support_level"] in {"moderate", "low"}:
            return item["subtype"]
    return None


def _subtype_confidence_from_matrix(matrix: list[dict[str, Any]], most_likely_subtype: str | None) -> str:
    """Return a conservative confidence label for a matrix-only subtype direction."""
    if not most_likely_subtype:
        return "uncertain"
    field_name = _subtype_matrix_field(most_likely_subtype)
    supporting_count = sum(1 for row in matrix if row.get(field_name) == "supportive")
    if supporting_count >= 2:
        return "low-to-moderate"
    if supporting_count == 1:
        return "low"
    return "uncertain"


def _subtype_supporting_morphology_from_matrix(
    matrix: list[dict[str, Any]],
    most_likely_subtype: str | None,
) -> list[str]:
    """Collect support snippets from matrix rows."""
    field_name = _subtype_matrix_field(most_likely_subtype)
    return _dedupe(
        item
        for row in matrix
        if row.get(field_name) == "supportive"
        for item in row.get("key_morphology", [])
    )[:6]


def _subtype_contradicting_morphology_from_matrix(
    matrix: list[dict[str, Any]],
    most_likely_subtype: str | None,
) -> list[str]:
    """Collect absent alternative morphology from matrix rows."""
    alternative_fields = [
        ("adenocarcinoma", "adenocarcinoma_support"),
        ("squamous_cell_carcinoma", "squamous_support"),
        ("small_cell_carcinoma", "small_cell_support"),
    ]
    return _dedupe(
        f"{row['region_id']}: {subtype} absent"
        for row in matrix
        for subtype, field_name in alternative_fields
        if subtype != most_likely_subtype and row.get(field_name) == "absent"
    )[:6]


def _subtype_matrix_field(subtype: str | None) -> str:
    """Return matrix field name for a subtype."""
    return {
        "adenocarcinoma": "adenocarcinoma_support",
        "squamous_cell_carcinoma": "squamous_support",
        "small_cell_carcinoma": "small_cell_support",
    }.get(subtype or "", "adenocarcinoma_support")


def _focused_reinspection_performed(state: AgentState) -> list[dict[str, str]]:
    """List focused reinspection attempts recorded in state."""
    attempts = []
    for attempt_key in state.inspections:
        if not attempt_key.startswith("reinspect:"):
            continue
        _, region_id, strategy = attempt_key.split(":", maxsplit=2)
        attempts.append(
            {
                "region_id": region_id,
                "inspection_strategy": strategy,
                "attempt_key": attempt_key,
            }
        )
    return attempts


def _subtype_remaining_uncertainty(
    *,
    inspections: list[PatchInspectionResult],
    matrix: list[dict[str, Any]],
    most_likely_subtype: str | None,
    subtype_impression: dict[str, Any] | None,
) -> list[str]:
    """Summarize unresolved subtype decision limits."""
    uncertainties = [
        "IHC and human pathologist review are required for final lung tumor subtype diagnosis."
    ]
    distinct_regions = {inspection.region_id for inspection in inspections}
    if len(distinct_regions) < 3:
        uncertainties.append("Fewer than 3 distinct target ROIs have concordant subtype inspection.")
    if subtype_impression is None:
        uncertainties.append("Inspected ROIs do not yet provide enough concordant subtype-discriminating morphology.")
    if most_likely_subtype == "adenocarcinoma" and any(
        row.get("mucin_or_lumina") != "present" for row in matrix
    ):
        uncertainties.append("Mucin/luminal features are not definitively present in every inspected ROI.")
    if most_likely_subtype == "squamous_cell_carcinoma" and any(
        row.get("keratinization_or_bridges") != "present" for row in matrix
    ):
        uncertainties.append("Keratinization/intercellular bridges are not definitively present in every inspected ROI.")
    if most_likely_subtype == "small_cell_carcinoma" and any(
        row.get("nuclear_molding_or_crush") != "present" for row in matrix
    ):
        uncertainties.append("Small-cell nuclear molding/crush features are not definitive in every inspected ROI.")
    if any(row.get("uncertainty") in {"moderate", "high"} or row.get("confidence", 0.0) < 0.65 for row in matrix):
        uncertainties.append("At least one inspected ROI remains moderate/high uncertainty or below confidence threshold.")
    return _dedupe(uncertainties)


def _is_subtype_differential_query(query: str) -> bool:
    """Return whether the query asks for lung tumor type/subtype differential."""
    text = query.lower()
    return any(
        term in text
        for term in (
            "tumor type",
            "tumour type",
            "subtype",
            "adenocarcinoma",
            "squamous",
            "small cell",
        )
    )


def _adenocarcinoma_support_score(text: str) -> float:
    """Heuristic support score for adenocarcinoma-like morphology."""
    score = 0.0
    if "most consistent with lung adenocarcinoma" in text or "most consistent with adenocarcinoma" in text:
        score += 2.3
    elif "adenocarcinoma" in text:
        score += 1.2
    if "lean toward adenocarcinoma" in text or "leans toward adenocarcinoma" in text:
        score += 1.0
    if any(term in text for term in ("gland-forming", "glandular", "gland-like", "acinar", "papillary", "lepidic")):
        score += 0.9
    if any(term in text for term in ("lumina", "lumen", "luminal", "columnar", "cuboidal")):
        score += 0.5
    if "mucin" in text and not any(term in text for term in ("no mucin", "lack of mucin", "absence of mucin")):
        score += 0.4
    return score


def _squamous_support_score(text: str) -> float:
    """Heuristic support score for squamous carcinoma morphology."""
    if _mentions_absent_squamous(text):
        return 0.0
    score = 0.0
    if "most consistent with squamous" in text or "squamous cell carcinoma favored" in text:
        score += 1.5
    if _positive_feature_present(
        text,
        positives=("keratinization", "keratin pearl", "intercellular bridge", "squamous nest"),
        negatives=("no keratin", "lack of keratin", "absence of keratin", "no intercellular", "no overt keratin"),
    ):
        score += 1.2
    return score


def _small_cell_support_score(text: str) -> float:
    """Heuristic support score for small cell carcinoma morphology."""
    if _mentions_absent_small_cell(text):
        return 0.0
    score = 0.0
    if "most consistent with small cell" in text or "small cell carcinoma favored" in text:
        score += 1.5
    if _positive_feature_present(
        text,
        positives=("small blue", "nuclear molding", "crush artifact", "high mitotic", "high n:c"),
        negatives=("no small blue", "no nuclear molding", "no crush", "minimal nuclear molding"),
    ):
        score += 1.2
    return score


def _other_subtype_support_score(text: str) -> float:
    """Heuristic support score for other/indeterminate carcinoma morphology."""
    score = 0.0
    if "large cell carcinoma" in text:
        score += 0.8
    if "poorly differentiated" in text:
        score += 0.5
    if "indeterminate" in text:
        score += 0.5
    return score


def _positive_feature_present(text: str, *, positives: tuple[str, ...], negatives: tuple[str, ...]) -> bool:
    """Return true when a positive morphology cue appears without local negating phrases."""
    return any(term in text for term in positives) and not any(term in text for term in negatives)


def _subtype_support_items(items: list[str], *, include_terms: list[str]) -> list[str]:
    """Keep subtype-relevant support snippets for the report."""
    selected: list[str] = []
    for item in items:
        lowered = item.lower()
        if not any(term in lowered for term in include_terms):
            continue
        if _subtype_support_item_is_limitation(lowered):
            prefix = re.split(r";| -- | - |, but|; however", item, maxsplit=1)[0].strip()
            prefix_l = prefix.lower()
            if (
                prefix
                and prefix != item
                and any(term in prefix_l for term in include_terms)
                and not _subtype_support_item_is_limitation(prefix_l)
            ):
                selected.append(prefix)
            continue
        selected.append(item)
    return selected[:4] if selected else items[:2]


def _subtype_support_item_is_limitation(text: str) -> bool:
    """Return whether a would-be support line is mainly a limitation/absence statement."""
    stripped = text.strip()
    return stripped.startswith(("no ", "lack ", "lacks ", "absence ")) or any(
        term in stripped
        for term in (
            " insufficient ",
            "not definitive",
            "not visualized",
            "prevents confident",
            "lack of definitive",
        )
    )


def _mentions_subtype_alternative(text: str, top_subtype: str) -> bool:
    """Return whether a contradiction line argues against a competing subtype."""
    lowered = text.lower()
    if top_subtype != "squamous_cell_carcinoma" and any(
        term in lowered for term in ("squamous", "keratin", "intercellular bridge")
    ):
        return True
    if top_subtype != "small_cell_carcinoma" and any(
        term in lowered for term in ("small cell", "small blue", "nuclear molding", "crush artifact")
    ):
        return True
    if top_subtype != "adenocarcinoma" and any(
        term in lowered for term in ("adenocarcinoma", "gland", "acinar", "mucin")
    ):
        return True
    return False


def _mentions_top_subtype_limitation(text: str, top_subtype: str) -> bool:
    """Return whether a contradiction line states a limitation for the chosen subtype."""
    lowered = text.lower()
    if top_subtype == "adenocarcinoma":
        return any(term in lowered for term in ("mucin", "gland formation", "glandular"))
    if top_subtype == "squamous_cell_carcinoma":
        return any(term in lowered for term in ("keratin", "intercellular bridge", "squamous"))
    if top_subtype == "small_cell_carcinoma":
        return any(term in lowered for term in ("small blue", "nuclear molding", "crush"))
    return "definitive" in lowered or "confirm" in lowered


def _subtype_support_level(score: float, regions: list[str]) -> str:
    """Map aggregate subtype score to a report-friendly support label."""
    if not regions or score <= 0:
        return "none"
    if len(regions) >= 2 and score >= 4.0:
        return "moderate"
    return "low"


def _query_relevant_hits(
    *,
    query: str,
    state: AgentState,
    hits: list[RegionSearchHit],
) -> list[RegionSearchHit]:
    """Filter Region Search hits to the user's original claim, excluding alternative searches."""
    target_queries = _target_search_query_set(query, state.browse_result)
    target_queries.update(
        _normalize_query_text(search_query)
        for search_query, role in state.search_roles.items()
        if role in {"primary", "competing_evidence"}
    )
    target_hits = [
        hit
        for hit in hits
        if _search_query_matches_target(hit.query, target_queries)
    ]
    if target_hits:
        return target_hits
    if not target_queries:
        return hits
    return []


def _query_relevant_inspections(
    *,
    query: str,
    inspections: list[PatchInspectionResult],
    target_hits: list[RegionSearchHit],
) -> list[PatchInspectionResult]:
    """Return all Patch Inspect results from this query-local AgentState.

    Each VQA question owns an independent AgentState, so every completed inspection
    already belongs to the current question. ``query`` and ``target_hits`` remain in
    the signature for compatibility; they must not filter local visual evidence.
    """
    del query, target_hits
    return list(inspections)


def _target_search_query_set(query: str, browse_result: BrowseResult | None) -> set[str]:
    """Return canonical search strings for the user claim."""
    targets = {_normalize_query_text(query)}
    targets.update(_normalize_query_text(item) for item in _candidate_search_queries(query, browse_result))
    return {item for item in targets if item}


def _search_query_matches_target(search_query: str, target_queries: set[str]) -> bool:
    """Return whether a stored Region Search query belongs to the user claim."""
    normalized = _normalize_query_text(search_query)
    if normalized in target_queries:
        return True
    search_terms = _query_terms(normalized)
    for target in target_queries:
        target_terms = _query_terms(target)
        if search_terms and target_terms and bool(search_terms & target_terms):
            return True
    return False


def _inspection_matches_query(inspection: PatchInspectionResult, query: str) -> bool:
    """Return whether an inspection is about the user's original claim."""
    inspection_terms = _query_terms(" ".join([inspection.claim, inspection.query, inspection.sub_query]))
    query_terms = _query_terms(" ".join(_candidate_search_queries(query, None)) or query)
    return bool(inspection_terms and query_terms and inspection_terms & query_terms)


def _normalize_query_text(value: str) -> str:
    """Normalize a search query for final-answer evidence filtering."""
    return " ".join(sorted(_query_terms(value)))


def _evidence_sufficient(
    *,
    query: str,
    state: AgentState,
    tool_confidence: float,
    cross_mag_consistency: float,
    positive_cross_mag_consistency: float,
    negative_cross_mag_consistency: float,
    required_distinct: int,
) -> bool:
    """Gate stopping based on a single distinct-ROI coverage standard.

    Unified standard (applies to every non-global query, not just subtype
    differentials): the loop may not declare evidence sufficient until it has
    locally inspected ``required_distinct`` distinct target ROIs. ``required_distinct``
    is supplied by :func:`_coverage_status`, which uses a frozen coverage anchor set for
    "predominant / whole-slide" questions so the requirement cannot collapse to one ROI
    when a later narrow search returns few target hits. This makes ``evidence_sufficient``
    entail ROI coverage: a single confident inspect can never end the loop early.
    """
    if _is_global_only_query(query):
        return state.browse_result is not None and tool_confidence >= 0.45
    target_hits = _query_relevant_hits(
        query=query,
        state=state,
        hits=[hit for results in state.search_results.values() for hit in results],
    )
    target_inspections = _query_relevant_inspections(
        query=query,
        inspections=list(state.inspections.values()),
        target_hits=target_hits,
    )
    distinct_inspected = len({inspection.region_id for inspection in target_inspections})
    if distinct_inspected < required_distinct:
        return False
    if _has_sufficient_verified_evidence(state, query=query) and positive_cross_mag_consistency >= 0.65:
        return True
    return _has_sufficient_negative_evidence(
        state,
        query=query,
        negative_cross_mag_consistency=negative_cross_mag_consistency,
    )


def _required_distinct_inspected_rois(target_hits: list[RegionSearchHit]) -> int:
    """Distinct target ROIs that must be inspected before evidence can be sufficient.

    Single source of truth for the coverage standard: ``min(3, inspectable ROIs)``
    with a floor of 1 so a slide that only exposes one inspectable ROI can still
    conclude after inspecting it.
    """
    available = len({hit.region_id for hit in target_hits if hit.linked_inspection_unit_ids})
    if available <= 1:
        return 1
    return min(3, available)


_GLOBAL_MAIN_TYPE_RE = re.compile(
    r"\b(?:predominant(?:ly)?|dominant(?:ly)?|overall|characteristic|primary|main)\b",
    re.IGNORECASE,
)
_DOMINANT_PATTERN_QUERY_RE = re.compile(
    r"\b(?:architectural\s+)?growth\s+pattern\b|\barchitectural\s+pattern\b",
    re.IGNORECASE,
)


def _is_dominant_pattern_query(query: str) -> bool:
    """Return whether the answer requires comparing architecture over sampled area."""
    return bool(_DOMINANT_PATTERN_QUERY_RE.search(query))


def _state_has_dominant_pattern_query(state: AgentState) -> bool:
    """Infer the query contract for helpers that only receive AgentState."""
    return any(
        _is_dominant_pattern_query(inspection.query)
        for inspection in state.inspections.values()
    )


def _is_global_main_type_query(query: str) -> bool:
    """Return whether the question asks for a whole-slide predominant/main morphology.

    For these questions the set of ROIs available for coverage must not be decided by a
    single narrow search's target hits; it is anchored to a frozen coverage anchor set.
    """
    return bool(_GLOBAL_MAIN_TYPE_RE.search(query))


def _roi_is_inspectable(database: WSIStaticDatabase, region_id: str) -> bool:
    """Return whether an ROI exists in the index and exposes linked inspection units."""
    for record in database.region_caption_index:
        if record.region_id == region_id:
            return bool(record.linked_inspection_unit_ids)
    return False


def _coverage_anchor_roi_ids(
    query: str,
    state: AgentState,
    database: WSIStaticDatabase,
) -> list[str]:
    """Build and freeze the ROI coverage anchor set for whole-slide main-type questions.

    The anchor set is the deduplicated union of Browse-suggested inspectable ROIs and the
    inspectable ROIs returned by the initial neutral (primary) retrieval. It is computed
    once the initial retrieval exists and then frozen on ``state`` so later competing or
    alternative searches can add evidence but never shrink required coverage.
    """
    if state.coverage_anchor_roi_ids is not None:
        return state.coverage_anchor_roi_ids
    has_primary_search = any(
        state.search_roles.get(search_query, "primary") == "primary"
        for search_query in state.search_results
    )
    if not has_primary_search:
        return []
    anchors: list[str] = []
    if state.browse_result is not None:
        for roi_id in state.browse_result.suggested_roi_ids:
            if _roi_is_inspectable(database, roi_id):
                anchors.append(roi_id)
    for search_query, hits in state.search_results.items():
        if state.search_roles.get(search_query, "primary") != "primary":
            continue
        for hit in hits:
            if hit.linked_inspection_unit_ids:
                anchors.append(hit.region_id)
    frozen = _dedupe(anchors)[:6]
    state.coverage_anchor_roi_ids = frozen
    return frozen


def _required_target_rois(
    query: str,
    state: AgentState,
    database: WSIStaticDatabase,
    target_hits: list[RegionSearchHit],
) -> int:
    """Return required distinct inspected ROIs, robust to narrow-search collapse.

    Base requirement follows the retrieved target hits. For whole-slide main-type
    questions the requirement is additionally floored by the frozen coverage anchor set
    (``min(3, anchors)``) so a later narrow competitive search cannot reduce coverage to
    a single ROI.
    """
    base = _required_distinct_inspected_rois(target_hits)
    if _is_global_main_type_query(query):
        anchors = _coverage_anchor_roi_ids(query, state, database)
        if anchors:
            base = max(base, min(3, len(anchors)))
    return base


def _coverage_status(
    query: str,
    state: AgentState,
    database: WSIStaticDatabase,
) -> tuple[int, int, bool]:
    """Return (distinct_target_rois, required_target_rois, coverage_complete).

    This is the auditable, quality-independent ROI coverage gate for the terminal
    FINISH action. Global-only questions are covered by slide-level browse alone.
    """
    if _is_global_only_query(query):
        complete = state.browse_result is not None
        return (0, 0, complete)
    hits = [hit for results in state.search_results.values() for hit in results]
    target_hits = _query_relevant_hits(query=query, state=state, hits=hits)
    target_inspections = _query_relevant_inspections(
        query=query,
        inspections=list(state.inspections.values()),
        target_hits=target_hits,
    )
    distinct = len({inspection.region_id for inspection in target_inspections})
    required = _required_target_rois(query, state, database, target_hits)
    return distinct, required, distinct >= required


def _overall_uncertainty(inspections: list[PatchInspectionResult], hits: list[RegionSearchHit]) -> str:
    """Summarize current uncertainty label."""
    if inspections:
        if any(inspection.uncertainty == "high" for inspection in inspections):
            return "high"
        if any(inspection.uncertainty == "moderate" for inspection in inspections):
            return "moderate"
        return "low"
    if hits:
        return "moderate"
    return "high"


_FAMILY_STRONG_TERMS: dict[MorphologyEvidenceFamily, tuple[str, ...]] = {
    MorphologyEvidenceFamily.KERATINIZING_ARCHITECTURE: (
        "keratin pearl",
        "unequivocal keratinization",
        "intercellular bridge",
    ),
    MorphologyEvidenceFamily.GLANDULAR_ACINAR_ARCHITECTURE: (
        "true malignant gland",
        "malignant glandular lumen",
        "gland formation",
        "acinar organization",
        "acinar architecture",
        "intracytoplasmic mucin",
        "luminal mucin",
    ),
    MorphologyEvidenceFamily.PAPILLARY_ARCHITECTURE: (
        "fibrovascular core",
    ),
    MorphologyEvidenceFamily.LEPIDIC_ARCHITECTURE: (
        "lepidic growth",
        "growing along pre-existing alveolar",
        "growth along pre-existing alveolar",
    ),
    MorphologyEvidenceFamily.SMALL_BLUE_CELL_HIGH_GRADE_PATTERN: (
        "small malignant cells",
        "scant cytoplasm",
        "nuclear molding",
        "finely granular chromatin",
        "inconspicuous nucleoli",
        "brisk mitotic",
        "brisk apoptotic",
    ),
}

_FAMILY_WEAK_TERMS: dict[MorphologyEvidenceFamily, tuple[str, ...]] = {
    MorphologyEvidenceFamily.KERATINIZING_ARCHITECTURE: (
        "dense eosinophilic cytoplasm",
        "eosinophilic debris",
        "possible keratin",
        "dyskeratos",
        "solid tumor nests",
    ),
    MorphologyEvidenceFamily.GLANDULAR_ACINAR_ARCHITECTURE: (
        "gland-like",
        "possible gland",
        "pseudolumen",
        "pseudolumina",
        "tissue cleft",
        "round spaces",
    ),
    MorphologyEvidenceFamily.PAPILLARY_ARCHITECTURE: (
        "possible papillary",
        "tissue fold",
        "floating tumor fragment",
        "micropapillary",
    ),
    MorphologyEvidenceFamily.LEPIDIC_ARCHITECTURE: (
        "reactive pneumocyte",
        "alveolar lining",
        "possible lepidic",
        "preserved alveolar",
    ),
    MorphologyEvidenceFamily.SMALL_BLUE_CELL_HIGH_GRADE_PATTERN: (
        "high n:c",
        "high nuclear-to-cytoplasmic",
        "small blue cells",
        "crush artifact",
        "nuclear crowding",
        "basaloid",
    ),
}

_FAMILY_DIAGNOSTIC_TERMS: dict[MorphologyEvidenceFamily, tuple[str, ...]] = {
    MorphologyEvidenceFamily.KERATINIZING_ARCHITECTURE: ("squamous", "keratin"),
    MorphologyEvidenceFamily.GLANDULAR_ACINAR_ARCHITECTURE: (
        "adenocarcinoma",
        "glandular differentiation",
        "gland-forming",
    ),
    MorphologyEvidenceFamily.PAPILLARY_ARCHITECTURE: ("papillary", "micropapillary"),
    MorphologyEvidenceFamily.LEPIDIC_ARCHITECTURE: ("lepidic",),
    MorphologyEvidenceFamily.SMALL_BLUE_CELL_HIGH_GRADE_PATTERN: (
        "small cell carcinoma",
        "small-cell carcinoma",
        "sclc",
    ),
}

_FAMILY_QUERY_TERMS: dict[MorphologyEvidenceFamily, tuple[str, ...]] = {
    MorphologyEvidenceFamily.KERATINIZING_ARCHITECTURE: (
        "keratin",
        "squamous",
        "intercellular bridge",
    ),
    MorphologyEvidenceFamily.GLANDULAR_ACINAR_ARCHITECTURE: (
        "gland",
        "glandular",
        "acinar",
        "mucin",
        "adenocarcinoma",
    ),
    MorphologyEvidenceFamily.PAPILLARY_ARCHITECTURE: ("papillary", "micropapillary"),
    MorphologyEvidenceFamily.LEPIDIC_ARCHITECTURE: ("lepidic",),
    MorphologyEvidenceFamily.SMALL_BLUE_CELL_HIGH_GRADE_PATTERN: (
        "small cell",
        "small-cell",
        "sclc",
        "small blue cell",
        "nuclear molding",
    ),
}


def _derive_morphology_evidence_needs(
    *,
    query: str,
    state: AgentState,
    database: WSIStaticDatabase,
) -> list[MorphologyEvidenceNeed]:
    """Derive evidence-family needs from the question and verified evidence, never scores."""
    inspections = list(state.inspections.values())
    inspected_ids = {inspection.region_id for inspection in inspections}
    searchable = any(
        record.region_id not in inspected_ids and bool(record.linked_inspection_unit_ids)
        for record in database.region_caption_index
    )
    if not searchable:
        return []

    question_text = re.split(r"\boptions?\s*:", query, flags=re.IGNORECASE)[0]
    direct_family = infer_direct_query_evidence_family(question_text)
    full_query = query.lower()
    evidence_text = _inspection_text(inspections)
    confirmed_text = " ".join(_confirmed_visual_evidence(inspections)).lower()
    has_confirmed_malignancy = any(
        term in confirmed_text
        for term in ("malignant", "carcinoma", "tumor epitheli", "neoplastic")
    )
    classification_relevant = has_confirmed_malignancy and any(
        term in question_text.lower()
        for term in ("histologic", "classification", "tumor type", "subtype", "diagnosis")
    )
    searched_families = {
        hit.target_evidence_family
        for results in state.search_results.values()
        for hit in results
        if hit.target_evidence_family is not None
    }

    needs: list[MorphologyEvidenceNeed] = []
    for family in MorphologyEvidenceFamily:
        status = _morphology_family_status(family, inspections)
        if status in {
            MorphologyEvidenceStatus.CONFIRMED_PRESENT,
            MorphologyEvidenceStatus.ADEQUATELY_EXCLUDED,
        }:
            continue
        relevance_reason = ""
        priority = 0.0
        if direct_family == family:
            relevance_reason = "The user directly asks for this morphology evidence."
            priority = 1.0
        elif _family_has_conflict(family, inspections):
            relevance_reason = "Current inspected regions contain conflicting or confounded findings."
            priority = 0.9
        elif any(term in evidence_text for term in _FAMILY_DIAGNOSTIC_TERMS[family]):
            relevance_reason = "This evidence is required to resolve a current diagnostic hypothesis."
            priority = 0.8
        elif any(term in evidence_text for term in _FAMILY_WEAK_TERMS[family]):
            relevance_reason = "Only weak or incomplete morphology has been observed."
            priority = 0.8
        elif classification_relevant:
            relevance_reason = "This is a discriminating morphology gap for the current classification question."
            priority = 0.7
        elif any(term in full_query for term in _FAMILY_QUERY_TERMS[family]):
            relevance_reason = "A question option or differential makes this morphology potentially discriminating."
            priority = 0.4
        if not relevance_reason:
            continue
        if family in searched_families and not _has_uninspected_hit_for_family(state, family):
            continue
        spec = morphology_search_spec(family)
        needs.append(
            MorphologyEvidenceNeed(
                family=family,
                status=status,
                relevance_reason=relevance_reason,
                missing_verification_targets=_missing_verification_targets(
                    family,
                    inspections,
                    list(spec["verification_targets"]),
                ),
                recommended_search_query=str(spec["search_query"]),
                priority=priority,
            )
        )
    return sorted(needs, key=lambda need: (-need.priority, need.family.value))


def _morphology_family_status(
    family: MorphologyEvidenceFamily,
    inspections: list[PatchInspectionResult],
) -> MorphologyEvidenceStatus:
    """Classify one evidence family from PatchInspect output only."""
    if not inspections:
        return MorphologyEvidenceStatus.NOT_ASSESSED
    adequate = [
        inspection
        for inspection in inspections
        if inspection.image_quality not in {"poor", "not_assessable"}
        and inspection.verification_status != "not_assessable"
    ]
    text_by_inspection = [
        _one_inspection_text(inspection)
        for inspection in adequate
    ]
    strong_by_inspection = [
        _family_strongly_confirmed(family, text, inspection)
        for text, inspection in zip(text_by_inspection, adequate)
    ]
    negative_by_inspection = [
        _family_explicitly_not_seen(family, text)
        for text in text_by_inspection
    ]
    if any(strong_by_inspection) and any(negative_by_inspection):
        return MorphologyEvidenceStatus.CONFLICTING
    if any(strong_by_inspection):
        return MorphologyEvidenceStatus.CONFIRMED_PRESENT
    all_text = " ".join(text_by_inspection)
    if _family_has_conflict(family, inspections):
        return MorphologyEvidenceStatus.CONFLICTING
    if any(term in all_text for term in _FAMILY_WEAK_TERMS[family]):
        return MorphologyEvidenceStatus.PARTIALLY_SUPPORTED
    if len({inspection.region_id for inspection in adequate}) >= 2 and negative_by_inspection and all(
        negative_by_inspection
    ):
        return MorphologyEvidenceStatus.ADEQUATELY_EXCLUDED
    if not adequate and inspections:
        return MorphologyEvidenceStatus.INSUFFICIENT_QUALITY
    return MorphologyEvidenceStatus.NOT_ASSESSED


def _family_strongly_confirmed(
    family: MorphologyEvidenceFamily,
    text: str,
    inspection: PatchInspectionResult,
) -> bool:
    """Apply family-specific strong-evidence requirements to verified local observations."""
    if inspection.verification_status != "verified" or inspection.visual_support != "supported":
        return False
    positive_terms = [
        term for term in _FAMILY_STRONG_TERMS[family] if _positive_term_present(text, term)
    ]
    if family == MorphologyEvidenceFamily.PAPILLARY_ARCHITECTURE:
        return bool(positive_terms) and any(
            term in text for term in ("malignant epithelial lining", "malignant epithelium")
        ) and not any(term in text for term in ("tissue fold", "floating tumor fragment"))
    if family == MorphologyEvidenceFamily.LEPIDIC_ARCHITECTURE:
        return bool(positive_terms) and "preserved alveolar" in text and any(
            term in text for term in ("atypical epithelial", "malignant epithelial")
        ) and "reactive pneumocyte" not in text
    if family == MorphologyEvidenceFamily.SMALL_BLUE_CELL_HIGH_GRADE_PATTERN:
        return len(set(positive_terms)) >= 3
    return bool(positive_terms)


def _family_explicitly_not_seen(family: MorphologyEvidenceFamily, text: str) -> bool:
    return any(
        re.search(rf"\b(?:no|not|without|absent|lacks?)\b[^.;]{{0,45}}{re.escape(term)}", text)
        for term in _FAMILY_STRONG_TERMS[family]
    )


def _positive_term_present(text: str, term: str) -> bool:
    if term not in text:
        return False
    return not bool(
        re.search(rf"\b(?:no|not|without|absent|lacks?)\b[^.;]{{0,45}}{re.escape(term)}", text)
    )


def _family_has_conflict(
    family: MorphologyEvidenceFamily,
    inspections: list[PatchInspectionResult],
) -> bool:
    texts = [_one_inspection_text(inspection) for inspection in inspections]
    has_positive = any(
        any(_positive_term_present(text, term) for term in _FAMILY_STRONG_TERMS[family])
        for text in texts
    )
    has_negative = any(_family_explicitly_not_seen(family, text) for text in texts)
    if has_positive and has_negative:
        return True
    all_text = " ".join(texts)
    conflict_pairs = {
        MorphologyEvidenceFamily.KERATINIZING_ARCHITECTURE: (
            ("possible keratin", "necrotic"),
            ("keratinization", "eosinophilic debris"),
        ),
        MorphologyEvidenceFamily.GLANDULAR_ACINAR_ARCHITECTURE: (
            ("gland-like", "pseudolumen"),
            ("possible gland", "tissue cleft"),
        ),
        MorphologyEvidenceFamily.PAPILLARY_ARCHITECTURE: (
            ("papillary", "tissue fold"),
            ("papillary", "floating tumor fragment"),
        ),
        MorphologyEvidenceFamily.LEPIDIC_ARCHITECTURE: (
            ("lepidic", "reactive pneumocyte"),
        ),
        MorphologyEvidenceFamily.SMALL_BLUE_CELL_HIGH_GRADE_PATTERN: (
            ("small blue cells", "lymphocytes"),
            ("small blue cells", "basaloid"),
        ),
    }
    return any(first in all_text and second in all_text for first, second in conflict_pairs[family])


def _inspection_text(inspections: list[PatchInspectionResult]) -> str:
    return " ".join(_one_inspection_text(inspection) for inspection in inspections)


def _one_inspection_text(inspection: PatchInspectionResult) -> str:
    return " ".join(
        [
            *inspection.architecture_findings,
            *inspection.fine_morphology_findings,
            *inspection.morphology_findings,
            *inspection.cellular_findings,
            *inspection.supporting_claims,
            *inspection.contradicting_claims,
        ]
    ).lower()


def _confirmed_visual_evidence(inspections: list[PatchInspectionResult]) -> list[str]:
    return _dedupe(
        item
        for inspection in inspections
        if inspection.verification_status in {"verified", "contradicted"}
        for item in [
            *inspection.architecture_findings,
            *inspection.fine_morphology_findings,
            *inspection.supporting_claims,
            *inspection.contradicting_claims,
        ]
        if item
    )


def _current_diagnostic_hypotheses(inspections: list[PatchInspectionResult]) -> list[str]:
    return _dedupe(
        claim
        for inspection in inspections
        for claim in inspection.supporting_claims
        if any(
            term in claim.lower()
            for term in ("carcinoma", "adenocarcinoma", "squamous", "small cell", "neoplasm")
        )
    )


def _missing_verification_targets(
    family: MorphologyEvidenceFamily,
    inspections: list[PatchInspectionResult],
    targets: list[str],
) -> list[str]:
    text = _inspection_text(inspections)
    return [target for target in targets if target.lower() not in text]


def _has_uninspected_hit_for_family(
    state: AgentState,
    family: MorphologyEvidenceFamily,
) -> bool:
    inspected_ids = {inspection.region_id for inspection in state.inspections.values()}
    return any(
        hit.target_evidence_family == family
        and hit.region_id not in inspected_ids
        and bool(hit.linked_inspection_unit_ids)
        for results in state.search_results.values()
        for hit in results
    )


def _no_new_evidence_last_step(state: AgentState) -> bool:
    if not state.trace:
        return False
    last = state.trace[-1]
    if last.get("action") == "region_search":
        query = str(last.get("input", {}).get("query") or "")
        return bool(query) and not state.search_results.get(query)
    if last.get("action") == "patch_inspect":
        attempt_key = str(last.get("input", {}).get("attempt_key") or "")
        inspection = state.inspections.get(attempt_key)
        return bool(inspection and inspection.verification_status == "not_assessable")
    return False


def _ranked_uninspected_hits(state: AgentState) -> list[RegionSearchHit]:
    """Return uninspected hits, preferring spatially independent real ROI boxes."""
    inspected_region_ids = {inspection.region_id for inspection in state.inspections.values()}
    known_boxes = _region_bboxes_for_state(state)
    inspected_boxes = [
        known_boxes[region_id]
        for region_id in inspected_region_ids
        if region_id in known_boxes
    ]
    hits = [
        hit
        for results in state.search_results.values()
        for hit in results
        if hit.region_id not in inspected_region_ids and hit.linked_inspection_unit_ids
    ]
    def rank(hit: RegionSearchHit) -> tuple[bool, float]:
        overlaps_existing = bool(
            hit.level0_bbox is not None
            and any(_bbox_iou(hit.level0_bbox, bbox) >= 0.5 for bbox in inspected_boxes)
        )
        return (not overlaps_existing, hit.score)

    hits.sort(key=rank, reverse=True)
    return hits


def _morphology_evidence_search_candidates(
    *,
    state: AgentState,
    context: Stage2ToolContext,
    metrics: ReflectionMetrics,
    max_candidates: int,
) -> list[CandidateAction]:
    """Translate structured unresolved evidence needs into ordinary RegionSearch actions."""
    if (
        max_candidates <= 0
        or metrics.evidence_sufficient
        or not metrics.needs_new_region_search
        or _ranked_uninspected_hits(state)
        or state.browse_result is None
        or not state.inspections
        or not any(
            state.search_roles.get(search_query, "primary") == "primary"
            for search_query in state.search_results
        )
    ):
        return []
    inspected_ids = {inspection.region_id for inspection in state.inspections.values()}
    if not any(
        record.region_id not in inspected_ids and bool(record.linked_inspection_unit_ids)
        for record in context.database.region_caption_index
    ):
        return []
    searched_families = {
        hit.target_evidence_family
        for results in state.search_results.values()
        for hit in results
        if hit.target_evidence_family is not None
    }
    output: list[CandidateAction] = []
    for need in sorted(
        metrics.morphology_evidence_needs,
        key=lambda item: (-item.priority, item.family.value),
    ):
        if need.status in {
            MorphologyEvidenceStatus.CONFIRMED_PRESENT,
            MorphologyEvidenceStatus.ADEQUATELY_EXCLUDED,
        }:
            continue
        if need.family in searched_families:
            continue
        output.append(
            CandidateAction(
                action_id=f"search:evidence_family:{need.family.value}",
                tool_name="region_search",
                arguments={
                    "query": need.recommended_search_query,
                    "target_evidence_family": need.family.value,
                },
                rationale=need.relevance_reason,
                expected_evidence=(
                    "Retrieve an uninspected region for PatchInspect verification of: "
                    + ", ".join(need.missing_verification_targets[:5])
                ),
                tags=["search", "evidence_gap", "morphology_evidence_family"],
                target_evidence_family=need.family.value,
            )
        )
        if len(output) >= max_candidates:
            break
    return output


def _has_pixel_grounded_evidence(state: AgentState) -> bool:
    """Return whether admissible pixel-grounded visual evidence exists.

    This is the ``|E^vis_t| > 0`` precondition of the finish gate. Only
    observations obtained by reading image pixels count: Patch Inspect
    results and query-visual Browse findings. Retrieval hits
    (``search_results``) and the query-independent static slide summary
    (``browse_result``) are navigation metadata, not visual evidence, and
    are deliberately excluded.
    """
    if state.inspections:
        return True
    return any(
        result.query_visual_called
        and bool(result.query_visual_findings or result.query_visual_answer)
        for result in state.browse_results.values()
    )


def _has_sufficient_query_visual(state: AgentState) -> bool:
    """Return whether a refreshed global visual observation explicitly supports answering."""
    return any(
        result.query_visual_called
        and result.query_visual_sufficiency == "sufficient"
        and result.query_visual_recommended_next_step == "answer"
        and bool(result.query_visual_findings or result.query_visual_answer)
        for result in state.browse_results.values()
    )


def _default_inspection_sub_query(query: str) -> str:
    """Default open sub-question for a rule-generated inspect candidate.

    The LLM planner may override this with a free-form ``sub_query``; when it does
    not (or in rule-only mode), Patch Inspect answers the user query verbatim.
    """
    return (query or "").strip()


def _search_role_from_action(action: AgentAction) -> str:
    """Classify searches so primary and competing evidence remain answer-relevant."""
    if action.action_id.startswith("search:alternative:"):
        return "exploratory_alternative"
    if action.action_id.startswith("search:competing:"):
        return "competing_evidence"
    return "primary"


def _needs_competing_evidence(state: AgentState, metrics: ReflectionMetrics) -> bool:
    """Trigger contrastive search only after inspected evidence becomes inconsistent."""
    inspections = list(state.inspections.values())
    if not inspections or metrics.evidence_sufficient:
        return False
    if metrics.option_conflict:
        return True
    if metrics.claim_polarity_status in {"mixed", "indeterminate"}:
        return True
    if any(inspection.supporting_claims and inspection.contradicting_claims for inspection in inspections):
        return True
    observed_polarities = {
        inspection.visual_support
        for inspection in inspections
        if inspection.visual_support != "not_assessable"
    }
    if "supported" in observed_polarities and ({"not_supported", "equivocal"} & observed_polarities):
        return True
    return (
        any(inspection.visual_support == "equivocal" for inspection in inspections)
        and metrics.cross_mag_consistency < 0.45
    )


def _option_discriminator_search_query(state: AgentState) -> str:
    """Build a deterministic top-two morphology query from structured findings."""
    aggregation = _aggregate_roi_evidence(
        list(state.inspections.values()),
        region_bboxes=_region_bboxes_for_state(state),
        dominant_pattern=_state_has_dominant_pattern_query(state),
    )
    generic_by_option = {
        item["option"]: item
        for item in aggregation["option_ranking"]
    }
    preferred = (
        aggregation["dominant_pattern_ranking"]
        if aggregation["dominant_pattern_ranking"]
        else aggregation["option_ranking"]
    )
    ranking = [
        generic_by_option[item["option"]]
        for item in preferred[:2]
        if item["option"] in generic_by_option
    ]
    if len(ranking) < 2:
        return ""
    sides: list[str] = []
    for item in ranking:
        candidates = [
            *item["positive_findings"],
            *item["negative_findings"],
        ]
        phrases = _dedupe(
            str(finding.get("morphology_basis") or finding.get("text") or "").strip()
            for finding in candidates
        )
        if phrases:
            sides.append(" / ".join(phrases[:2]))
    if len(sides) < 2:
        return ""
    return f"{sides[0]} versus {sides[1]}"[:240]


def _competing_evidence_summary(state: AgentState) -> list[dict[str, Any]]:
    """Render a compact evidence payload for dynamic hypothesis generation."""
    summary: list[dict[str, Any]] = []
    for inspection in list(state.inspections.values())[-5:]:
        summary.append(
            {
                "region_id": inspection.region_id,
                "visual_support": inspection.visual_support,
                "uncertainty": inspection.uncertainty,
                "image_quality": inspection.image_quality,
                "morphology": inspection.morphology_findings[:4],
                "supporting_claims": inspection.supporting_claims[:3],
                "contradicting_claims": inspection.contradicting_claims[:3],
                "option_assessments": {
                    option: assessment.model_dump(mode="json")
                    for option, assessment in inspection.option_assessments.items()
                },
            }
        )
    aggregation = _aggregate_roi_evidence(
        list(state.inspections.values()),
        region_bboxes=_region_bboxes_for_state(state),
        dominant_pattern=_state_has_dominant_pattern_query(state),
    )
    if aggregation["option_ranking"]:
        summary.append(
            {
                "structured_option_aggregation": {
                    "ranking": aggregation["option_ranking"][:2],
                    "dominant_pattern_ranking": aggregation["dominant_pattern_ranking"][:2],
                    "conflict_details": aggregation["conflict_details"],
                }
            }
        )
    return summary


def _inspection_attempt_key(action: AgentAction) -> str:
    """Return a stable key for one region inspection attempt."""
    if action.tool_name != "patch_inspect":
        return action.action_id or action.region_id
    strategy = _safe_action_id(action.inspection_strategy or "initial")
    if action.inspection_strategy:
        return f"reinspect:{action.region_id}:{strategy}"
    return action.region_id


def _alternative_search_query(query: str, state: AgentState) -> str:
    """Suggest an alternative query when claim entropy remains high."""
    if state.browse_result is not None:
        for direction in state.browse_result.available_search_directions:
            if direction and direction not in state.search_results:
                return direction
    for fallback in (
        "tumor epithelial",
        "necrosis",
        "desmoplastic stroma",
        "inflammation",
    ):
        if fallback not in state.search_results and fallback.lower() not in query.lower():
            return fallback
    return ""


def _planner_decision_to_dict(
    decision: PlannerDecision,
    *,
    step: int,
    pass_id: int,
    pass_objective: str,
) -> dict[str, Any]:
    """Serialize one planner decision for the Evidence Bank."""
    return {
        "step": step,
        "pass_id": pass_id,
        "pass_objective": pass_objective,
        "planner": decision.planner_name,
        "selected_action": asdict(decision.selected_action),
        "state_summary": asdict(decision.state_summary),
        "reflection_metrics": asdict(decision.reflection_metrics),
        "candidate_actions": [asdict(candidate) for candidate in decision.candidate_actions],
        "validator_status": decision.validator_status,
        "validator_message": decision.validator_message,
        "fallback_used": decision.fallback_used,
    }


_SPECIFIC_INITIAL_HYPOTHESIS_TERMS = (
    "adenocarcinoma",
    "squamous",
    "small cell",
    "neuroendocrine",
    "acinar",
    "gland",
    "glandular",
    "gland-forming",
    "papillary",
    "micropapillary",
    "lepidic",
    "bronchioloalveolar",
    "cribriform",
    "solid",
    "nested",
    "keratinizing",
    "mucinous",
    "spindle",
    "sarcomatoid",
    "high-grade",
    "poorly differentiated",
    "moderately differentiated",
    "well differentiated",
    "necrosis",
)


# Positive schema for hypothesis-neutral initial retrieval. A generated phrase is
# admissible only when every informative token is either a neutral concept below or a
# morphology word the user's own question already contains. This replaces the previous
# finite morphology blacklist so a novel discriminator/differential/subtype term the
# question never mentioned is rejected regardless of whether it was enumerated in advance.
_NEUTRAL_INITIAL_CONCEPT_TERMS = {
    "representative",
    "lesional",
    "lesion",
    "tumor",
    "tumour",
    "tumor_rich",
    "rich",
    "spatially",
    "spatial",
    "distinct",
    "architecture",
    "architectural",
    "cytology",
    "cytologic",
    "cytological",
    "stroma",
    "stromal",
    "interface",
    "heterogeneity",
    "heterogeneous",
    "viability",
    "viable",
    "quality",
    "analyzability",
    "tissue",
    "morphology",
    "morphologic",
    "morphological",
    "region",
    "regions",
    "coverage",
    "distribution",
    "context",
    "epithelial",
    "epithelium",
    "cellular",
    "cellularity",
    "artifact",
    "artifacts",
    "he",
    "h",
}

# Connective/structural tokens carry no morphology commitment and are always admissible.
_INITIAL_QUERY_CONNECTIVE_TERMS = {
    "a", "an", "and", "or", "of", "the", "with", "in", "on", "to", "for", "showing",
    "show", "shows", "that", "is", "are", "cell", "cells", "within", "across", "from",
    "between", "at", "by",
}


def _filter_noncommittal_initial_queries(query: str, queries: list[str]) -> list[str]:
    """Keep only hypothesis-neutral initial queries via a positive allowlist.

    Admissible tokens are neutral retrieval concepts, plain connectives, or any
    morphology word already present in the user's question. Any other informative
    token means the phrase introduced a discriminator/differential/subtype the
    question never named, so the whole phrase is dropped (topped up later with
    neutral fallbacks). Competing-evidence queries are generated elsewhere and are
    intentionally not filtered, so discriminative terms remain available once local
    Patch Inspect evidence exists.
    """
    allowed = _NEUTRAL_INITIAL_CONCEPT_TERMS | _INITIAL_QUERY_CONNECTIVE_TERMS | _query_terms(query)
    output: list[str] = []
    for generated in queries:
        tokens = _query_terms(generated)
        introduced = [token for token in tokens if token not in allowed]
        if introduced:
            continue
        output.append(generated)
    return _dedupe(output)


def _neutral_initial_queries(query: str, browse_result: BrowseResult | None = None) -> list[str]:
    """Return broad initial searches; named morphology is preserved only when user-specified."""
    if _is_global_only_query(query):
        return [
            "whole-slide tissue coverage and analyzability",
            "spatial distribution of artifacts and representative tissue",
        ]
    question = query.lower()
    explicit_terms = [term for term in _SPECIFIC_INITIAL_HYPOTHESIS_TERMS if term in question]
    queries: list[str] = []
    if explicit_terms:
        queries.append(
            "representative lesional tissue showing " + " or ".join(explicit_terms[:2])
        )
    queries.extend(
        [
            "representative tumor-rich architecture and cytology",
            "spatially distinct tumor-rich morphology",
            "tumor-stroma interface and architectural heterogeneity",
        ]
    )
    return _dedupe(queries)[:4]


def _candidate_search_queries(query: str, browse_result: BrowseResult | None) -> list[str]:
    """Return generic legacy retrieval aliases without subtype-specific expansion."""
    query_l = query.lower()
    phrase_map = [
        ("tumor type", "tumor epithelial"),
        ("tumour type", "tumor epithelial"),
        ("subtype", "tumor epithelial"),
        ("carcinoma", "tumor epithelial"),
        ("necrotic", "necrosis"),
        ("necrosis", "necrosis"),
        ("epithelial", "tumor epithelial"),
        ("tumor", "tumor epithelial"),
        ("desmoplastic", "desmoplastic stroma"),
        ("stroma", "stroma"),
        ("fibrosis", "fibrosis"),
        ("inflammation", "inflammation"),
        ("lymphocyte", "lymphocytic inflammation"),
        ("hemorrhage", "hemorrhage"),
        ("blood", "blood hemorrhage"),
        ("artifact", "artifact"),
    ]
    queries = [canonical for needle, canonical in phrase_map if needle in query_l]
    if browse_result is not None and not queries and not _is_global_only_query(query):
        queries.extend(browse_result.available_search_directions[:2])
    return _dedupe(queries)


def _sanitize_generated_queries(raw_queries: Any, *, limit: int) -> list[str]:
    """Normalize LLM-generated search text and reject non-H&E leakage."""
    if not isinstance(raw_queries, list):
        return []
    forbidden = (
        "immunohistochemistry",
        "ihc",
        "molecular",
        "mutation",
        "gene ",
        "staging",
        "treatment",
        "clinical history",
    )
    output: list[str] = []
    for value in raw_queries:
        text = " ".join(str(value or "").split()).strip(" -.;:")
        text = re.sub(r"^H\d+\s*[:.-]\s*", "", text, flags=re.IGNORECASE)
        if not text or len(text) > 180 or any(term in text.lower() for term in forbidden):
            continue
        output.append(text)
    return _dedupe(output)[:limit]


def _question_search_fallback(query: str) -> str:
    """Extract a compact question-only phrase when both LLM and legacy expansion are sparse."""
    text = query.strip()
    match = re.search(r"Question:\s*(.+?)(?:\n\n|$)", text, flags=re.IGNORECASE | re.DOTALL)
    if match:
        text = match.group(1)
    text = re.sub(r"\b(?:what|which|is|are|does|do|the|this|shown|slide)\b", " ", text, flags=re.IGNORECASE)
    text = " ".join(text.split()).strip(" ?.-")
    return text[:180] or "query-relevant H&E morphology"


def _is_global_only_query(query: str) -> bool:
    """Return whether the query can be answered by slide-level browse alone."""
    query_terms = _query_terms(query)
    global_terms = {
        "analyzable",
        "quality",
        "qc",
        "artifact",
        "artifacts",
        "tissue",
        "sufficient",
        "overview",
        "summary",
        "global",
        "slide",
        "coverage",
    }
    pathology_terms = {
        "adenocarcinoma",
        "carcinoma",
        "squamous",
        "subtype",
        "neuroendocrine",
        "necrosis",
        "necrotic",
        "tumor",
        "gland",
        "glands",
        "stroma",
        "inflammation",
        "lymphocyte",
        "hemorrhage",
        "blood",
        # local morphology / architecture / cytology cues: any of these means the
        # question needs region search + patch inspect, never a browse-only answer
        # (fixes queries like "what architectural pattern do the neoplastic cells
        # exhibit" being misread as global-only just because they mention "slide").
        "architectural",
        "architecture",
        "pattern",
        "patterns",
        "growth",
        "neoplastic",
        "neoplasm",
        "cell",
        "cells",
        "cellular",
        "cytology",
        "cytologic",
        "cytological",
        "cytoplasm",
        "cytoplasmic",
        "morphology",
        "morphologic",
        "morphological",
        "nucleus",
        "nuclei",
        "nuclear",
        "mitosis",
        "mitotic",
        "mitoses",
        "pleomorphism",
        "pleomorphic",
        "atypia",
        "differentiation",
        "differentiated",
        "grade",
        "grading",
        "invasion",
        "invasive",
        "papillary",
        "acinar",
        "lepidic",
        "micropapillary",
        "cribriform",
        "solid",
        "keratin",
        "keratinization",
        "keratinizing",
        "mucin",
        "mucinous",
        "glandular",
    }
    return bool(query_terms & global_terms) and not bool(query_terms & pathology_terms)


def _needs_global_context(query: str) -> bool:
    """Return whether global context should be gathered before local search."""
    terms = _query_terms(query)
    return bool(terms & {"analyzable", "quality", "qc", "overview", "summary", "global", "slide", "coverage"})


def _needs_spatial_coverage(query: str, state: AgentState) -> bool:
    """Return whether the current evidence needs global coverage context."""
    terms = _query_terms(query)
    if terms & {"where", "spatial", "distribution", "coverage", "throughout", "global"}:
        return True
    return any(not hits for hits in state.search_results.values())


def _needs_patch_verification(query: str) -> bool:
    """Return whether retrieved ROIs should be inspected with local crop/patch units."""
    query_l = query.lower().strip()
    if query_l.startswith(("is ", "are ", "does ", "do ", "can ", "confirm", "verify")):
        return True
    terms = _query_terms(query)
    return bool(
        terms
        & {
            "evidence",
            "support",
            "diagnostic",
            "diagnosis",
            "verify",
            "confirm",
            "subtype",
            "carcinoma",
            "adenocarcinoma",
            "squamous",
            "neuroendocrine",
            "tumor",
        }
    )


def _best_uninspected_hit(state: AgentState) -> RegionSearchHit | None:
    """Return the highest-ranked retrieved ROI that has not been patch-inspected."""
    hits = [hit for results in state.search_results.values() for hit in results]
    hits.sort(key=lambda hit: hit.score, reverse=True)
    for hit in hits:
        if hit.region_id not in state.inspections and hit.linked_inspection_unit_ids:
            return hit
    return None


def _has_sufficient_verified_evidence(
    state: AgentState,
    *,
    query: str | None = None,
    inspections: list[PatchInspectionResult] | None = None,
) -> bool:
    """Return whether at least one inspection supports the active claim enough to stop."""
    candidate_inspections = inspections if inspections is not None else list(state.inspections.values())
    if query is not None:
        candidate_inspections = [
            inspection
            for inspection in candidate_inspections
            if _inspection_matches_query(inspection, query)
        ]
    for inspection in candidate_inspections:
        if (
            inspection.verification_status == "verified"
            and inspection.supporting_claims
            and inspection.uncertainty in {"low", "moderate"}
        ):
            return True
    return False


def _has_sufficient_negative_evidence(
    state: AgentState,
    *,
    query: str,
    inspections: list[PatchInspectionResult] | None = None,
    target_hits: list[RegionSearchHit] | None = None,
    negative_cross_mag_consistency: float | None = None,
) -> bool:
    """Return whether inspected candidates consistently refute the active positive claim."""
    all_hits = [hit for results in state.search_results.values() for hit in results]
    candidate_hits = target_hits if target_hits is not None else _query_relevant_hits(
        query=query,
        state=state,
        hits=all_hits,
    )
    candidate_inspections = inspections if inspections is not None else list(state.inspections.values())
    candidate_inspections = _query_relevant_inspections(
        query=query,
        inspections=candidate_inspections,
        target_hits=candidate_hits,
    )
    if not candidate_hits or not candidate_inspections:
        return False
    if _has_sufficient_verified_evidence(state, query=query, inspections=candidate_inspections):
        return False

    summary = _claim_polarity_summary(candidate_inspections)
    if summary.status not in {"negative_supported_in_inspected_regions", "negative_with_residual_uncertainty"}:
        return False

    target_region_ids = {hit.region_id for hit in candidate_hits}
    inspected_region_ids = {inspection.region_id for inspection in candidate_inspections}
    if target_region_ids and not target_region_ids <= inspected_region_ids:
        return False

    consistency = (
        negative_cross_mag_consistency
        if negative_cross_mag_consistency is not None
        else _negative_cross_mag_consistency(candidate_inspections, candidate_hits)
    )
    return consistency >= 0.65


def _browse_suggested_query(browse_result: BrowseResult) -> str:
    """Pick a search direction from Browse output."""
    for direction in browse_result.available_search_directions:
        if not direction.startswith("R"):
            return direction
    return ""


def _search_finding(search_query: str, hits: list[RegionSearchHit]) -> str:
    """Summarize a Region Search observation."""
    if not hits:
        return f"Region Search('{search_query}') found no matching ROI bundle."
    top = hits[0]
    return (
        f"Region Search('{search_query}') returned {len(hits)} ranked ROI bundle(s). "
        f"Top hit {top.region_id} at {top.coordinate}: {top.retrieval_reason}"
    )


def _inspection_finding(inspection: PatchInspectionResult) -> str:
    """Summarize a Patch Inspect observation."""
    support = "; ".join(inspection.supporting_claims[:3]) or "no explicit supporting claim extracted"
    morphology = ", ".join(inspection.morphology_findings[:4]) or "no morphology tags available"
    return (
        f"Patch Inspect({inspection.region_id}) reviewed {len(inspection.inspected_unit_ids)} local unit(s); "
        f"claim={inspection.claim or inspection.query}; visual_support={inspection.visual_support}; "
        f"verification_status={inspection.verification_status}; image_quality={inspection.image_quality}; "
        f"morphology: {morphology}; support: {support}; uncertainty={inspection.uncertainty}."
    )


def _search_confidence(hits: list[RegionSearchHit]) -> float:
    """Map ranked search hits to retrieval confidence, not diagnostic confidence."""
    if not hits:
        return 0.18
    visible_hits = sum(1 for hit in hits if hit.caption_evidence or hit.entity_evidence)
    return min(0.62, 0.25 + 0.08 * visible_hits + 0.02 * (len(hits) - visible_hits))


def _search_evidence_type(hits: list[RegionSearchHit]) -> str:
    """Classify a Region Search item for the Evidence Bank."""
    if any(hit.caption_evidence or hit.entity_evidence for hit in hits):
        return "visible_caption_evidence"
    return "retrieval_cue"


def _search_evidence_tags(hits: list[RegionSearchHit]) -> list[str]:
    """Return Evidence Bank tags for Region Search."""
    tags = ["region_search"]
    if any(hit.conch_retrieval_cues for hit in hits):
        tags.append("conch_retrieval_cue")
    if any(hit.caption_evidence for hit in hits):
        tags.append("vlm_caption_evidence")
    if any(hit.entity_evidence for hit in hits):
        tags.append("vlm_entity_evidence")
    return _dedupe(tags)


def _inspection_evidence_type(inspection: PatchInspectionResult) -> str:
    """Classify a Patch Inspect item for the Evidence Bank."""
    if inspection.verification_status == "verified":
        return "local_morphology_evidence"
    if inspection.verification_status == "contradicted":
        return "contradiction"
    return "uncertainty"


def _inspection_evidence_tags(inspection: PatchInspectionResult) -> list[str]:
    """Return Evidence Bank tags for Patch Inspect."""
    if _inspection_supports_positive_claim(inspection):
        polarity_tag = "polarity:positive"
    elif _inspection_supports_negative_claim(inspection):
        polarity_tag = "polarity:negative"
    elif inspection.visual_support == "equivocal":
        polarity_tag = "polarity:equivocal"
    else:
        polarity_tag = "polarity:not_assessable"
    return _dedupe(
        [
            "patch_inspect",
            f"verification:{inspection.verification_status}",
            f"visual_support:{inspection.visual_support}",
            f"uncertainty:{inspection.uncertainty}",
            polarity_tag,
        ]
    )


def _inspection_quality_weight(inspection: PatchInspectionResult) -> float:
    """Return a bounded ROI-level evidence weight independent of image count."""
    quality_weight = {
        "adequate": 1.0,
        "limited": 0.7,
        "poor": 0.35,
        "not_assessable": 0.2,
    }.get(inspection.image_quality, 0.5)
    uncertainty_weight = {"low": 1.0, "moderate": 0.8, "high": 0.5}.get(
        inspection.uncertainty, 0.6
    )
    support_weight = {
        "supported": 1.0,
        "equivocal": 0.7,
        "not_supported": 0.65,
        "not_assessable": 0.35,
    }.get(inspection.visual_support, 0.5)
    return max(
        0.05,
        min(1.0, float(inspection.confidence) * quality_weight * uncertainty_weight * support_weight),
    )


def _answer_inspection_base_utility(inspection: PatchInspectionResult) -> float:
    """Prioritize quality plus observations that can resolve conflicting evidence."""
    utility = _inspection_quality_weight(inspection)
    if inspection.supporting_claims and inspection.contradicting_claims:
        utility += 0.1
    if inspection.visual_support == "equivocal":
        utility += 0.08
    return utility


def _select_diverse_answer_inspections(
    inspections: list[PatchInspectionResult],
    hits: list[RegionSearchHit],
    *,
    max_rois: int,
) -> list[PatchInspectionResult]:
    """Select high-quality, spatially diverse inspections with one entry per ROI."""
    if max_rois <= 0:
        return []
    best_by_roi: dict[str, PatchInspectionResult] = {}
    for inspection in inspections:
        current = best_by_roi.get(inspection.region_id)
        if current is None or _inspection_quality_weight(inspection) > _inspection_quality_weight(current):
            best_by_roi[inspection.region_id] = inspection
    candidates = list(best_by_roi.values())
    if len(candidates) <= max_rois:
        return sorted(candidates, key=_answer_inspection_base_utility, reverse=True)

    best_hit_by_roi: dict[str, RegionSearchHit] = {}
    for hit in hits:
        current = best_hit_by_roi.get(hit.region_id)
        if current is None or hit.score > current.score:
            best_hit_by_roi[hit.region_id] = hit
    centers = [hit.level0_bbox.center() for hit in best_hit_by_roi.values() if hit.level0_bbox is not None]
    diagonal = (
        max(
            1.0,
            ((max(x for x, _ in centers) - min(x for x, _ in centers)) ** 2
            + (max(y for _, y in centers) - min(y for _, y in centers)) ** 2) ** 0.5,
        )
        if centers
        else 1.0
    )

    selected: list[PatchInspectionResult] = []
    remaining = list(candidates)
    while remaining and len(selected) < max_rois:
        scored: list[tuple[float, PatchInspectionResult]] = []
        for inspection in remaining:
            score = _answer_inspection_base_utility(inspection)
            hit = best_hit_by_roi.get(inspection.region_id)
            if hit is not None:
                score += 0.12 * (float(hit.score) / (1.0 + float(hit.score)))
            if selected and hit is not None and hit.level0_bbox is not None:
                center = hit.level0_bbox.center()
                selected_centers = []
                for selected_inspection in selected:
                    selected_hit = best_hit_by_roi.get(selected_inspection.region_id)
                    if selected_hit is not None and selected_hit.level0_bbox is not None:
                        selected_centers.append(selected_hit.level0_bbox.center())
                if selected_centers:
                    min_distance = min(
                        ((center[0] - other[0]) ** 2 + (center[1] - other[1]) ** 2) ** 0.5
                        for other in selected_centers
                    )
                    score += 0.18 * min(1.0, min_distance / diagonal)
            scored.append((score, inspection))
        _, best = max(scored, key=lambda item: (item[0], item[1].region_id))
        selected.append(best)
        remaining = [item for item in remaining if item.region_id != best.region_id]
    return selected


def _select_conflict_balanced_answer_inspections(
    inspections: list[PatchInspectionResult],
    hits: list[RegionSearchHit],
    *,
    aggregation: dict[str, Any],
    max_rois: int,
) -> list[PatchInspectionResult]:
    """Interleave equally many ROIs supporting each side of an option conflict."""
    if not aggregation.get("conflict") or max_rois < 2:
        return _select_diverse_answer_inspections(inspections, hits, max_rois=max_rois)
    ranking = (
        aggregation.get("dominant_pattern_ranking")
        if aggregation.get("dominant_pattern")
        else aggregation.get("option_ranking")
    ) or aggregation.get("option_ranking", [])
    if len(ranking) < 2:
        return _select_diverse_answer_inspections(inspections, hits, max_rois=max_rois)

    top_options = [str(item["option"]) for item in ranking[:2]]
    positive_by_option_region: dict[tuple[str, str], float] = {}
    for contribution in aggregation.get("group_option_contributions", []):
        finding = contribution.get("positive_finding")
        if not isinstance(finding, dict):
            continue
        key = (str(contribution.get("option", "")), str(finding.get("region_id", "")))
        positive_by_option_region[key] = max(
            positive_by_option_region.get(key, 0.0),
            float(contribution.get("positive_contribution", 0.0)),
        )

    best_by_roi: dict[str, PatchInspectionResult] = {}
    for inspection in inspections:
        current = best_by_roi.get(inspection.region_id)
        if current is None or _inspection_quality_weight(inspection) > _inspection_quality_weight(current):
            best_by_roi[inspection.region_id] = inspection

    pools: list[list[PatchInspectionResult]] = []
    for side_index, item in enumerate(ranking[:2]):
        option = top_options[side_index]
        competitor = top_options[1 - side_index]
        support_ids = _dedupe(item.get("supporting_roi_ids", []))
        pool = [
            best_by_roi[region_id]
            for region_id in support_ids
            if region_id in best_by_roi
            and positive_by_option_region.get((option, region_id), 0.0)
            > positive_by_option_region.get((competitor, region_id), 0.0)
        ]
        pool.sort(
            key=lambda inspection: (
                positive_by_option_region.get((option, inspection.region_id), 0.0)
                - positive_by_option_region.get((competitor, inspection.region_id), 0.0),
                _answer_inspection_base_utility(inspection),
            ),
            reverse=True,
        )
        pools.append(pool)
    pair_count = min(len(pools[0]), len(pools[1]), max_rois // 2)
    if pair_count <= 0:
        return _select_diverse_answer_inspections(inspections, hits, max_rois=max_rois)

    selected: list[PatchInspectionResult] = []
    for index in range(pair_count):
        selected.extend((pools[0][index], pools[1][index]))
    return selected


def _inspection_image_candidates(inspection: PatchInspectionResult) -> list[dict[str, Any]]:
    """Return unique, labeled image candidates for one ROI."""
    output: list[dict[str, Any]] = []
    seen: set[str] = set()
    for observation in inspection.inspection_observations:
        path = observation.image_reference
        if not path or path in seen or not os.path.exists(path):
            continue
        seen.add(path)
        role = str(observation.inspection_role or "unknown")
        magnification = f"{float(observation.magnification):g}x"
        output.append(
            {
                "path": path,
                "region_id": inspection.region_id,
                "role": role,
                "magnification": magnification,
                "label": f"ROI {inspection.region_id} | {role} | {magnification}",
            }
        )
    unit_metadata: dict[str, tuple[str, float]] = {
        observation.inspection_unit_id: (str(observation.inspection_role), float(observation.magnification))
        for observation in inspection.inspection_observations
    }
    for record in inspection.inspection_records:
        unit_metadata.setdefault(
            record.inspection_unit_id,
            (str(record.inspection_role), float(record.magnification)),
        )
    for path in inspection.image_references:
        if not path or path in seen or not os.path.exists(path):
            continue
        seen.add(path)
        unit_id = Path(path).stem
        role, raw_magnification = unit_metadata.get(unit_id, ("unknown", 0.0))
        magnification = f"{raw_magnification:g}x" if raw_magnification > 0 else "unknown"
        label = (
            f"ROI {inspection.region_id} | {role} | {magnification}"
            if role != "unknown"
            else f"ROI {inspection.region_id} | additional inspected image"
        )
        output.append(
            {
                "path": path,
                "region_id": inspection.region_id,
                "role": role,
                "magnification": magnification,
                "label": label,
            }
        )
    role_order = {
        "architecture": 0,
        "fine_morphology": 1,
        "cellular_detail": 2,
        "artifact_qc": 3,
        "unknown": 4,
    }
    return sorted(output, key=lambda item: (role_order.get(item["role"], 9), item["path"]))


def _option_aggregation_kwargs(app_config: AppConfig | None) -> dict[str, float]:
    """Read calibrated aggregation thresholds from Stage2 configuration."""
    cfg = app_config.stage2 if app_config is not None else None
    return {
        "absolute_margin_threshold": (
            cfg.option_conflict_absolute_margin if cfg is not None else 0.75
        ),
        "relative_margin_threshold": (
            cfg.option_conflict_relative_margin if cfg is not None else 0.15
        ),
        "strong_evidence_threshold": (
            cfg.option_strong_evidence_contribution if cfg is not None else 1.0
        ),
        "spatial_iou_threshold": (
            cfg.option_spatial_iou_threshold if cfg is not None else 0.5
        ),
    }


def _region_bboxes_for_state(
    state: AgentState,
    database: WSIStaticDatabase | None = None,
) -> dict[str, BoundingBox]:
    """Resolve true ROI boxes from search hits, then the static region index."""
    output = {
        hit.region_id: hit.level0_bbox
        for results in state.search_results.values()
        for hit in results
        if hit.level0_bbox is not None
    }
    if database is not None:
        for record in database.region_caption_index:
            output.setdefault(record.region_id, record.level0_bbox)
    return output


def _bbox_iou(left: BoundingBox, right: BoundingBox) -> float:
    """Return intersection-over-union for two genuine level-0 ROI boxes."""
    x1 = max(left.x, right.x)
    y1 = max(left.y, right.y)
    x2 = min(left.x + left.width, right.x + right.width)
    y2 = min(left.y + left.height, right.y + right.height)
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    if intersection <= 0:
        return 0.0
    return intersection / float(left.area + right.area - intersection)


def _spatial_roi_groups(
    region_ids: list[str],
    *,
    region_bboxes: dict[str, BoundingBox],
    iou_threshold: float,
) -> list[list[str]]:
    """Group only regions whose real ROI boxes are highly overlapping."""
    groups: list[list[str]] = []
    for region_id in region_ids:
        bbox = region_bboxes.get(region_id)
        matched: list[int] = []
        if bbox is not None:
            for index, group in enumerate(groups):
                if any(
                    (other_bbox := region_bboxes.get(other_id)) is not None
                    and _bbox_iou(bbox, other_bbox) >= iou_threshold
                    for other_id in group
                ):
                    matched.append(index)
        if not matched:
            groups.append([region_id])
            continue
        first = matched[0]
        groups[first].append(region_id)
        for index in reversed(matched[1:]):
            groups[first].extend(groups.pop(index))
    return groups


def _inspection_sampled_area(
    inspection: PatchInspectionResult,
    fallback_bbox: BoundingBox | None,
) -> float:
    """Estimate usable architecture area from inspected crops, with ROI-area fallback."""
    architecture_records = [
        record
        for record in inspection.inspection_records
        if record.inspection_role == "architecture"
    ]
    sampled_area = sum(
        float(record.level0_bbox.area)
        * float(record.tissue_ratio)
        * (1.0 - float(record.artifact_ratio))
        for record in architecture_records
    )
    if sampled_area > 0:
        return sampled_area
    if fallback_bbox is not None:
        return float(fallback_bbox.area)
    return 1.0


def _aggregate_roi_evidence(
    inspections: list[PatchInspectionResult],
    *,
    region_bboxes: dict[str, BoundingBox] | None = None,
    dominant_pattern: bool = False,
    absolute_margin_threshold: float = 0.75,
    relative_margin_threshold: float = 0.15,
    strong_evidence_threshold: float = 1.0,
    spatial_iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Aggregate finding-level option evidence by independent ROI/spatial group."""
    grouped: dict[str, list[PatchInspectionResult]] = {}
    for inspection in inspections:
        grouped.setdefault(inspection.region_id, []).append(inspection)

    roi_summaries: list[dict[str, Any]] = []
    roi_contributions: dict[str, list[dict[str, Any]]] = {}
    roi_sampled_areas: dict[str, float] = {}
    quality_factors = {
        "adequate": 1.0,
        "limited": 0.65,
        "poor": 0.3,
        "not_assessable": 0.0,
    }
    specificity_factors = {
        "specific": 1.0,
        "compatible": 0.5,
        "absence_only": 0.25,
    }
    assessed_options: set[str] = set()
    for region_id, attempts in grouped.items():
        best = max(attempts, key=_inspection_quality_weight)
        sampled_area = _inspection_sampled_area(
            best,
            (region_bboxes or {}).get(region_id),
        )
        roi_sampled_areas[region_id] = sampled_area
        support = _dedupe(
            phrase
            for attempt in attempts
            for phrase in [*attempt.supporting_claims, *attempt.architecture_findings]
        )
        contradictions = _dedupe(
            phrase for attempt in attempts for phrase in attempt.contradicting_claims
        )
        morphology = _dedupe(
            phrase
            for attempt in attempts
            for phrase in [*attempt.morphology_findings, *attempt.fine_morphology_findings]
        )
        polarities = {attempt.visual_support for attempt in attempts}
        visual_support = next(iter(polarities)) if len(polarities) == 1 else "mixed"
        option_payload: dict[str, dict[str, Any]] = {}
        contribution_by_key: dict[tuple[str, str, str, int, str], dict[str, Any]] = {}
        for attempt in attempts:
            quality = quality_factors.get(attempt.image_quality, 0.0)
            for option, assessment in attempt.option_assessments.items():
                assessed_options.add(option)
                target = option_payload.setdefault(
                    option,
                    {"findings": [], "overall_support_levels": []},
                )
                target["overall_support_levels"].append(assessment.overall_support_level)
                for finding in assessment.findings:
                    normalized_text = " ".join(finding.text.lower().split())
                    key = (
                        option,
                        normalized_text,
                        finding.polarity,
                        finding.strength,
                        finding.specificity,
                    )
                    contribution = (
                        finding.strength
                        * quality
                        * finding.confidence
                        * specificity_factors[finding.specificity]
                    )
                    item = {
                        "option": option,
                        "region_id": region_id,
                        "text": finding.text,
                        "polarity": finding.polarity,
                        "strength": finding.strength,
                        "specificity": finding.specificity,
                        "confidence": finding.confidence,
                        "morphology_basis": finding.morphology_basis,
                        "image_quality": attempt.image_quality,
                        "contribution": round(contribution, 6),
                    }
                    prior = contribution_by_key.get(key)
                    if prior is None or abs(contribution) > abs(float(prior["contribution"])):
                        contribution_by_key[key] = item
        for item in contribution_by_key.values():
            option_payload[item["option"]]["findings"].append(item)
        roi_contributions[region_id] = list(contribution_by_key.values())
        roi_summaries.append(
            {
                "region_id": region_id,
                "weight": round(_inspection_quality_weight(best), 6),
                "sampled_area": round(sampled_area, 6),
                "visual_support": visual_support,
                "uncertainty": best.uncertainty,
                "supporting_evidence": support[:6],
                "contradicting_evidence": contradictions[:5],
                "morphology": morphology[:6],
                "option_assessments": option_payload,
            }
        )

    spatial_groups = _spatial_roi_groups(
        list(grouped),
        region_bboxes=region_bboxes or {},
        iou_threshold=spatial_iou_threshold,
    )
    option_totals: dict[str, dict[str, Any]] = {}
    conflict_details: list[dict[str, Any]] = []
    group_option_contributions: list[dict[str, Any]] = []
    group_strong_choices: list[tuple[str, str]] = []
    total_effective_weight = 0.0
    for group_index, region_ids in enumerate(spatial_groups, start=1):
        group_id = f"G{group_index}"
        by_option: dict[str, list[dict[str, Any]]] = {}
        for region_id in region_ids:
            for item in roi_contributions.get(region_id, []):
                by_option.setdefault(item["option"], []).append(item)
        group_maximum = 0.0
        strongest_option = ""
        strongest_positive = 0.0
        for option, items in by_option.items():
            positive_items = [item for item in items if float(item["contribution"]) > 0]
            negative_items = [item for item in items if float(item["contribution"]) < 0]
            positive = max(positive_items, key=lambda item: float(item["contribution"]), default=None)
            negative = min(negative_items, key=lambda item: float(item["contribution"]), default=None)
            positive_score = float(positive["contribution"]) if positive else 0.0
            negative_score = float(negative["contribution"]) if negative else 0.0
            group_maximum = max(group_maximum, positive_score, abs(negative_score))
            if positive_score > strongest_positive:
                strongest_positive = positive_score
                strongest_option = option
            total = option_totals.setdefault(
                option,
                {
                    "score": 0.0,
                    "positive_score": 0.0,
                    "negative_score": 0.0,
                    "positive_findings": [],
                    "negative_findings": [],
                    "supporting_roi_ids": [],
                    "contradicting_roi_ids": [],
                },
            )
            total["score"] += positive_score + negative_score
            total["positive_score"] += positive_score
            total["negative_score"] += negative_score
            if positive:
                total["positive_findings"].append(positive)
                total["supporting_roi_ids"].append(positive["region_id"])
            if negative:
                total["negative_findings"].append(negative)
                total["contradicting_roi_ids"].append(negative["region_id"])
            group_option_contributions.append(
                {
                    "spatial_group_id": group_id,
                    "region_ids": region_ids,
                    "option": option,
                    "positive_contribution": round(positive_score, 6),
                    "negative_contribution": round(negative_score, 6),
                    "score": round(positive_score + negative_score, 6),
                    "positive_finding": positive,
                    "negative_finding": negative,
                }
            )
            if positive and negative:
                conflict_details.append(
                    {
                        "type": "within_spatial_group_opposition",
                        "spatial_group_id": group_id,
                        "region_ids": region_ids,
                        "option": option,
                        "positive_contribution": round(positive_score, 6),
                        "negative_contribution": round(negative_score, 6),
                    }
                )
        total_effective_weight += group_maximum
        if strongest_option and strongest_positive >= strong_evidence_threshold:
            group_strong_choices.append((group_id, strongest_option))

    for option in assessed_options:
        option_totals.setdefault(
            option,
            {
                "score": 0.0,
                "positive_score": 0.0,
                "negative_score": 0.0,
                "positive_findings": [],
                "negative_findings": [],
                "supporting_roi_ids": [],
                "contradicting_roi_ids": [],
            },
        )
    for option, total in option_totals.items():
        for key in ("score", "positive_score", "negative_score"):
            total[key] = round(float(total[key]), 6)
        total["supporting_roi_ids"] = _dedupe(total["supporting_roi_ids"])
        total["contradicting_roi_ids"] = _dedupe(total["contradicting_roi_ids"])
    ranking = sorted(
        (
            {"option": option, **values}
            for option, values in option_totals.items()
        ),
        key=lambda item: (-float(item["score"]), -float(item["positive_score"]), item["option"]),
    )
    dominant_pattern_ranking: list[dict[str, Any]] = []
    dominant_pattern_area_margin = 0.0
    if dominant_pattern:
        area_totals: dict[str, dict[str, Any]] = {
            option: {"effective_area": 0.0, "supporting_roi_ids": []}
            for option in assessed_options
        }
        total_sampled_area = 0.0
        for region_ids in spatial_groups:
            group_area = max((roi_sampled_areas.get(region_id, 1.0) for region_id in region_ids), default=1.0)
            total_sampled_area += group_area
            option_candidates: dict[str, dict[str, Any]] = {}
            for region_id in region_ids:
                for item in roi_contributions.get(region_id, []):
                    if float(item["contribution"]) <= 0:
                        continue
                    reliability = (
                        quality_factors.get(str(item["image_quality"]), 0.0)
                        * float(item["confidence"])
                    )
                    prior = option_candidates.get(item["option"])
                    if prior is None or reliability > float(prior["reliability"]):
                        option_candidates[item["option"]] = {
                            "reliability": reliability,
                            "region_id": region_id,
                        }
            reliability_total = sum(float(item["reliability"]) for item in option_candidates.values())
            if reliability_total <= 0:
                continue
            for option, candidate in option_candidates.items():
                effective_area = group_area * float(candidate["reliability"]) / reliability_total
                target = area_totals.setdefault(
                    option,
                    {"effective_area": 0.0, "supporting_roi_ids": []},
                )
                target["effective_area"] += effective_area
                target["supporting_roi_ids"].append(candidate["region_id"])
        dominant_pattern_ranking = sorted(
            (
                {
                    "option": option,
                    "effective_area": round(float(values["effective_area"]), 6),
                    "area_fraction": round(
                        float(values["effective_area"]) / max(total_sampled_area, 1.0),
                        6,
                    ),
                    "supporting_roi_ids": _dedupe(values["supporting_roi_ids"]),
                }
                for option, values in area_totals.items()
            ),
            key=lambda item: (-float(item["area_fraction"]), item["option"]),
        )
        if len(dominant_pattern_ranking) > 1:
            dominant_pattern_area_margin = (
                float(dominant_pattern_ranking[0]["area_fraction"])
                - float(dominant_pattern_ranking[1]["area_fraction"])
            )
            if (
                float(dominant_pattern_ranking[1]["area_fraction"]) > 0
                and dominant_pattern_area_margin < relative_margin_threshold
            ):
                conflict_details.append(
                    {
                        "type": "dominant_pattern_sampled_area_tie",
                        "top_option": dominant_pattern_ranking[0]["option"],
                        "second_option": dominant_pattern_ranking[1]["option"],
                        "area_margin": round(dominant_pattern_area_margin, 6),
                        "top_area_fraction": dominant_pattern_ranking[0]["area_fraction"],
                        "second_area_fraction": dominant_pattern_ranking[1]["area_fraction"],
                    }
                )
    top_option = ranking[0]["option"] if ranking else ""
    second_option = ranking[1]["option"] if len(ranking) > 1 else ""
    absolute_margin = (
        float(ranking[0]["score"]) - float(ranking[1]["score"])
        if len(ranking) > 1
        else (float(ranking[0]["score"]) if ranking else 0.0)
    )
    relative_margin = absolute_margin / max(total_effective_weight, 1.0)
    low_margin = bool(len(ranking) > 1) and (
        absolute_margin < absolute_margin_threshold
        or relative_margin < relative_margin_threshold
    )
    if low_margin:
        conflict_details.append(
            {
                "type": "low_top_two_margin",
                "top_option": top_option,
                "second_option": second_option,
                "absolute_margin": round(absolute_margin, 6),
                "relative_margin": round(relative_margin, 6),
            }
        )
    strong_positive_options = [
        item["option"]
        for item in ranking
        if any(
            finding["strength"] == 2
            and finding["specificity"] == "specific"
            and float(finding["contribution"]) >= strong_evidence_threshold
            for finding in item["positive_findings"]
        )
    ]
    if len(strong_positive_options) > 1:
        conflict_details.append(
            {
                "type": "multiple_options_have_strong_positive_evidence",
                "options": strong_positive_options,
            }
        )
    top_has_positive = bool(ranking and float(ranking[0]["positive_score"]) > 0)
    if ranking and not top_has_positive:
        conflict_details.append({"type": "top_option_has_no_positive_evidence", "option": top_option})
    top_has_strong_opposition = bool(
        ranking
        and any(
            abs(float(finding["contribution"])) >= strong_evidence_threshold
            for finding in ranking[0]["negative_findings"]
        )
    )
    if top_has_strong_opposition:
        conflict_details.append({"type": "strong_evidence_opposes_top_option", "option": top_option})
    independent_choices = {option for _, option in group_strong_choices}
    if len(independent_choices) > 1:
        conflict_details.append(
            {
                "type": "spatially_independent_strong_disagreement",
                "group_choices": [
                    {"spatial_group_id": group_id, "option": option}
                    for group_id, option in group_strong_choices
                ],
            }
        )

    clusters: list[dict[str, Any]] = []
    for roi in roi_summaries:
        candidate_phrases = [
            phrase
            for phrase in roi["supporting_evidence"]
            if not _is_exclusion_evidence_phrase(phrase)
        ]
        if not candidate_phrases and roi["visual_support"] in {"supported", "equivocal", "mixed"}:
            candidate_phrases = [
                phrase for phrase in roi["morphology"][:3] if not _is_exclusion_evidence_phrase(phrase)
            ][:2]
        for phrase in candidate_phrases:
            terms = _evidence_phrase_terms(phrase)
            if not terms:
                continue
            best_cluster = None
            best_similarity = 0.0
            for cluster in clusters:
                similarity = _term_overlap_coefficient(terms, cluster["_terms"])
                if similarity > best_similarity:
                    best_similarity = similarity
                    best_cluster = cluster
            if best_cluster is None or best_similarity < 0.45:
                best_cluster = {
                    "theme": phrase,
                    "_terms": terms,
                    "supporting_roi_ids": [],
                    "contradicting_roi_ids": [],
                    "_support_score": 0.0,
                    "_contradiction_score": 0.0,
                }
                clusters.append(best_cluster)
            if roi["region_id"] not in best_cluster["supporting_roi_ids"]:
                best_cluster["supporting_roi_ids"].append(roi["region_id"])
                best_cluster["_support_score"] += float(roi["weight"])

    for cluster in clusters:
        for roi in roi_summaries:
            if any(
                _term_overlap_coefficient(cluster["_terms"], _evidence_phrase_terms(phrase)) >= 0.45
                for phrase in roi["contradicting_evidence"]
            ):
                cluster["contradicting_roi_ids"].append(roi["region_id"])
                cluster["_contradiction_score"] += float(roi["weight"])
        cluster["score"] = round(
            cluster["_support_score"] - 0.6 * cluster["_contradiction_score"], 6
        )

    consensus_themes = [
        {
            "theme": cluster["theme"],
            "supporting_roi_ids": cluster["supporting_roi_ids"],
            "contradicting_roi_ids": cluster["contradicting_roi_ids"],
            "score": cluster["score"],
        }
        for cluster in sorted(
            clusters,
            key=lambda item: (len(item["supporting_roi_ids"]), item["score"]),
            reverse=True,
        )
    ]
    polarity_counts: dict[str, int] = {}
    for roi in roi_summaries:
        polarity_counts[roi["visual_support"]] = polarity_counts.get(roi["visual_support"], 0) + 1
    return {
        "roi_count": len(roi_summaries),
        "polarity_counts": polarity_counts,
        "roi_summaries": sorted(roi_summaries, key=lambda item: item["weight"], reverse=True),
        "consensus_themes": consensus_themes[:8],
        "spatial_groups": [
            {"spatial_group_id": f"G{index}", "region_ids": region_ids}
            for index, region_ids in enumerate(spatial_groups, start=1)
        ],
        "group_option_contributions": group_option_contributions,
        "option_scores": option_totals,
        "option_ranking": ranking,
        "dominant_pattern": dominant_pattern,
        "dominant_pattern_ranking": dominant_pattern_ranking,
        "dominant_pattern_area_margin": round(dominant_pattern_area_margin, 6),
        "top_option": top_option,
        "second_option": second_option,
        "total_effective_weight": round(total_effective_weight, 6),
        "absolute_margin": round(absolute_margin, 6),
        "relative_margin": round(relative_margin, 6),
        "conflict": bool(conflict_details),
        "conflict_details": conflict_details,
    }


_EVIDENCE_TERM_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "is", "it",
    "of", "on", "or", "that", "the", "these", "this", "to", "with", "without", "within",
    "cell", "cells", "feature", "features", "finding", "findings", "morphology", "pattern",
    "patterns", "present", "seen", "show", "shows", "visible",
}


def _evidence_phrase_terms(text: str) -> set[str]:
    """Return informative terms for generic cross-ROI phrase clustering."""
    return {
        token
        for token in re.findall(r"[a-z0-9_]+", text.lower())
        if token not in _EVIDENCE_TERM_STOPWORDS and len(token) > 2
    }


def _is_exclusion_evidence_phrase(text: str) -> bool:
    """Keep absent alternatives in ROI detail, but never promote them as positive themes."""
    return bool(
        re.search(
            r"\b(no|not|without|absence|absent|lack|lacking|rule[sd]? out|argues? against|exclude[sd]?)\b",
            text,
            flags=re.IGNORECASE,
        )
    )


def _term_overlap_coefficient(left: set[str], right: set[str]) -> float:
    """Return overlap normalized by the shorter phrase for robust short-label clustering."""
    if not left or not right:
        return 0.0
    return len(left & right) / min(len(left), len(right))


def _query_terms(query: str) -> set[str]:
    """Tokenize the user query for policy rules."""
    return set(re.findall(r"[a-z0-9_]+", query.lower()))


def _dedupe(values) -> list[str]:
    """Deduplicate strings while preserving order."""
    output: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value).strip()
        if not text or text in seen:
            continue
        output.append(text)
        seen.add(text)
    return output


def _dedupe_candidates(candidates: list[CandidateAction]) -> list[CandidateAction]:
    """Deduplicate candidate actions by action_id."""
    output: list[CandidateAction] = []
    seen: set[str] = set()
    for candidate in candidates:
        if candidate.action_id in seen:
            continue
        output.append(candidate)
        seen.add(candidate.action_id)
    return output


def _candidate_by_tool(candidates: list[CandidateAction], tool_name: str) -> CandidateAction | None:
    """Return the first candidate for a tool."""
    for candidate in candidates:
        if candidate.tool_name == tool_name:
            return candidate
    return None


def _candidate_by_tag(candidates: list[CandidateAction], tag: str) -> CandidateAction | None:
    """Return the first candidate containing a tag."""
    for candidate in candidates:
        if tag in candidate.tags:
            return candidate
    return None


def _action_from_candidate(candidate: CandidateAction, rationale: str) -> AgentAction:
    """Convert a legal candidate into an executable agent action."""
    return AgentAction(
        tool_name=candidate.tool_name,
        rationale=rationale or candidate.rationale,
        search_query=(
            str(candidate.arguments.get("query", ""))
            if candidate.tool_name == "region_search"
            else ""
        ),
        browse_query=(
            str(candidate.arguments.get("query", ""))
            if candidate.tool_name == "slide_level_browse"
            else ""
        ),
        browse_mode=str(candidate.arguments.get("mode", "hybrid")),
        browse_top_k=int(candidate.arguments.get("top_k", 8)),
        browse_query_visual=bool(candidate.arguments.get("query_visual", False)),
        region_id=str(candidate.arguments.get("region_id", "")),
        sub_query=str(candidate.arguments.get("sub_query", "")),
        inspection_strategy=str(candidate.arguments.get("inspection_strategy", "")),
        action_id=candidate.action_id,
        expected_evidence=candidate.expected_evidence,
        target_evidence_family=(
            candidate.target_evidence_family
            or candidate.arguments.get("target_evidence_family", "")
        ),
        finish_payload=(
            dict(candidate.arguments.get("finish_payload", {}))
            if candidate.tool_name == "finish"
            else {}
        ),
    )


def _question_option_letters(query: str) -> list[str]:
    """Return MCQ letters explicitly present in the user query."""
    letters = re.findall(r"(?m)^\s*([A-Z])\.\s+\S", query)
    return _dedupe(letters)


def _normalize_finish_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Normalize the orchestrator's terminal decision without adding evidence."""
    raw_answer = str(payload.get("answer") or "").strip()
    answer = raw_answer.upper() if len(raw_answer) == 1 else raw_answer
    confidence = str(payload.get("confidence") or "low").strip().lower()
    return {
        "answer": answer,
        "answer_text": str(payload.get("answer_text") or "").strip(),
        "confidence": confidence,
        "supporting_region_ids": _dedupe(
            str(item).strip()
            for item in payload.get("supporting_region_ids", [])
            if str(item).strip()
        ),
        "supporting_unit_ids": _dedupe(
            str(item).strip()
            for item in payload.get("supporting_unit_ids", [])
            if str(item).strip()
        ),
        "evidence_summary": str(payload.get("evidence_summary") or "").strip(),
        "unresolved_evidence": _dedupe(
            str(item).strip()
            for item in payload.get("unresolved_evidence", [])
            if str(item).strip()
        ),
        "human_review_recommended": bool(payload.get("human_review_recommended", False)),
    }


def _browse_state_key(query: str, mode: str, top_k: int, query_visual: bool = False) -> str:
    """Return a stable key for one query-conditioned browse observation."""
    return f"{mode}:{int(top_k)}:visual={int(query_visual)}:{' '.join(query.lower().split())}"


def _candidate_for_action(action: AgentAction, candidates: list[CandidateAction]) -> CandidateAction | None:
    """Return the matching candidate for a selected action."""
    if action.action_id:
        for candidate in candidates:
            if candidate.action_id == action.action_id:
                return candidate
    for candidate in candidates:
        if candidate.tool_name != action.tool_name:
            continue
        if action.tool_name == "region_search" and candidate.arguments.get("query") != action.search_query:
            continue
        if action.tool_name == "patch_inspect" and candidate.arguments.get("region_id") != action.region_id:
            continue
        if (
            action.tool_name == "patch_inspect"
            and candidate.arguments.get("inspection_strategy", "") != action.inspection_strategy
        ):
            continue
        return candidate
    return None


def _roi_exists(database: WSIStaticDatabase, region_id: str) -> bool:
    """Return whether an ROI exists in the static database."""
    if region_id in database.slide_registry.available_roi_ids:
        return True
    return any(record.region_id == region_id for record in database.region_caption_index)


def _safe_action_id(text: str) -> str:
    """Normalize text for action ids."""
    safe = re.sub(r"[^a-zA-Z0-9_]+", "_", text.strip().lower()).strip("_")
    return safe or "empty"


def _extract_json_object(raw_text: str) -> dict:
    """Extract a JSON object from plain or fenced planner output."""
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
        raise ValueError("planner output must be a JSON object")
    return payload


def _resolve_planner_api_key() -> str:
    """Resolve planner API key from accepted environment variables."""
    for name in ("OPENAI_API_KEY", "DASHSCOPE_API_KEY", "HEPAAGENT_QWEN_API_KEY", "NEW_API_KEY"):
        value = os.environ.get(name)
        if value:
            return value
    raise RuntimeError("planner api key not set")
