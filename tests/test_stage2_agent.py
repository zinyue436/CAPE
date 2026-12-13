from __future__ import annotations

import json
from pathlib import Path

from lung_wsi_agent_v2.config import AppConfig
from lung_wsi_agent_v2.morphology import MorphologyEvidenceFamily, MorphologyEvidenceStatus
from lung_wsi_agent_v2.schemas import (
    BoundingBox,
    EvidenceFinding,
    LocalInspectionObservation,
    OptionAssessment,
    PatchInspectionResult,
)
from lung_wsi_agent_v2.stage1.builder import Stage1DatabaseBuilder
from lung_wsi_agent_v2.stage2.agent import (
    AgentAction,
    AgentState,
    AgenticSearchRunner,
    CandidateAction,
    CandidateActionGenerator,
    CompetingSearchPlan,
    ActionValidator,
    LLMGuidedPlanner,
    LLMSearchQueryGenerator,
    _aggregate_roi_evidence,
    _action_from_candidate,
    _candidate_search_queries,
    _confirmed_visual_evidence,
    _derive_morphology_evidence_needs,
    _filter_noncommittal_initial_queries,
    _is_global_only_query,
    _morphology_family_status,
    _query_relevant_hits,
    _reflection_metrics,
)
from lung_wsi_agent_v2.stage2.tools import (
    PatchInspectTool,
    RegionSearchTool,
    SlideLevelBrowseTool,
    Stage2ToolContext,
    _candidate_claim_from_query,
    _extract_json_object,
)


class InvalidRoiPlanner:
    name = "invalid_roi_test_planner"

    def select_action(self, *, state_summary, metrics, candidates):
        return AgentAction(
            tool_name="patch_inspect",
            region_id="R999",
            action_id="inspect:R999",
            rationale="Intentionally invalid ROI for validator test.",
        )


def _database(tmp_path: Path):
    config = AppConfig(
        case_id="CASE_V2_AGENT",
        slide_id="SLIDE_V2_AGENT",
        wsi_path="missing.svs",
        output_dir=str(tmp_path / "outputs"),
        mock_mode=True,
    )
    return config, Stage1DatabaseBuilder().build(config)


def test_region_search_reads_stage1_index_without_recaptioning(tmp_path: Path) -> None:
    _, database = _database(tmp_path)
    hits = RegionSearchTool().run(Stage2ToolContext(database=database), query="necrosis", top_k=2)

    assert hits
    assert hits[0].retrieval_reason
    assert hits[0].coordinate
    assert hits[0].representative_inspection_unit_ids
    assert hits[0].top_conch_scores
    assert any(any(field.startswith("conch_retrieval:") for field in hit.matched_fields) for hit in hits)
    assert any(hit.conch_retrieval_cues for hit in hits)
    assert all("query-specific" in cue for hit in hits for cue in hit.conch_retrieval_cues)
    assert all("relatively relevant" not in cue for hit in hits for cue in hit.conch_retrieval_cues)
    assert all(hit.local_verification_status == "requires_patch_inspect" for hit in hits)
    structured_hits = RegionSearchTool().run(Stage2ToolContext(database=database), query="desmoplastic", top_k=2)
    assert structured_hits
    assert any(
        {"caption_for_retrieval", "structured_caption", "pathology_entities"} & set(hit.matched_fields)
        for hit in structured_hits
    )
    for record in database.region_caption_index:
        assert record.indexing_provenance == "stage1_vlm_indexing"


def test_slide_browse_is_query_conditioned_over_static_stage1_data(tmp_path: Path) -> None:
    _, database = _database(tmp_path)
    context = Stage2ToolContext(database=database)

    semantic = SlideLevelBrowseTool().run(
        context,
        query="necrosis and viable tumor",
        mode="semantic",
        top_k=2,
    )
    spatial = SlideLevelBrowseTool().run(
        context,
        query="estimate the extent and heterogeneity of necrosis",
        mode="spatial_coverage",
        top_k=3,
    )

    assert semantic.query == "necrosis and viable tumor"
    assert semantic.mode == "semantic"
    assert semantic.top_k == 2
    assert "Query-conditioned global browse" in semantic.query_related_observation
    assert semantic.representative_region_ids
    assert len(semantic.representative_region_ids) <= 2
    assert semantic.representative_regions
    assert all("caption_status" in region for region in semantic.representative_regions)
    assert spatial.mode == "spatial_coverage"
    assert spatial.spatial_coverage["grid"] == "3x3_level0"
    assert spatial.spatial_coverage["selected_region_count"] <= 3
    assert spatial.representative_region_ids != []


def test_slide_browse_can_run_query_visual_over_stage1_and_candidate_views(tmp_path: Path) -> None:
    config, database = _database(tmp_path)
    calls: list[tuple[list[str], str, list[str]]] = []

    def inspect_global(paths: list[str], metadata: str, labels: list[str]) -> dict:
        calls.append((paths, metadata, labels))
        return {
            "answer": "Retrieved low-magnification views show geographically distributed necrosis.",
            "findings": ["R001 contains a broad necrotic-appearing area."],
            "sufficiency": "partial",
            "recommended_next_step": "patch_inspect",
            "uncertainty": "moderate",
        }

    result = SlideLevelBrowseTool(vlm_inspector=inspect_global).run(
        Stage2ToolContext(
            database=database,
            app_config=config,
            inspection_image_dir=str(tmp_path / "inspect"),
        ),
        query="map necrosis across the slide",
        mode="hybrid",
        top_k=3,
        query_visual=True,
    )

    assert calls
    assert result.query_visual_called is True
    assert result.query_visual_answer.startswith("Retrieved low-magnification")
    assert result.query_visual_findings
    assert result.query_visual_image_paths
    assert "map necrosis across the slide" in calls[0][1]


def test_sufficient_query_visual_exposes_and_validates_finish_without_patch(tmp_path: Path) -> None:
    config, database = _database(tmp_path)
    browse = SlideLevelBrowseTool().run(
        Stage2ToolContext(database=database),
        query="What is the predominant architecture?",
        mode="hybrid",
        top_k=3,
    ).model_copy(
        update={
            "query_visual_called": True,
            "query_visual_answer": "The refreshed views consistently show papillary architecture.",
            "query_visual_findings": ["R001 shows branching papillary structures."],
            "query_visual_sufficiency": "sufficient",
            "query_visual_recommended_next_step": "answer",
        }
    )
    state = AgentState(
        browse_result=browse,
        browse_results={"visual": browse},
    )
    metrics = _reflection_metrics(
        query="What is the predominant architecture?",
        state=state,
        database=database,
        remaining_step_budget=2,
        app_config=config,
    )
    context = Stage2ToolContext(database=database, app_config=config)
    candidates = CandidateActionGenerator().generate(
        query="What is the predominant architecture?",
        state=state,
        context=context,
        metrics=metrics,
        step=2,
        max_steps=8,
        answer_action_enabled=True,
    )
    finish = next(candidate for candidate in candidates if candidate.tool_name == "finish")
    region_id = browse.representative_region_ids[0]
    action = AgentAction(
        tool_name="finish",
        action_id=finish.action_id,
        rationale="The refreshed global visual package is sufficient.",
        finish_payload={
            "answer": "Papillary",
            "answer_text": "Papillary",
            "confidence": "moderate",
            "supporting_region_ids": [region_id],
            "supporting_unit_ids": [],
            "evidence_summary": browse.query_visual_answer,
            "unresolved_evidence": [],
            "human_review_recommended": False,
        },
    )
    valid, reason = ActionValidator().validate(
        action=action,
        candidates=candidates,
        state=state,
        context=context,
        metrics=metrics,
        step=2,
        max_steps=8,
    )

    assert valid, reason


def test_browse_candidate_carries_planner_controlled_parameters() -> None:
    candidate = CandidateAction(
        action_id="browse:test",
        tool_name="slide_level_browse",
        arguments={
            "query": "map necrosis across viable tumor",
            "mode": "spatial_coverage",
            "top_k": 12,
        },
    )

    action = _action_from_candidate(candidate, "Need extent-aware global context.")

    assert action.browse_query == "map necrosis across viable tumor"
    assert action.browse_mode == "spatial_coverage"
    assert action.browse_top_k == 12
    assert action.search_query == ""


def test_region_search_exposes_multi_objective_score_components(tmp_path: Path) -> None:
    _, database = _database(tmp_path)
    hits = RegionSearchTool().run(Stage2ToolContext(database=database), query="tumor morphology", top_k=3)

    assert hits
    expected = {
        "semantic_relevance",
        "tumor_rich_prior",
        "spatial_diversity",
        "diagnostic_informativeness",
        "artifact_background_penalty",
        "morphology_bonus",
    }
    assert all(set(hit.score_components) == expected for hit in hits)
    for hit in hits:
        components = hit.score_components
        expected_score = (
            components["semantic_relevance"]
            + components["tumor_rich_prior"]
            + components["spatial_diversity"]
            + components["diagnostic_informativeness"]
            + components["morphology_bonus"]
            - components["artifact_background_penalty"]
        )
        assert hit.score == round(max(0.0, expected_score), 6)
    assert any(hit.score_components["spatial_diversity"] > 0 for hit in hits[1:])


def test_region_search_ignores_stopword_negation_and_zero_conch_cues(tmp_path: Path) -> None:
    _, database = _database(tmp_path)
    base = database.region_caption_index[0]
    zero_concepts = [item.model_copy(update={"score": 0.0}) for item in base.conch_concept_scores]
    normal_caption = base.structured_caption.model_copy(
        update={
            "histology_caption": "Preserved alveolar architecture with no glandular structures or lumina.",
            "architecture": ["No glandular structures or lumina are identified."],
            "candidate_entities": [],
            "caption_for_retrieval": "preserved alveolar architecture with no glandular structures",
        }
    )
    tumor_caption = base.structured_caption.model_copy(
        update={
            "histology_caption": "Malignant epithelial glands contain true lumina.",
            "architecture": ["Irregular glandular architecture with true lumina."],
            "candidate_entities": ["tumor_epithelial"],
            "caption_for_retrieval": "malignant glandular tumor with true lumina",
        }
    )
    negated_normal = base.model_copy(
        update={
            "region_id": "R_NEGATED_NORMAL",
            "vlm_caption": normal_caption.histology_caption,
            "structured_caption": normal_caption,
            "caption_for_retrieval": normal_caption.caption_for_retrieval,
            "pathology_entities": [],
            "conch_concept_scores": zero_concepts,
                "morphology_scores": {},
        }
    )
    normal_acinar_caption = base.structured_caption.model_copy(
        update={
            "histology_caption": "Thin-walled alveolar spaces contain pink material within lumina.",
            "architecture": ["preserved acinar pattern", "alveolar spaces"],
            "candidate_entities": ["alveolar epithelium"],
            "caption_for_retrieval": "preserved lung alveolar architecture",
        }
    )
    normal_acinar = base.model_copy(
        update={
            "region_id": "R_NORMAL_ACINAR",
            "vlm_caption": normal_acinar_caption.histology_caption,
            "structured_caption": normal_acinar_caption,
            "caption_for_retrieval": normal_acinar_caption.caption_for_retrieval,
            "pathology_entities": ["alveolar epithelium"],
            "conch_concept_scores": zero_concepts,
                "morphology_scores": {},
        }
    )
    tumor = base.model_copy(
        update={
            "region_id": "R_TUMOR",
            "vlm_caption": tumor_caption.histology_caption,
            "structured_caption": tumor_caption,
            "caption_for_retrieval": tumor_caption.caption_for_retrieval,
            "pathology_entities": ["tumor_epithelial"],
            "conch_concept_scores": zero_concepts,
                "morphology_scores": {},
        }
    )
    test_database = database.model_copy(
        update={"region_caption_index": [negated_normal, normal_acinar, tumor]}
    )

    hits = RegionSearchTool().run(
        Stage2ToolContext(database=test_database),
        query="tumor cells arranged in glandular structures with lumina",
        top_k=3,
    )

    assert [hit.region_id for hit in hits] == ["R_TUMOR"]
    assert not any(field.startswith("conch_retrieval:") for field in hits[0].matched_fields)

    morphology_hits = RegionSearchTool().run(
        Stage2ToolContext(database=test_database),
        query="glandular architecture",
        top_k=3,
    )
    assert [hit.region_id for hit in morphology_hits] == ["R_TUMOR"]


def test_growth_pattern_query_downweights_necrosis_roi_but_necrosis_query_does_not(tmp_path: Path) -> None:
    """Regression (ID314): a clear-necrosis ROI cannot show a predominant growth pattern.

    Architecture / predominant-morphology questions apply a mild viability penalty to a
    necrosis-dominant ROI, but the same ROI is never penalized when the question itself
    asks about necrosis (necrosis stays valid diagnostic evidence).
    """
    _, database = _database(tmp_path)
    base = database.region_caption_index[0]
    zero_concepts = [item.model_copy(update={"score": 0.0}) for item in base.conch_concept_scores]
    necrosis_concepts = [
        item.model_copy(update={"score": 0.9 if item.concept == "necrosis" else 0.0})
        for item in base.conch_concept_scores
    ]

    necrosis_caption = base.structured_caption.model_copy(
        update={
            "histology_caption": "Predominantly necrotic tumor with no viable tumor architecture.",
            "architecture": ["solid architectural pattern obscured by necrosis"],
            "necrosis": "Extensive coagulative necrosis identified.",
            "candidate_entities": ["tumor"],
            "caption_for_retrieval": "solid architectural pattern with extensive necrosis",
        }
    )
    viable_caption = base.structured_caption.model_copy(
        update={
            "histology_caption": "Viable tumor with acinar architecture.",
            "architecture": ["acinar architectural pattern"],
            "necrosis": "No necrosis identified.",
            "candidate_entities": ["tumor"],
            "caption_for_retrieval": "acinar architectural pattern viable tumor",
        }
    )
    necrosis_roi = base.model_copy(
        update={
            "region_id": "R_NECROSIS",
            "vlm_caption": necrosis_caption.histology_caption,
            "structured_caption": necrosis_caption,
            "caption_for_retrieval": necrosis_caption.caption_for_retrieval,
            "pathology_entities": ["tumor"],
            "conch_concept_scores": necrosis_concepts,
            "morphology_scores": {},
        }
    )
    viable_roi = base.model_copy(
        update={
            "region_id": "R_VIABLE",
            "vlm_caption": viable_caption.histology_caption,
            "structured_caption": viable_caption,
            "caption_for_retrieval": viable_caption.caption_for_retrieval,
            "pathology_entities": ["tumor"],
            "conch_concept_scores": zero_concepts,
            "morphology_scores": {},
        }
    )
    test_database = database.model_copy(
        update={"region_caption_index": [necrosis_roi, viable_roi]}
    )

    growth_hits = RegionSearchTool().run(
        Stage2ToolContext(database=test_database),
        query="What is the predominant architectural pattern?",
        top_k=2,
    )
    growth_by_id = {hit.region_id: hit for hit in growth_hits}
    necrosis_reason = "viability/architecture-assessability penalty"
    assert growth_by_id["R_NECROSIS"].score_components["artifact_background_penalty"] >= 0.12
    assert any(necrosis_reason in reason for reason in growth_by_id["R_NECROSIS"].why_matches)
    assert growth_by_id["R_VIABLE"].score_components["artifact_background_penalty"] < 0.12
    assert not any(necrosis_reason in reason for reason in growth_by_id["R_VIABLE"].why_matches)
    # Viable ROI outranks the necrosis-dominant ROI for a growth-pattern question.
    assert growth_by_id["R_VIABLE"].score > growth_by_id["R_NECROSIS"].score

    necrosis_hits = RegionSearchTool().run(
        Stage2ToolContext(database=test_database),
        query="Is necrosis present in the tumor?",
        top_k=2,
    )
    necrosis_by_id = {hit.region_id: hit for hit in necrosis_hits}
    assert necrosis_by_id["R_NECROSIS"].score_components["artifact_background_penalty"] < 0.12
    assert not any(
        necrosis_reason in reason for reason in necrosis_by_id["R_NECROSIS"].why_matches
    )


def test_llm_query_generator_rejects_unsupported_initial_hypotheses() -> None:
    generator = LLMSearchQueryGenerator(
        model="stub",
        base_url="stub",
        api_key="stub",
        temperature=0.0,
        timeout=1,
    )
    generator._chat_json = lambda **_: {
        "queries": [
            "tumor-rich epithelial architecture",
            "gland formation and stromal invasion",
            "high-grade cytologic morphology",
        ]
    }

    queries = generator.initial_queries("What is the histologic classification on H&E?")

    assert 2 <= len(queries) <= 4
    assert queries[0] == "tumor-rich epithelial architecture"
    assert all("gland" not in query.lower() for query in queries)
    assert all("high-grade" not in query.lower() for query in queries)
    assert "spatially distinct tumor-rich morphology" in queries


def test_initial_retrieval_rejects_discriminator_but_competing_query_may_use_it(tmp_path: Path) -> None:
    """Regression (ID968): hypothesis-neutral initial retrieval, discriminative competing query.

    The initial search must not introduce a discriminator/differential the question never
    named (positive allowlist, not a finite blacklist), yet the same discriminative phrase
    is allowed once local Patch Inspect evidence exists and a competing-evidence query is
    generated.
    """
    predominant_query = "What is the predominant architectural growth pattern?"
    discriminator = "tumor cell nests with irregular borders and stromal infiltration"

    kept = _filter_noncommittal_initial_queries(
        predominant_query,
        [
            discriminator,
            "representative tumor-rich architecture and cytology",
        ],
    )
    assert discriminator not in kept
    assert "representative tumor-rich architecture and cytology" in kept

    # Competing-evidence queries bypass the initial neutrality filter once local evidence exists.
    _, database = _database(tmp_path)
    context = Stage2ToolContext(database=database)
    state = AgentState()
    state.search_results["representative tumor-rich architecture and cytology"] = RegionSearchTool().run(
        context, query="tumor", top_k=2
    )
    region_id = state.search_results["representative tumor-rich architecture and cytology"][0].region_id
    state.inspections[region_id] = PatchInspectionResult(
        region_id=region_id,
        query=predominant_query,
        claim=predominant_query,
        visual_support="equivocal",
        image_quality="adequate",
        morphology_findings=["irregular nests with focal gland-like spaces"],
        supporting_claims=["cohesive nested growth is present"],
        contradicting_claims=["focal gland-like spaces raise glandular differentiation"],
        uncertainty="moderate",
        verification_status="contradicted",
        confidence=0.5,
    )
    metrics = _reflection_metrics(
        query=predominant_query, state=state, database=database, remaining_step_budget=4
    )

    class _DiscriminativeCompeting:
        def initial_queries(self, query, browse_result=None):
            return _filter_noncommittal_initial_queries(
                query, ["representative tumor-rich architecture and cytology"]
            )

        def competing_plan(self, *, query, state, metrics):
            return CompetingSearchPlan(
                hypotheses=["nested growth", "glandular growth"],
                search_query=discriminator,
                rationale="Distinguish nested versus glandular architecture with local evidence.",
            )

    candidates = CandidateActionGenerator(_DiscriminativeCompeting()).generate(
        query=predominant_query,
        state=state,
        context=context,
        metrics=metrics,
        step=3,
        max_steps=8,
    )
    competing = [candidate for candidate in candidates if "competing_evidence" in candidate.tags]
    assert len(competing) == 1
    assert competing[0].arguments["query"] == discriminator


def _inspection_with_images(tmp_path: Path, region_id: str, support: str) -> PatchInspectionResult:
    observations = []
    image_paths = []
    for role, magnification in (("architecture", 20.0), ("fine_morphology", 40.0)):
        path = tmp_path / f"{region_id}_{role}.jpg"
        path.write_bytes(b"test-image")
        image_paths.append(str(path))
        observations.append(
            LocalInspectionObservation(
                inspection_unit_id=f"{region_id}_{role}",
                unit_type="crop" if role == "architecture" else "patch",
                inspection_role=role,
                level0_bbox=BoundingBox(x=0, y=0, width=512, height=512),
                coordinate="x=0, y=0, w=512, h=512",
                magnification=magnification,
                image_reference=None,
            )
        )
    query = "What architectural growth pattern is present?"
    return PatchInspectionResult(
        region_id=region_id,
        query=query,
        claim=query,
        visual_support="supported",
        architecture_findings=[support],
        image_quality="adequate",
        image_references=image_paths,
        supporting_claims=[support],
        uncertainty="low",
        verification_status="verified",
        confidence=0.85,
        optional_vlm_called=True,
        inspection_observations=observations,
    )


def test_answer_head_balances_architecture_and_detail_across_three_rois(tmp_path: Path) -> None:
    query = "What architectural growth pattern is present?"
    inspections = [
        _inspection_with_images(tmp_path, "R001", "papillary architecture with fibrovascular cores"),
        _inspection_with_images(tmp_path, "R002", "solid nested architecture"),
        _inspection_with_images(tmp_path, "R003", "acinar architecture with lumina"),
    ]
    state = AgentState(inspections={inspection.region_id: inspection for inspection in inspections})

    selection = AgenticSearchRunner()._answer_crop_selection(query=query, state=state, max_crops=6)

    assert len(selection) == 6
    assert {item["region_id"] for item in selection} == {"R001", "R002", "R003"}
    for region_id in {"R001", "R002", "R003"}:
        roi_items = [item for item in selection if item["region_id"] == region_id]
        assert {item["role"] for item in roi_items} == {"architecture", "fine_morphology"}


def test_dominant_pattern_uses_sampled_area_instead_of_strength_sum() -> None:
    query = "What architectural growth pattern is present?"
    inspections = [
        _option_inspection(
            "RC1",
            {"C": [_finding("acinar lumina", strength=2, specificity="specific")]},
            query=query,
        ),
        _option_inspection(
            "RC2",
            {"C": [_finding("acinar glands", strength=2, specificity="specific")]},
            query=query,
        ),
        _option_inspection(
            "RD1",
            {"D": [_finding("solid sheets", strength=1, specificity="compatible")]},
            query=query,
        ),
        _option_inspection(
            "RD2",
            {"D": [_finding("solid nests", strength=1, specificity="compatible")]},
            query=query,
        ),
    ]

    aggregation = _aggregate_roi_evidence(inspections, dominant_pattern=True)

    assert aggregation["option_scores"]["C"]["score"] == 4.0
    assert aggregation["option_scores"]["D"]["score"] == 1.0
    assert aggregation["dominant_pattern_ranking"][0]["area_fraction"] == 0.5
    assert aggregation["dominant_pattern_ranking"][1]["area_fraction"] == 0.5
    assert any(
        detail["type"] == "dominant_pattern_sampled_area_tie"
        for detail in aggregation["conflict_details"]
    )


def test_conflicting_dominant_patterns_receive_equal_answer_crops(tmp_path: Path) -> None:
    query = "What architectural growth pattern is present?"

    def inspection(region_id: str, option: str, finding: EvidenceFinding) -> PatchInspectionResult:
        return _inspection_with_images(tmp_path, region_id, finding.text).model_copy(
            update={
                "query": query,
                "option_assessments": {
                    option: OptionAssessment(findings=[finding]),
                },
            }
        )

    inspections = [
        inspection("RC1", "C", _finding("acinar lumina", strength=2, specificity="specific")),
        inspection("RC2", "C", _finding("acinar glands", strength=2, specificity="specific")),
        inspection("RD1", "D", _finding("solid sheets", strength=1, specificity="compatible")),
        inspection("RD2", "D", _finding("solid nests", strength=1, specificity="compatible")),
    ]
    mixed = _inspection_with_images(tmp_path, "RMIX", "mixed acinar and focal solid growth").model_copy(
        update={
            "query": query,
            "option_assessments": {
                "C": OptionAssessment(
                    findings=[_finding("dominant acinar lumina", strength=2, specificity="specific")]
                ),
                "D": OptionAssessment(
                    findings=[_finding("focal solid nests", strength=1, specificity="compatible")]
                ),
            },
        }
    )
    inspections.append(mixed)
    state = AgentState(inspections={item.region_id: item for item in inspections})

    selection = AgenticSearchRunner()._answer_crop_selection(
        query=query,
        state=state,
        max_crops=6,
    )

    c_count = sum(item["region_id"].startswith("RC") for item in selection)
    d_count = sum(item["region_id"].startswith("RD") for item in selection)
    assert len(selection) == 6
    assert c_count == d_count == 3
    assert {item["region_id"] for item in selection} == {"RC1", "RC2", "RD1", "RD2"}


def test_roi_aggregation_counts_each_region_once_and_tracks_contradiction(tmp_path: Path) -> None:
    first = _inspection_with_images(tmp_path, "R001", "papillary fronds with fibrovascular cores")
    first = first.model_copy(
        update={
            "supporting_claims": [
                "papillary fronds with fibrovascular cores",
                "Absence of keratin pearls rules out squamous differentiation",
            ]
        }
    )
    second = _inspection_with_images(tmp_path, "R002", "papillary architecture with fibrovascular cores")
    third = _inspection_with_images(tmp_path, "R003", "solid nested architecture")
    third = third.model_copy(
        update={
            "contradicting_claims": ["No papillary architecture or fibrovascular cores are identified"],
        }
    )

    aggregation = _aggregate_roi_evidence([first, first, second, third])

    assert aggregation["roi_count"] == 3
    papillary = next(theme for theme in aggregation["consensus_themes"] if "papillary" in theme["theme"].lower())
    assert set(papillary["supporting_roi_ids"]) == {"R001", "R002"}
    assert papillary["contradicting_roi_ids"] == ["R003"]
    assert not any("absence of keratin" in theme["theme"].lower() for theme in aggregation["consensus_themes"])


def _option_inspection(
    region_id: str,
    option_findings: dict[str, list[EvidenceFinding]],
    *,
    query: str = "tumor epithelial morphology",
    unit_id: str | None = None,
) -> PatchInspectionResult:
    return PatchInspectionResult(
        region_id=region_id,
        query=query,
        claim=query,
        visual_support="equivocal",
        image_quality="adequate",
        inspected_unit_ids=[unit_id or f"{region_id}_P001"],
        morphology_findings=["epithelial malignant neoplasm"],
        uncertainty="moderate",
        verification_status="not_verified",
        confidence=0.8,
        option_assessments={
            option: OptionAssessment(findings=findings)
            for option, findings in option_findings.items()
        },
    )


def _finding(
    text: str,
    *,
    strength: int,
    specificity: str,
    confidence: float = 1.0,
) -> EvidenceFinding:
    return EvidenceFinding(
        text=text,
        polarity="positive" if strength > 0 else "negative",
        strength=strength,
        specificity=specificity,
        confidence=confidence,
        morphology_basis=text,
    )


def test_malignant_neoplasm_query_uses_all_query_local_inspections(tmp_path: Path) -> None:
    _, database = _database(tmp_path)
    query = "Which malignant neoplasm is present?"
    inspections = [
        _option_inspection("R001", {"A": [_finding("gland formation", strength=2, specificity="specific")]}),
        _option_inspection("R002", {"C": [_finding("nested epithelial growth", strength=1, specificity="compatible")]}),
    ]
    state = AgentState(inspections={item.region_id: item for item in inspections})

    evidence = AgenticSearchRunner()._render_evidence_for_answer(query=query, state=state)
    answer = AgenticSearchRunner()._compose_answer(query=query, state=state)
    metrics = _reflection_metrics(
        query=query,
        state=state,
        database=database,
        remaining_step_budget=2,
    )

    assert "2 ROI(s)" in evidence
    assert set(answer["inspected_units"]) == {"R001_P001", "R002_P001"}
    assert metrics.distinct_target_rois == 2
    assert metrics.claim_polarity_status != "no_local_inspection"


def test_specific_a_outweighs_three_weak_compatible_c_rois() -> None:
    inspections = [
        _option_inspection("R001", {"A": [_finding("true gland lumen", strength=2, specificity="specific")]}),
        *[
            _option_inspection(
                f"R00{index}",
                {"C": [_finding("nonspecific epithelial nest", strength=1, specificity="compatible")]},
            )
            for index in range(2, 5)
        ],
    ]

    aggregation = _aggregate_roi_evidence(inspections)

    assert aggregation["top_option"] == "A"
    assert aggregation["option_scores"]["A"]["score"] == 2.0
    assert aggregation["option_scores"]["C"]["score"] == 1.5


def test_negative_evidence_for_a_does_not_create_positive_c_evidence() -> None:
    inspection = _option_inspection(
        "R001",
        {
            "A": [_finding("no glands seen", strength=-1, specificity="absence_only")],
            "C": [],
        },
    )

    aggregation = _aggregate_roi_evidence([inspection])

    assert aggregation["option_scores"]["A"]["score"] == -0.25
    assert aggregation["option_scores"]["C"]["positive_score"] == 0.0
    assert aggregation["option_scores"]["C"]["positive_findings"] == []


def test_strong_positive_a_and_c_trigger_option_conflict() -> None:
    aggregation = _aggregate_roi_evidence(
        [
            _option_inspection("R001", {"A": [_finding("intracellular mucin", strength=2, specificity="specific")]}),
            _option_inspection("R002", {"C": [_finding("keratin pearl", strength=2, specificity="specific")]}),
        ]
    )

    assert aggregation["conflict"] is True
    assert any(
        detail["type"] == "multiple_options_have_strong_positive_evidence"
        for detail in aggregation["conflict_details"]
    )


def test_overlapping_rois_and_repeat_inspections_do_not_repeat_weight() -> None:
    first = _option_inspection(
        "R001",
        {"A": [_finding("gland lumen", strength=2, specificity="specific")]},
    )
    overlapping = _option_inspection(
        "R002",
        {"A": [_finding("gland lumen", strength=2, specificity="specific")]},
    )
    boxes = {
        "R001": BoundingBox(x=0, y=0, width=100, height=100),
        "R002": BoundingBox(x=10, y=10, width=100, height=100),
    }
    without_reliable_boxes = _aggregate_roi_evidence([first, overlapping])

    aggregation = _aggregate_roi_evidence(
        [first, first, overlapping],
        region_bboxes=boxes,
    )

    assert without_reliable_boxes["option_scores"]["A"]["score"] == 4.0
    assert aggregation["roi_count"] == 2
    assert len(aggregation["spatial_groups"]) == 1
    assert aggregation["option_scores"]["A"]["score"] == 2.0


def test_same_spatial_group_preserves_positive_and_negative_conflict() -> None:
    inspection = _option_inspection(
        "R001",
        {
            "A": [
                _finding("definite gland lumen", strength=2, specificity="specific"),
                _finding("strong exclusionary morphology", strength=-2, specificity="specific"),
            ]
        },
    )

    aggregation = _aggregate_roi_evidence([inspection])
    contribution = aggregation["group_option_contributions"][0]

    assert contribution["positive_contribution"] == 2.0
    assert contribution["negative_contribution"] == -2.0
    assert aggregation["option_scores"]["A"]["score"] == 0.0
    assert any(
        detail["type"] == "within_spatial_group_opposition"
        for detail in aggregation["conflict_details"]
    )


def test_clear_specific_option_evidence_remains_non_conflicting() -> None:
    aggregation = _aggregate_roi_evidence(
        [
            _option_inspection(
                "R001",
                {
                    "A": [_finding("gland formation with mucin", strength=2, specificity="specific")],
                    "B": [],
                    "C": [],
                    "D": [],
                },
            )
        ]
    )

    assert aggregation["top_option"] == "A"
    assert aggregation["conflict"] is False
    assert aggregation["absolute_margin"] == 2.0
    assert aggregation["relative_margin"] == 1.0


def test_relative_margin_detects_close_scores_across_many_rois() -> None:
    inspections = [
        *[
            _option_inspection(
                f"RA{index}",
                {"A": [_finding(f"A-specific finding {index}", strength=2, specificity="specific")]},
            )
            for index in range(5)
        ],
        *[
            _option_inspection(
                f"RC{index}",
                {"C": [_finding(f"C-specific finding {index}", strength=2, specificity="specific")]},
            )
            for index in range(4)
        ],
    ]

    aggregation = _aggregate_roi_evidence(inspections)

    assert aggregation["absolute_margin"] == 2.0
    assert aggregation["relative_margin"] < 0.15
    assert any(
        detail["type"] == "low_top_two_margin"
        for detail in aggregation["conflict_details"]
    )


class _StubContrastiveQueryGenerator:
    def initial_queries(self, query, browse_result=None):
        return ["question-conditioned tumor architecture", "representative lesional cytology"]

    def competing_plan(self, *, query, state, metrics):
        return CompetingSearchPlan(
            hypotheses=["solid epithelial proliferation", "gland-forming epithelial proliferation"],
            search_query="glandular lumina versus cohesive solid sheets",
            rationale="Distinguish the conflicting architectural observations.",
        )


def test_conflicting_evidence_adds_competing_search_candidate(tmp_path: Path) -> None:
    _, database = _database(tmp_path)
    context = Stage2ToolContext(database=database)
    state = AgentState()
    state.search_results["question-conditioned tumor architecture"] = RegionSearchTool().run(
        context, query="tumor", top_k=2
    )
    region_id = state.search_results["question-conditioned tumor architecture"][0].region_id
    state.inspections[region_id] = PatchInspectionResult(
        region_id=region_id,
        query="What architecture is present?",
        claim="What architecture is present?",
        visual_support="equivocal",
        image_quality="adequate",
        morphology_findings=["solid sheets with focal lumen-like spaces"],
        supporting_claims=["cohesive solid epithelial growth is present"],
        contradicting_claims=["focal lumen-like spaces raise glandular differentiation"],
        uncertainty="moderate",
        verification_status="contradicted",
        confidence=0.5,
    )
    metrics = _reflection_metrics(
        query="What architecture is present?",
        state=state,
        database=database,
        remaining_step_budget=4,
    )

    candidates = CandidateActionGenerator(_StubContrastiveQueryGenerator()).generate(
        query="What architecture is present?",
        state=state,
        context=context,
        metrics=metrics,
        step=3,
        max_steps=8,
    )

    competing = [candidate for candidate in candidates if "competing_evidence" in candidate.tags]
    assert len(competing) == 1
    assert competing[0].arguments["query"] == "glandular lumina versus cohesive solid sheets"


def test_generated_primary_and_competing_queries_remain_answer_relevant(tmp_path: Path) -> None:
    _, database = _database(tmp_path)
    state = AgentState()
    primary_query = "irregular epithelial architecture"
    competing_query = "glandular lumina versus cohesive solid sheets"
    base_hits = RegionSearchTool().run(Stage2ToolContext(database=database), query="tumor", top_k=1)
    state.search_results[primary_query] = [base_hits[0].model_copy(update={"query": primary_query})]
    state.search_results[competing_query] = [base_hits[0].model_copy(update={"query": competing_query})]
    state.search_roles = {
        primary_query: "primary",
        competing_query: "competing_evidence",
    }

    hits = [hit for result in state.search_results.values() for hit in result]
    relevant = _query_relevant_hits(
        query="What is the histologic classification?",
        state=state,
        hits=hits,
    )

    assert relevant == hits


def test_candidate_actions_expose_only_database_tools(tmp_path: Path) -> None:
    _, database = _database(tmp_path)
    state = AgentState()
    metrics = _reflection_metrics(
        query="Is there necrosis?",
        state=state,
        database=database,
        remaining_step_budget=0,
    )

    candidates = CandidateActionGenerator().generate(
        query="Is there necrosis?",
        state=state,
        context=Stage2ToolContext(database=database),
        metrics=metrics,
        step=8,
        max_steps=8,
    )

    assert candidates
    assert {candidate.tool_name for candidate in candidates} <= {
        "slide_level_browse",
        "region_search",
        "patch_inspect",
    }
    assert not any(candidate.tool_name in {"stop", "human_review"} for candidate in candidates)


def test_agent_writes_dynamic_evidence_bank_separate_from_static_database(tmp_path: Path) -> None:
    config, database = _database(tmp_path)
    result = AgenticSearchRunner().run(
        database=database,
        query="Is there necrosis?",
        output_dir=config.case_output_dir,
        source_database_path=database.slide_registry.index_paths["database"],
    )

    assert result.evidence_bank_path.exists()
    assert result.answer_path.exists()
    assert result.evidence_bank.source_database_path == database.slide_registry.index_paths["database"]
    tool_names = [item.tool_name for item in result.evidence_bank.items]
    assert tool_names[0] == "region_search"
    assert "patch_inspect" in tool_names
    assert "slide_level_browse" not in tool_names
    assert result.evidence_bank.items[0].rationale
    assert result.evidence_bank.planner_trace
    assert result.evidence_bank.planner_trace[0]["reflection_metrics"]
    assert result.evidence_bank.planner_trace[0]["candidate_actions"]
    assert result.evidence_bank.diagnostic_passes
    assert result.answer["tool_trace"]
    assert result.answer["diagnostic_passes"]
    assert result.answer["evidence_sufficiency"] in {"insufficient", "human_review"}
    assert "Current evidence is inconclusive" in result.answer["answer"]
    assert "CONCH was used only as ROI retrieval cues" in result.answer["answer"]
    assert any(item.evidence_type == "retrieval_cue" for item in result.evidence_bank.items) or any(
        item.evidence_type == "visible_caption_evidence" for item in result.evidence_bank.items
    )
    assert any(
        item.tool_name == "patch_inspect" and item.payload["verification_status"] == "not_verified"
        for item in result.evidence_bank.items
    )
    assert result.answer["database_boundary"].startswith("Stage 2")


def test_patch_inspect_uses_query_time_vlm_for_claim_specific_verification(tmp_path: Path) -> None:
    _, database = _database(tmp_path)
    region_id = database.region_caption_index[0].region_id
    first_unit_id = database.region_caption_index[0].linked_inspection_unit_ids[0]
    for record in database.patch_crop_inspection_index:
        if record.inspection_unit_id == first_unit_id:
            record.cell_level_features["stardist_nuclei_count"] = 12.0

    def fake_vlm_inspector(image_paths, metadata_text, labels):
        assert image_paths
        assert all(Path(path).suffix == ".jpg" for path in image_paths)
        assert "candidate_claim" in metadata_text
        assert "inspection_question" in metadata_text
        metadata = json.loads(metadata_text)
        assert metadata["inspection_question"] == "Is there necrosis?"
        assert metadata["inspection_units"][0]["cell_level_features"]["stardist_nuclei_count"] == 12.0
        assert labels
        return {
            "region_id": region_id,
            "claim": "necrosis",
            "visual_support": "supported",
            "architecture_findings": ["20x crop shows necrotic-appearing debris within the sampled region"],
            "fine_morphology_findings": ["40x patch shows acellular eosinophilic debris"],
            "supporting_claims": ["necrotic debris is visible in the inspected local units"],
            "contradicting_claims": [],
            "image_quality": "adequate",
            "uncertainty": "low",
            "confidence": 0.82,
            "evidence_units": [
                {
                    "unit_id": first_unit_id,
                    "magnification": "20x",
                    "inspection_role": "architecture",
                    "finding": "necrotic-appearing debris is visible",
                    "supports_claim": True,
                },
                {
                    "unit_id": "INVENTED_P999",
                    "magnification": "40x",
                    "inspection_role": "cellular_detail",
                    "finding": "this invented unit must be ignored",
                    "supports_claim": True,
                },
            ],
        }

    result = PatchInspectTool(vlm_inspector=fake_vlm_inspector).run(
        Stage2ToolContext(database=database, inspection_image_dir=str(tmp_path / "inspect_inputs")),
        region_id,
        query="Is there necrosis?",
        optional_vlm_on_inspect=True,
    )

    assert result.optional_vlm_called
    assert result.claim == "Is there necrosis?"
    assert result.visual_support == "supported"
    assert result.verification_status == "verified"
    assert result.confidence == 0.82
    assert result.supporting_claims
    assert result.evidence_units
    assert all(unit.unit_id != "INVENTED_P999" for unit in result.evidence_units)


def test_patch_inspect_parses_all_option_findings_in_one_vlm_call(tmp_path: Path) -> None:
    _, database = _database(tmp_path)
    region_id = database.region_caption_index[0].region_id
    calls = 0
    query = (
        "Which malignant neoplasm is present?\n"
        "Options:\n"
        "A. Pulmonary adenocarcinoma\n"
        "B. Small cell carcinoma\n"
        "C. Squamous cell carcinoma\n"
        "D. Large cell neuroendocrine carcinoma"
    )

    def fake_vlm_inspector(image_paths, metadata_text, labels):
        nonlocal calls
        calls += 1
        metadata = json.loads(metadata_text)
        assert [item["letter"] for item in metadata["question_options"]] == ["A", "B", "C", "D"]
        return {
            "visual_support": "equivocal",
            "image_quality": "adequate",
            "uncertainty": "moderate",
            "confidence": 0.7,
            "option_assessments": {
                "A": {
                    "findings": [
                        {
                            "text": "gland lumen",
                            "polarity": "positive",
                            "strength": 2,
                            "specificity": "specific",
                            "confidence": 0.9,
                            "morphology_basis": "visible gland lumen",
                        },
                        {
                            "text": "mucin not seen",
                            "polarity": "negative",
                            "strength": -2,
                            "specificity": "specific",
                            "confidence": 0.8,
                            "morphology_basis": "no mucin in sampled fields",
                        },
                    ],
                    "overall_support_level": 1,
                },
                "B": {"findings": [], "overall_support_level": 0},
                "C": {
                    "findings": [
                        {
                            "text": "epithelial nests",
                            "polarity": "positive",
                            "strength": 1,
                            "specificity": "compatible",
                            "confidence": 0.6,
                            "morphology_basis": "nonspecific nested growth",
                        },
                        {
                            "text": "No glands are seen, favoring squamous carcinoma",
                            "polarity": "positive",
                            "strength": 2,
                            "specificity": "specific",
                            "confidence": 0.9,
                            "morphology_basis": "absence of gland formation",
                        }
                    ],
                    "overall_support_level": 1,
                },
                "D": {
                    "findings": [
                        {
                            "text": "Cohesive solid sheets lacking glandular lumina",
                            "polarity": "positive",
                            "strength": 2,
                            "specificity": "specific",
                            "confidence": 0.9,
                            "morphology_basis": "Solid nests are present without gland formation",
                        }
                    ],
                    "overall_support_level": 2,
                },
                "E": {"findings": [], "overall_support_level": 2},
            },
        }

    result = PatchInspectTool(vlm_inspector=fake_vlm_inspector).run(
        Stage2ToolContext(database=database, inspection_image_dir=str(tmp_path / "inspect_inputs")),
        region_id,
        query=query,
        optional_vlm_on_inspect=True,
    )

    assert calls == 1
    assert set(result.option_assessments) == {"A", "B", "C", "D"}
    assert result.option_assessments["A"].findings[1].strength == -1
    assert result.option_assessments["A"].findings[1].specificity == "absence_only"
    assert len(result.option_assessments["C"].findings) == 1
    assert result.option_assessments["C"].findings[0].specificity == "compatible"
    assert result.option_assessments["D"].findings[0].polarity == "positive"
    assert result.option_assessments["D"].findings[0].strength == 2
    restored = PatchInspectionResult(**result.model_dump(mode="json"))
    assert restored.option_assessments == result.option_assessments


def test_subtype_query_does_not_expand_to_fixed_morphology_searches() -> None:
    query = (
        "What is the most likely lung tumor type/subtype on this slide: "
        "adenocarcinoma, squamous cell carcinoma, small cell carcinoma, or other?"
    )

    # Phase 2: the option/keyword collapse was removed; the inspection claim is the
    # verbatim user query so Patch Inspect can operate as an open-ended visual VQA tool.
    assert _candidate_claim_from_query(query) == query
    searches = _candidate_search_queries(query, None)

    assert "tumor epithelial" in searches
    assert "glandular acinar tumor" not in searches
    assert "squamous keratinization intercellular bridges" not in searches
    assert "small round blue cells neuroendocrine nuclear molding" not in searches


def _morphology_inspection(
    region_id: str,
    text: str,
    *,
    visual_support: str = "supported",
    verification_status: str = "verified",
    contradicting: list[str] | None = None,
    image_quality: str = "adequate",
) -> PatchInspectionResult:
    return PatchInspectionResult(
        region_id=region_id,
        query="morphology evidence",
        claim="morphology evidence",
        visual_support=visual_support,
        inspected_unit_ids=[f"{region_id}_C001"],
        selected_units=[f"{region_id}_C001"],
        architecture_findings=[text],
        fine_morphology_findings=[text],
        morphology_findings=[text],
        cellular_findings=[],
        supporting_claims=[text] if visual_support == "supported" else [],
        contradicting_claims=list(contradicting or []),
        uncertainty="low" if verification_status == "verified" else "moderate",
        verification_status=verification_status,
        verified_evidence=[text] if verification_status == "verified" else [],
        confidence=0.85,
        image_quality=image_quality,
    )


def test_morphology_status_requires_verified_family_specific_visual_evidence() -> None:
    partial_keratin = _morphology_inspection(
        "R1",
        "Dense eosinophilic cytoplasm and possible keratin are present in solid tumor nests.",
    )
    confirmed_keratin = _morphology_inspection(
        "R2",
        "An unequivocal keratin pearl is confirmed in viable malignant epithelium.",
    )
    small_blue_partial = _morphology_inspection(
        "R3",
        "Small blue cells show high N:C ratio with crush artifact and crowding.",
    )

    assert _morphology_family_status(
        MorphologyEvidenceFamily.KERATINIZING_ARCHITECTURE,
        [partial_keratin],
    ) == MorphologyEvidenceStatus.PARTIALLY_SUPPORTED
    assert _morphology_family_status(
        MorphologyEvidenceFamily.KERATINIZING_ARCHITECTURE,
        [confirmed_keratin],
    ) == MorphologyEvidenceStatus.CONFIRMED_PRESENT
    assert _morphology_family_status(
        MorphologyEvidenceFamily.SMALL_BLUE_CELL_HIGH_GRADE_PATTERN,
        [small_blue_partial],
    ) == MorphologyEvidenceStatus.PARTIALLY_SUPPORTED


def test_confounders_do_not_confirm_gland_papillary_or_lepidic_families() -> None:
    gland = _morphology_inspection("RG", "Gland-like round spaces are favored to be pseudolumina.")
    papillary = _morphology_inspection(
        "RP",
        "Possible papillary fragments with a fibrovascular core are confounded by a tissue fold.",
    )
    lepidic = _morphology_inspection(
        "RL",
        "Possible lepidic-like alveolar lining is favored to represent reactive pneumocytes.",
    )

    assert _morphology_family_status(
        MorphologyEvidenceFamily.GLANDULAR_ACINAR_ARCHITECTURE,
        [gland],
    ) == MorphologyEvidenceStatus.PARTIALLY_SUPPORTED
    assert _morphology_family_status(
        MorphologyEvidenceFamily.PAPILLARY_ARCHITECTURE,
        [papillary],
    ) == MorphologyEvidenceStatus.CONFLICTING
    assert _morphology_family_status(
        MorphologyEvidenceFamily.LEPIDIC_ARCHITECTURE,
        [lepidic],
    ) == MorphologyEvidenceStatus.CONFLICTING


def test_single_negative_region_cannot_adequately_exclude_morphology_family() -> None:
    first = _morphology_inspection(
        "R1",
        "No keratin pearl or unequivocal keratinization is identified in this representative field.",
        visual_support="not_supported",
        verification_status="contradicted",
    )
    second = _morphology_inspection(
        "R2",
        "No keratin pearl or intercellular bridge is identified in this separate representative field.",
        visual_support="not_supported",
        verification_status="contradicted",
    )

    assert _morphology_family_status(
        MorphologyEvidenceFamily.KERATINIZING_ARCHITECTURE,
        [first],
    ) == MorphologyEvidenceStatus.NOT_ASSESSED
    assert _morphology_family_status(
        MorphologyEvidenceFamily.KERATINIZING_ARCHITECTURE,
        [first, second],
    ) == MorphologyEvidenceStatus.ADEQUATELY_EXCLUDED


def test_direct_morphology_gap_generates_family_tagged_ordinary_region_search(
    tmp_path: Path,
) -> None:
    _, database = _database(tmp_path)
    context = Stage2ToolContext(database=database)
    query = "Are keratin pearls present in the tumor?"
    hits = RegionSearchTool().run(context, query="representative tumor-rich architecture", top_k=1)
    state = AgentState(
        browse_result=SlideLevelBrowseTool().run(context),
        search_results={"representative tumor-rich architecture": hits},
        search_roles={"representative tumor-rich architecture": "primary"},
        inspections={
            hits[0].region_id: _morphology_inspection(
                hits[0].region_id,
                "Dense eosinophilic cytoplasm with possible keratin, but no definite pearl.",
            )
        },
    )
    metrics = _reflection_metrics(
        query=query,
        state=state,
        database=database,
        remaining_step_budget=4,
    )
    morphology_candidates = [
        candidate
        for candidate in CandidateActionGenerator().generate(
            query=query,
            state=state,
            context=context,
            metrics=metrics,
            step=4,
            max_steps=8,
        )
        if "morphology_evidence_family" in candidate.tags
    ]

    assert metrics.morphology_evidence_needs[0].family == MorphologyEvidenceFamily.KERATINIZING_ARCHITECTURE
    assert morphology_candidates
    assert morphology_candidates[0].tool_name == "region_search"
    assert (
        morphology_candidates[0].target_evidence_family
        == MorphologyEvidenceFamily.KERATINIZING_ARCHITECTURE.value
    )

    low_budget_metrics = _reflection_metrics(
        query=query,
        state=state,
        database=database,
        remaining_step_budget=1,
    )
    low_budget_candidates = CandidateActionGenerator().generate(
        query=query,
        state=state,
        context=context,
        metrics=low_budget_metrics,
        step=8,
        max_steps=8,
    )
    assert not any("morphology_evidence_family" in candidate.tags for candidate in low_budget_candidates)


def test_high_morphology_scores_do_not_create_need_without_relevance(tmp_path: Path) -> None:
    _, database = _database(tmp_path)
    context = Stage2ToolContext(database=database)
    hits = RegionSearchTool().run(context, query="necrosis", top_k=1)
    state = AgentState(
        browse_result=SlideLevelBrowseTool().run(context),
        search_results={"necrosis": hits},
        search_roles={"necrosis": "primary"},
        inspections={
            hits[0].region_id: _morphology_inspection(
                hits[0].region_id,
                "Geographic coagulative necrosis is confirmed.",
            )
        },
    )

    needs = _derive_morphology_evidence_needs(
        query="Is necrosis present?",
        state=state,
        database=database,
    )

    assert needs == []
    assert _confirmed_visual_evidence(list(state.inspections.values())) == [
        "Geographic coagulative necrosis is confirmed."
    ]


def test_unresolved_families_are_priority_bounded_to_two_search_candidates(
    tmp_path: Path,
) -> None:
    _, database = _database(tmp_path)
    context = Stage2ToolContext(database=database)
    query = "Classify the histologic tumor type using the available H&E evidence."
    hits = RegionSearchTool().run(context, query="representative tumor-rich architecture", top_k=1)
    state = AgentState(
        browse_result=SlideLevelBrowseTool().run(context),
        search_results={"representative tumor-rich architecture": hits},
        search_roles={"representative tumor-rich architecture": "primary"},
        inspections={
            hits[0].region_id: _morphology_inspection(
                hits[0].region_id,
                "A malignant epithelial tumor is present, but differentiation is not yet characterized.",
            )
        },
    )
    metrics = _reflection_metrics(
        query=query,
        state=state,
        database=database,
        remaining_step_budget=4,
    )
    morphology_candidates = [
        candidate
        for candidate in CandidateActionGenerator().generate(
            query=query,
            state=state,
            context=context,
            metrics=metrics,
            step=4,
            max_steps=8,
        )
        if "morphology_evidence_family" in candidate.tags
    ]

    assert len(metrics.morphology_evidence_needs) == 5
    assert len(morphology_candidates) == 2
    assert all(candidate.tool_name == "region_search" for candidate in morphology_candidates)


def test_mcq_options_create_low_priority_needs_without_bypassing_initial_evidence(
    tmp_path: Path,
) -> None:
    _, database = _database(tmp_path)
    needs = _derive_morphology_evidence_needs(
        query=(
            "Question: Which growth pattern predominates?\n"
            "Options: A. acinar B. solid C. papillary D. lepidic"
        ),
        state=AgentState(),
        database=database,
    )

    by_family = {need.family: need for need in needs}
    assert by_family[MorphologyEvidenceFamily.GLANDULAR_ACINAR_ARCHITECTURE].priority == 0.4
    assert by_family[MorphologyEvidenceFamily.PAPILLARY_ARCHITECTURE].priority == 0.4
    assert by_family[MorphologyEvidenceFamily.LEPIDIC_ARCHITECTURE].priority == 0.4


def test_region_search_family_mapping_is_deterministic_and_bonus_is_retrieval_only(
    tmp_path: Path,
) -> None:
    _, database = _database(tmp_path)
    context = Stage2ToolContext(database=database)

    hits = RegionSearchTool().run(
        context,
        query="look for unresolved visual evidence",
        top_k=3,
        target_evidence_family=MorphologyEvidenceFamily.PAPILLARY_ARCHITECTURE,
    )
    no_family_hits = RegionSearchTool().run(
        context,
        query="desmoplastic stroma",
        top_k=3,
    )

    assert hits
    assert all(hit.matched_morphology_concept == "morph_papillary_architecture" for hit in hits)
    assert all(hit.target_evidence_family == MorphologyEvidenceFamily.PAPILLARY_ARCHITECTURE for hit in hits)
    assert all(hit.morphology_bonus > 0 for hit in hits)
    assert all(hit.morphology_bonus == 0 for hit in no_family_hits)
    assert _confirmed_visual_evidence([]) == []


def test_subtype_report_preserves_morphology_suggestion_despite_human_review_boundary(tmp_path: Path) -> None:
    _, database = _database(tmp_path)
    query = (
        "What is the most likely lung tumor type/subtype on this slide: "
        "adenocarcinoma, squamous cell carcinoma, small cell carcinoma, or other?"
    )
    hits = RegionSearchTool().run(Stage2ToolContext(database=database), query="tumor glands", top_k=3)
    assert len(hits) >= 2

    inspections = {}
    support_texts = [
        "Morphology most consistent with lung adenocarcinoma (acinar/papillary pattern), given gland-forming architecture and epithelial cytology",
        "Morphology most consistent with lung adenocarcinoma (acinar/glandular pattern) based on gland-forming epithelial clusters, columnar cells, and luminal architecture",
        "Morphology most consistent with non-small cell carcinoma; features lean toward adenocarcinoma over squamous due to lack of keratinization or intercellular bridges",
    ]
    for hit, support in zip(hits[:3], support_texts):
        inspections[hit.region_id] = PatchInspectionResult(
            region_id=hit.region_id,
            query=query,
            claim="lung tumor subtype differential",
            visual_support="equivocal",
            inspected_unit_ids=[f"{hit.region_id}_C001", f"{hit.region_id}_P001"],
            selected_units=[f"{hit.region_id}_C001", f"{hit.region_id}_P001"],
            morphology_findings=[support],
            cellular_findings=[],
            supporting_claims=[support],
            contradicting_claims=[
                "No squamous differentiation (keratinization, intercellular bridges, squamous nests) observed",
                "No small blue cells, nuclear molding, or crush artifact to support small cell carcinoma",
                "Absence of definitive mucin production prevents final adenocarcinoma confirmation",
            ],
            uncertainty="moderate",
            verification_status="contradicted",
            verified_evidence=[],
            confidence=0.5,
            image_quality="adequate",
            optional_vlm_called=True,
        )

    state = AgentState(
        search_results={"tumor glands": hits},
        inspections=inspections,
        human_review_reason="Maximum diagnostic passes reached before final diagnostic certainty.",
    )

    answer = AgenticSearchRunner()._compose_answer(query=query, state=state)

    assert answer["evidence_sufficiency"] == "subtype-suggestive-limited"
    assert answer["subtype_decision_status"] == "subtype-suggestive-limited"
    assert answer["most_likely_subtype"] == "adenocarcinoma"
    assert answer["confidence"] == "moderate"
    assert answer["subtype_impression"]["most_likely_subtype"] == "adenocarcinoma"
    assert answer["subtype_impression"]["needs_human_review_or_ihc"] is True
    assert len(answer["subtype_evidence_matrix"]) == 3
    assert all(row["adenocarcinoma_support"] == "supportive" for row in answer["subtype_evidence_matrix"])
    assert all(row["squamous_support"] == "absent" for row in answer["subtype_evidence_matrix"])
    assert answer["remaining_uncertainty"]
    assert "Morphology-based impression favors adenocarcinoma" in answer["answer"]
    assert "not a final diagnosis" in answer["answer"]
    assert "Human review/IHC remains recommended" in answer["answer"]


def test_subtype_report_differential_limited_tracks_focused_reinspection(tmp_path: Path) -> None:
    _, database = _database(tmp_path)
    query = (
        "What is the most likely lung tumor type/subtype on this slide: "
        "adenocarcinoma, squamous cell carcinoma, small cell carcinoma, or other?"
    )
    hits = RegionSearchTool().run(Stage2ToolContext(database=database), query="tumor glands", top_k=2)
    assert len(hits) >= 2
    first_region = hits[0].region_id
    second_region = hits[1].region_id
    state = AgentState(
        search_results={"tumor glands": hits},
        inspections={
            first_region: PatchInspectionResult(
                region_id=first_region,
                query=query,
                claim="lung tumor subtype differential",
                visual_support="equivocal",
                inspected_unit_ids=[f"{first_region}_C001", f"{first_region}_P001"],
                selected_units=[f"{first_region}_C001", f"{first_region}_P001"],
                morphology_findings=[
                    "Morphology most consistent with lung adenocarcinoma, with glandular/acinar architecture"
                ],
                cellular_findings=[],
                supporting_claims=[
                    "Morphology most consistent with lung adenocarcinoma, with glandular/acinar architecture"
                ],
                contradicting_claims=[
                    "No squamous differentiation or intercellular bridges observed",
                    "No nuclear molding or crush artifact to support small cell carcinoma",
                ],
                uncertainty="moderate",
                verification_status="contradicted",
                verified_evidence=[],
                confidence=0.58,
                image_quality="adequate",
                optional_vlm_called=True,
            ),
            f"reinspect:{first_region}:focus_mucin_lumina": PatchInspectionResult(
                region_id=first_region,
                query=query,
                claim="lung tumor subtype differential",
                visual_support="equivocal",
                inspected_unit_ids=[f"{first_region}_C002", f"{first_region}_P002"],
                selected_units=[f"{first_region}_C002", f"{first_region}_P002"],
                morphology_findings=["Luminal architecture is suggested, but mucin is not definitive on H&E"],
                cellular_findings=[],
                supporting_claims=["Luminal architecture is suggested, but mucin is not definitive on H&E"],
                contradicting_claims=["Absence of definitive mucin prevents final adenocarcinoma confirmation"],
                uncertainty="moderate",
                verification_status="contradicted",
                verified_evidence=[],
                confidence=0.52,
                image_quality="adequate",
                optional_vlm_called=True,
            ),
            second_region: PatchInspectionResult(
                region_id=second_region,
                query=query,
                claim="lung tumor subtype differential",
                visual_support="equivocal",
                inspected_unit_ids=[f"{second_region}_C001", f"{second_region}_P001"],
                selected_units=[f"{second_region}_C001", f"{second_region}_P001"],
                morphology_findings=["Morphology leans toward adenocarcinoma but remains limited"],
                cellular_findings=[],
                supporting_claims=["Morphology leans toward adenocarcinoma but remains limited"],
                contradicting_claims=[
                    "No keratinization to support squamous cell carcinoma",
                    "No small blue cells to support small cell carcinoma",
                ],
                uncertainty="moderate",
                verification_status="contradicted",
                verified_evidence=[],
                confidence=0.55,
                image_quality="adequate",
                optional_vlm_called=True,
            ),
        },
    )

    answer = AgenticSearchRunner()._compose_answer(query=query, state=state)

    assert answer["evidence_sufficiency"] == "differential-limited"
    assert answer["subtype_decision_status"] == "differential-limited"
    assert answer["most_likely_subtype"] == "adenocarcinoma"
    assert len(answer["subtype_evidence_matrix"]) == 2
    assert answer["focused_reinspection_performed"] == [
        {
            "region_id": first_region,
            "inspection_strategy": "focus_mucin_lumina",
            "attempt_key": f"reinspect:{first_region}:focus_mucin_lumina",
        }
    ]
    assert len(answer["inspected_units"]) == len(set(answer["inspected_units"]))
    assert answer["differential"][0]["supporting_regions"] == [first_region, second_region]
    assert any("Fewer than 3 distinct target ROIs" in item for item in answer["remaining_uncertainty"])
    assert "limited morphology-based differential" in answer["answer"]


def test_subtype_sufficiency_waits_for_uninspected_subtype_specific_hit(tmp_path: Path) -> None:
    _, database = _database(tmp_path)
    context = Stage2ToolContext(database=database)
    query = (
        "What is the most likely lung tumor type/subtype on this slide: "
        "adenocarcinoma, squamous cell carcinoma, small cell carcinoma, or other?"
    )
    broad_hits = RegionSearchTool().run(context, query="tumor epithelial", top_k=3)
    glandular_hits = RegionSearchTool().run(context, query="glandular acinar tumor", top_k=4)
    inspected_region_ids = []
    for hit in broad_hits:
        if hit.region_id not in inspected_region_ids:
            inspected_region_ids.append(hit.region_id)
    assert len(inspected_region_ids) >= 3
    uninspected_glandular = next(
        hit for hit in glandular_hits if hit.region_id not in inspected_region_ids
    )
    inspections = {}
    for region_id in inspected_region_ids[:3]:
        support = (
            "Morphology most consistent with lung adenocarcinoma with glandular/acinar architecture; "
            "no squamous differentiation and no small cell morphology"
        )
        inspections[region_id] = PatchInspectionResult(
            region_id=region_id,
            query=query,
            claim="lung tumor subtype differential",
            visual_support="equivocal",
            inspected_unit_ids=[f"{region_id}_C001", f"{region_id}_P001"],
            selected_units=[f"{region_id}_C001", f"{region_id}_P001"],
            morphology_findings=[support],
            cellular_findings=[],
            supporting_claims=[support],
            contradicting_claims=[
                "No squamous differentiation, keratinization, or intercellular bridges observed",
                "No small blue cells, nuclear molding, or crush artifact observed",
            ],
            uncertainty="moderate",
            verification_status="contradicted",
            verified_evidence=[],
            confidence=0.55,
            image_quality="adequate",
            optional_vlm_called=True,
        )
    state = AgentState(
        search_results={
            "tumor epithelial": broad_hits,
            "glandular acinar tumor": glandular_hits,
        },
        inspections=inspections,
    )

    metrics = _reflection_metrics(
        query=query,
        state=state,
        database=database,
        remaining_step_budget=2,
    )
    candidates = CandidateActionGenerator().generate(
        query=query,
        state=state,
        context=context,
        metrics=metrics,
        step=6,
        max_steps=9,
    )

    assert metrics.evidence_sufficient is False
    assert any(
        candidate.tool_name == "patch_inspect"
        and candidate.arguments["region_id"] == uninspected_glandular.region_id
        for candidate in candidates
    )


def test_subtype_evidence_matrix_treats_negated_alternatives_as_absent(tmp_path: Path) -> None:
    _, database = _database(tmp_path)
    context = Stage2ToolContext(database=database)
    query = (
        "What is the most likely lung tumor type/subtype on this slide: "
        "adenocarcinoma, squamous cell carcinoma, small cell carcinoma, or other?"
    )
    hits = RegionSearchTool().run(context, query="tumor glands", top_k=1)
    assert hits
    region_id = hits[0].region_id
    state = AgentState(
        search_results={"tumor glands": hits},
        inspections={
            region_id: PatchInspectionResult(
                region_id=region_id,
                query=query,
                claim="lung tumor subtype differential",
                visual_support="equivocal",
                inspected_unit_ids=[f"{region_id}_C001", f"{region_id}_P001"],
                selected_units=[f"{region_id}_C001", f"{region_id}_P001"],
                morphology_findings=[
                    "Morphology favors adenocarcinoma with acinar-like spaces; SCC is less likely and small cell carcinoma is less likely due to absence of classic features: nuclear molding, high N:C ratio, fine chromatin, and crush artifact are not evident"
                ],
                cellular_findings=[],
                supporting_claims=[
                    "Morphology favors adenocarcinoma with acinar-like spaces; SCC is less likely and small cell carcinoma is less likely due to absence of classic features: nuclear molding, high N:C ratio, fine chromatin, and crush artifact are not evident"
                ],
                contradicting_claims=[
                    "No evidence of squamous differentiation, keratinization, or intercellular bridges; argues against SCC",
                    "No features of small cell carcinoma: nuclear molding is not evident and crush artifact is not evident; argues against SCLC",
                ],
                uncertainty="moderate",
                verification_status="contradicted",
                verified_evidence=[],
                confidence=0.55,
                image_quality="adequate",
                optional_vlm_called=True,
            )
        },
    )

    answer = AgenticSearchRunner()._compose_answer(query=query, state=state)
    row = answer["subtype_evidence_matrix"][0]

    assert row["adenocarcinoma_support"] == "supportive"
    assert row["squamous_support"] == "absent"
    assert row["small_cell_support"] == "absent"
    assert row["nuclear_molding_or_crush"] == "absent"


def test_uncertain_subtype_never_creates_subtype_focused_reinspection(tmp_path: Path) -> None:
    _, database = _database(tmp_path)
    context = Stage2ToolContext(database=database)
    query = (
        "What is the most likely lung tumor type/subtype on this slide: "
        "adenocarcinoma, squamous cell carcinoma, small cell carcinoma, or other?"
    )
    hits = RegionSearchTool().run(context, query="tumor glands", top_k=3)
    assert len(hits) >= 3
    region_id = hits[0].region_id

    def uncertain_inspection(region_id: str, text: str) -> PatchInspectionResult:
        return PatchInspectionResult(
            region_id=region_id,
            query=query,
            claim="lung tumor subtype differential",
            visual_support="equivocal",
            inspected_unit_ids=[f"{region_id}_C001", f"{region_id}_P001"],
            selected_units=[f"{region_id}_C001", f"{region_id}_P001"],
            morphology_findings=[text],
            cellular_findings=[],
            supporting_claims=[text],
            contradicting_claims=[
                "No keratinization or intercellular bridges to support squamous cell carcinoma",
                "No nuclear molding or crush artifact to support small cell carcinoma",
            ],
            uncertainty="moderate",
            verification_status="contradicted",
            verified_evidence=[],
            confidence=0.5,
            image_quality="adequate",
            optional_vlm_called=True,
        )

    one_roi_state = AgentState(
        search_results={"tumor glands": hits},
        inspections={
            region_id: uncertain_inspection(
                region_id,
                "Morphology leans toward adenocarcinoma but gland formation and mucin are not definitive",
            )
        },
    )
    metrics = _reflection_metrics(
        query=query,
        state=one_roi_state,
        database=database,
        remaining_step_budget=3,
    )
    early_candidates = CandidateActionGenerator().generate(
        query=query,
        state=one_roi_state,
        context=context,
        metrics=metrics,
        step=3,
        max_steps=8,
    )

    assert not any("focused_reinspection" in candidate.tags for candidate in early_candidates)

    state = AgentState(
        search_results={"tumor glands": hits},
        inspections={
            hits[0].region_id: uncertain_inspection(
                hits[0].region_id,
                "Morphology leans toward adenocarcinoma but gland formation and mucin are not definitive",
            ),
            hits[1].region_id: uncertain_inspection(
                hits[1].region_id,
                "Tumor epithelium is present but subtype-discriminating morphology is not definitive",
            ),
            hits[2].region_id: uncertain_inspection(
                hits[2].region_id,
                "Tumor epithelium remains equivocal for specific subtype on inspected fields",
            ),
        },
    )
    metrics = _reflection_metrics(
        query=query,
        state=state,
        database=database,
        remaining_step_budget=3,
    )
    candidates = CandidateActionGenerator().generate(
        query=query,
        state=state,
        context=context,
        metrics=metrics,
        step=5,
        max_steps=8,
    )
    assert not any("focused_reinspection" in candidate.tags for candidate in candidates)
    assert not any(
        candidate.arguments.get("inspection_strategy", "").startswith("focus_")
        for candidate in candidates
    )


def test_agent_reports_bounded_negative_when_all_target_hits_refute_claim(tmp_path: Path) -> None:
    config, database = _database(tmp_path)

    def fake_negative_vlm(image_paths, metadata_text, labels):
        metadata = json.loads(metadata_text)
        return {
            "region_id": metadata["region_id"],
            "claim": "necrosis",
            "visual_support": "not_supported",
            "architecture_findings": ["20x crop shows viable tissue without geographic necrosis"],
            "fine_morphology_findings": ["40x patch shows intact nuclei without necrotic debris"],
            "supporting_claims": [],
            "contradicting_claims": ["inspected crop/patch units do not show necrosis"],
            "image_quality": "adequate",
            "uncertainty": "low",
            "confidence": 0.86,
            "evidence_units": [
                {
                    "unit_id": metadata["inspection_units"][0]["unit_id"],
                    "magnification": metadata["inspection_units"][0]["magnification"],
                    "inspection_role": metadata["inspection_units"][0]["inspection_role"],
                    "finding": "viable tissue without necrotic debris",
                    "supports_claim": False,
                }
            ],
        }

    result = AgenticSearchRunner(inspect_tool=PatchInspectTool(vlm_inspector=fake_negative_vlm)).run(
        database=database,
        query="Is there necrosis?",
        output_dir=config.case_output_dir,
        source_database_path=database.slide_registry.index_paths["database"],
        top_k_regions=2,
        optional_vlm_on_inspect=True,
        max_agent_steps=5,
        max_diagnostic_passes=3,
        max_steps_per_pass=3,
    )

    assert result.answer["evidence_sufficiency"] == "negative-verified-limited"
    assert result.answer["claim_polarity"]["status"] == "negative_supported_in_inspected_regions"
    assert "bounded negative result" in result.answer["answer"]
    assert "not a whole-slide exclusion" in result.answer["answer"]
    final_metrics = result.evidence_bank.diagnostic_passes[-1]["reflection_metrics"]
    assert final_metrics["negative_cross_mag_consistency"] >= 0.65
    assert final_metrics["positive_cross_mag_consistency"] == 0.0
    assert final_metrics["claim_polarity_status"] == "negative_supported_in_inspected_regions"


def test_final_answer_uses_all_query_local_inspections_even_from_alternative_search(tmp_path: Path) -> None:
    _, database = _database(tmp_path)
    context = Stage2ToolContext(database=database)
    necrosis_hits = RegionSearchTool().run(context, query="necrosis", top_k=2)
    tumor_hits = RegionSearchTool().run(context, query="tumor glands", top_k=2)
    assert necrosis_hits
    assert tumor_hits
    alt_region = tumor_hits[0].region_id
    state = AgentState(
        search_results={
            "necrosis": necrosis_hits,
            "tumor glands": tumor_hits,
        },
        inspections={
            alt_region: PatchInspectionResult(
                region_id=alt_region,
                query="Is there tumor glands?",
                claim="tumor glands",
                visual_support="supported",
                inspected_unit_ids=["ALT_C001", "ALT_P001"],
                selected_units=["ALT_C001", "ALT_P001"],
                morphology_findings=["tumor glands visible"],
                cellular_findings=[],
                supporting_claims=["tumor glands are visible in the alternative search ROI"],
                contradicting_claims=[],
                uncertainty="low",
                verification_status="verified",
                verified_evidence=["tumor glands are visible in the alternative search ROI"],
                confidence=0.9,
                image_quality="adequate",
            )
        },
    )

    answer = AgenticSearchRunner()._compose_answer(query="Is there necrosis?", state=state)

    assert answer["evidence_sufficiency"] == "insufficient"
    assert "Current evidence is inconclusive" in answer["answer"]
    assert "Alternative searches were recorded" in answer["answer"]
    assert "strongest" not in answer["answer"].lower()
    assert answer["inspected_units"] == ["ALT_C001", "ALT_P001"]


def test_agent_can_answer_global_qc_question_with_browse_only(tmp_path: Path) -> None:
    config, database = _database(tmp_path)
    result = AgenticSearchRunner().run(
        database=database,
        query="Is the slide analyzable?",
        output_dir=config.case_output_dir,
        source_database_path=database.slide_registry.index_paths["database"],
    )

    tool_names = [item.tool_name for item in result.evidence_bank.items]
    assert tool_names == ["slide_level_browse"]
    browse_payload = result.evidence_bank.items[0].payload
    assert browse_payload["global_slide_summary"]
    assert browse_payload["entity_to_roi_links"]
    assert browse_payload["available_search_directions"]
    assert result.answer["evidence_sufficiency"] == "global-context-only"


def test_bounded_planner_rejects_invalid_roi_and_falls_back(tmp_path: Path) -> None:
    config, database = _database(tmp_path)
    result = AgenticSearchRunner(planner=InvalidRoiPlanner()).run(
        database=database,
        query="Is there necrosis?",
        output_dir=config.case_output_dir,
        source_database_path=database.slide_registry.index_paths["database"],
    )

    first_decision = result.evidence_bank.planner_trace[0]
    assert first_decision["validator_status"] == "fallback"
    assert "candidate set" in first_decision["validator_message"]
    assert result.evidence_bank.items[0].tool_name == "region_search"
    assert result.evidence_bank.items[0].linked_static_ids


def test_multi_pass_search_runs_pass_reflection_between_steps(tmp_path: Path) -> None:
    config, database = _database(tmp_path)
    result = AgenticSearchRunner().run(
        database=database,
        query="Is there necrosis?",
        output_dir=config.case_output_dir,
        source_database_path=database.slide_registry.index_paths["database"],
        max_agent_steps=4,
        max_diagnostic_passes=4,
        max_steps_per_pass=1,
    )

    pass_ids = [summary["pass_id"] for summary in result.evidence_bank.diagnostic_passes]
    assert pass_ids[:2] == [1, 2]
    assert result.evidence_bank.diagnostic_passes[0]["status"] == "continue"
    assert "Next pass" in result.evidence_bank.diagnostic_passes[0]["next_pass_reason"]
    assert result.evidence_bank.items[0].pass_id == 1
    assert result.evidence_bank.items[1].pass_id == 2
    assert [item.tool_name for item in result.evidence_bank.items[:2]] == ["region_search", "patch_inspect"]
    assert result.answer["diagnostic_passes"][0]["pass_objective"].startswith("Pass 1")


def _mcq_query() -> str:
    return (
        "Question:\nWhich pattern predominates?\n\n"
        "Options:\nA. acinar\nB. solid\nC. papillary\nD. lepidic\n\n"
        "Use visual H&E morphology only.\n\n"
        "Return exactly one uppercase letter from: A, B, C, D.\nAnswer:"
    )


def test_final_answer_without_finish_uses_deterministic_fallback(tmp_path: Path) -> None:
    config, _ = _database(tmp_path)
    state = AgentState()
    runner = AgenticSearchRunner(app_config=config)
    answer = runner._final_answer(query=_mcq_query(), state=state, query_mode="question")
    assert answer["answer_head"] == "missing_finish_deterministic_fallback"
    assert answer["evidence_sufficiency"] in {"no-region-hit", "global-context-only", "human_review"}


def test_orchestrator_finish_is_formatted_without_second_answer_head(tmp_path: Path, monkeypatch) -> None:
    config, _ = _database(tmp_path)
    config.stage2.answer_head = "llm"

    def boom(*args, **kwargs):
        raise AssertionError("the legacy answer head must not be called")

    monkeypatch.setattr("lung_wsi_agent_v2.vlm.describe.answer_vqa", boom)
    runner = AgenticSearchRunner(app_config=config)
    state = AgentState(
        finish_payload={
            "answer": "B",
            "answer_text": "solid",
            "confidence": "moderate",
            "supporting_region_ids": ["R002"],
            "supporting_unit_ids": ["R002_C001"],
            "evidence_summary": "Observed solid architecture.",
            "unresolved_evidence": [],
            "human_review_recommended": False,
        },
        termination_reason="planner_finish",
    )
    answer = runner._final_answer(query=_mcq_query(), state=state, query_mode="question")
    assert answer["answer_head"] == "orchestrator_finish"
    assert answer["answer_head_mode"] == "letter"
    assert answer["answer"] == "B"
    assert answer["answer_head_num_crops"] == 0
    assert answer["supporting_regions"] == ["R002"]


def test_answer_head_config_does_not_trigger_second_model_without_finish(tmp_path: Path, monkeypatch) -> None:
    config, _ = _database(tmp_path)
    config.stage2.answer_head = "llm"

    def boom(*args, **kwargs):
        raise AssertionError("the legacy answer head must not be called")

    monkeypatch.setattr("lung_wsi_agent_v2.vlm.describe.answer_vqa", boom)
    runner = AgenticSearchRunner(app_config=config)
    answer = runner._final_answer(query=_mcq_query(), state=AgentState(), query_mode="question")
    assert answer["answer_head"] == "missing_finish_deterministic_fallback"


def _llm_guided_runner(config: AppConfig) -> tuple[AgenticSearchRunner, LLMGuidedPlanner]:
    planner = LLMGuidedPlanner(
        model="stub", base_url="stub", api_key="stub", temperature=0.0, timeout=1
    )
    runner = AgenticSearchRunner(planner=planner, fallback_planner=planner, app_config=config)
    return runner, planner


def test_forced_orchestrator_answer_when_budget_exhausted(tmp_path: Path, monkeypatch) -> None:
    """DVD-style M.answer(H): loop ends without finish -> orchestrator answers from evidence."""
    config, _ = _database(tmp_path)
    runner, planner = _llm_guided_runner(config)

    def fake_answer_from_evidence(*, query, evidence_text, answer_mode, allowed_answers):
        assert answer_mode == "letter"
        assert allowed_answers == ["A", "B", "C", "D"]
        assert evidence_text.strip()
        return {
            "answer": "C",
            "answer_text": "papillary",
            "confidence": "moderate",
            "supporting_region_ids": ["R001"],
            "supporting_unit_ids": ["R001_C001"],
            "evidence_summary": "Forced answer from accumulated evidence.",
            "unresolved_evidence": [],
            "human_review_recommended": False,
        }

    monkeypatch.setattr(planner, "answer_from_evidence", fake_answer_from_evidence)
    monkeypatch.setattr(
        runner, "_render_evidence_for_answer", lambda **kwargs: "accumulated evidence text"
    )
    answer = runner._final_answer(query=_mcq_query(), state=AgentState(), query_mode="question")
    assert answer["answer_head"] == "orchestrator_forced_finish"
    assert answer["answer"] == "C"
    assert answer["answer_head_num_crops"] == 0
    assert answer["supporting_regions"] == ["R001"]
    assert "step budget was exhausted" in answer["database_boundary"]


def test_forced_orchestrator_answer_rejects_out_of_option_letter(tmp_path: Path, monkeypatch) -> None:
    """An MCQ answer outside the offered options is rejected and deterministic fallback is used."""
    config, _ = _database(tmp_path)
    runner, planner = _llm_guided_runner(config)

    def fake_answer_from_evidence(*, query, evidence_text, answer_mode, allowed_answers):
        return {"answer": "Z", "answer_text": "", "confidence": "low"}

    monkeypatch.setattr(planner, "answer_from_evidence", fake_answer_from_evidence)
    monkeypatch.setattr(
        runner, "_render_evidence_for_answer", lambda **kwargs: "accumulated evidence text"
    )
    answer = runner._final_answer(query=_mcq_query(), state=AgentState(), query_mode="question")
    assert answer["answer_head"] == "missing_finish_deterministic_fallback"


def test_forced_orchestrator_answer_falls_back_when_llm_fails(tmp_path: Path, monkeypatch) -> None:
    """A failed forced-answer LLM call degrades to deterministic fallback, not an exception."""
    config, _ = _database(tmp_path)
    runner, planner = _llm_guided_runner(config)

    def boom(**kwargs):
        raise RuntimeError("llm unavailable")

    monkeypatch.setattr(planner, "answer_from_evidence", boom)
    monkeypatch.setattr(
        runner, "_render_evidence_for_answer", lambda **kwargs: "accumulated evidence text"
    )
    answer = runner._final_answer(query=_mcq_query(), state=AgentState(), query_mode="question")
    assert answer["answer_head"] == "missing_finish_deterministic_fallback"


def test_patch_inspect_answers_free_sub_query_open_vqa(tmp_path: Path) -> None:
    """Phase 2: the planner can pass a free-form open sub-question to Patch Inspect."""
    _, database = _database(tmp_path)
    region_id = database.region_caption_index[0].region_id
    sub_query = "Do these patches show keratin pearls or intercellular bridges?"
    captured: dict = {}

    def fake_vlm_inspector(image_paths, metadata_text, labels):
        metadata = json.loads(metadata_text)
        captured["inspection_question"] = metadata["inspection_question"]
        return {
            "region_id": region_id,
            "claim": sub_query,
            "answer": "No keratinization is visible.",
            "visual_support": "not_supported",
            "architecture_findings": ["no squamous nests"],
            "fine_morphology_findings": ["no keratin pearls or intercellular bridges"],
            "supporting_claims": [],
            "contradicting_claims": ["no keratinization or intercellular bridges are visible"],
            "image_quality": "adequate",
            "uncertainty": "low",
            "confidence": 0.8,
            "evidence_units": [],
        }

    result = PatchInspectTool(vlm_inspector=fake_vlm_inspector).run(
        Stage2ToolContext(database=database, inspection_image_dir=str(tmp_path / "inspect_inputs")),
        region_id,
        query="What is the tumor subtype?",
        sub_query=sub_query,
        optional_vlm_on_inspect=True,
    )

    assert captured["inspection_question"] == sub_query
    assert result.sub_query == sub_query
    assert result.claim == sub_query


def _necrosis_inspection(region_id: str) -> PatchInspectionResult:
    query = "Is there necrosis?"
    return PatchInspectionResult(
        region_id=region_id,
        query=query,
        claim=query,
        visual_support="supported",
        image_quality="adequate",
        supporting_claims=["coagulative necrosis is present"],
        morphology_findings=["necrosis"],
        uncertainty="low",
        verification_status="verified",
        confidence=0.8,
    )


def test_finish_action_only_offered_to_react_planner_after_coverage(tmp_path: Path) -> None:
    """FINISH is exposed to the ReAct loop only once ROI coverage is complete."""
    _, database = _database(tmp_path)
    context = Stage2ToolContext(database=database)
    state = AgentState()
    hits = RegionSearchTool().run(context, query="necrosis", top_k=2)
    state.search_results["necrosis"] = hits
    state.search_roles["necrosis"] = "primary"
    query = "Is there necrosis?"

    # Before coverage: even the ReAct loop is not offered a FINISH candidate.
    pre_metrics = _reflection_metrics(
        query=query, state=state, database=database, remaining_step_budget=5
    )
    assert pre_metrics.coverage_complete is False
    pre_react = CandidateActionGenerator().generate(
        query=query,
        state=state,
        context=context,
        metrics=pre_metrics,
        step=2,
        max_steps=8,
        answer_action_enabled=True,
    )
    assert not any(candidate.tool_name == "finish" for candidate in pre_react)

    # Complete distinct-ROI coverage over the retrieved target ROIs.
    for hit in hits:
        state.inspections[hit.region_id] = _necrosis_inspection(hit.region_id)
    metrics = _reflection_metrics(
        query=query, state=state, database=database, remaining_step_budget=5
    )
    assert metrics.coverage_complete is True

    rule_only = CandidateActionGenerator().generate(
        query=query,
        state=state,
        context=context,
        metrics=metrics,
        step=2,
        max_steps=8,
        answer_action_enabled=False,
    )
    assert not any(candidate.tool_name == "finish" for candidate in rule_only)

    react = CandidateActionGenerator().generate(
        query=query,
        state=state,
        context=context,
        metrics=metrics,
        step=2,
        max_steps=8,
        answer_action_enabled=True,
    )
    finish_candidates = [candidate for candidate in react if candidate.tool_name == "finish"]
    assert len(finish_candidates) == 1
    assert finish_candidates[0].action_id == "finish:emit"


def test_conflicting_finish_requires_low_confidence_and_human_review(tmp_path: Path) -> None:
    _, database = _database(tmp_path)
    context = Stage2ToolContext(database=database)
    query = _mcq_query()
    hits = RegionSearchTool().run(context, query="tumor architecture", top_k=2)
    state = AgentState(
        search_results={"tumor architecture": hits},
        search_roles={"tumor architecture": "primary"},
        inspections={
            hits[0].region_id: _option_inspection(
                hits[0].region_id,
                {"A": [_finding("specific acinar glands", strength=2, specificity="specific")]},
            ),
            hits[1].region_id: _option_inspection(
                hits[1].region_id,
                {"B": [_finding("specific solid sheets", strength=2, specificity="specific")]},
            ),
        },
    )
    metrics = _reflection_metrics(
        query=query,
        state=state,
        database=database,
        remaining_step_budget=2,
    )
    assert metrics.coverage_complete is True
    assert metrics.option_conflict is True
    candidates = CandidateActionGenerator().generate(
        query=query,
        state=state,
        context=context,
        metrics=metrics,
        step=3,
        max_steps=8,
        answer_action_enabled=True,
    )
    finish_candidate = next(candidate for candidate in candidates if candidate.tool_name == "finish")
    base_payload = {
        "answer": metrics.option_top,
        "answer_text": "",
        "supporting_region_ids": [hits[0].region_id],
        "supporting_unit_ids": [f"{hits[0].region_id}_P001"],
        "evidence_summary": "Conflicting strong architecture is present.",
        "unresolved_evidence": ["Acinar and solid evidence conflict."],
    }
    high_confidence = AgentAction(
        tool_name="finish",
        action_id=finish_candidate.action_id,
        rationale="finish",
        finish_payload={
            **base_payload,
            "confidence": "high",
            "human_review_recommended": False,
        },
    )
    valid, message = ActionValidator().validate(
        action=high_confidence,
        candidates=candidates,
        state=state,
        context=context,
        metrics=metrics,
        step=3,
        max_steps=8,
    )
    assert valid is False
    assert "low confidence" in message

    low_confidence = AgentAction(
        tool_name="finish",
        action_id=finish_candidate.action_id,
        rationale="finish",
        finish_payload={
            **base_payload,
            "confidence": "low",
            "human_review_recommended": True,
        },
    )
    valid, message = ActionValidator().validate(
        action=low_confidence,
        candidates=candidates,
        state=state,
        context=context,
        metrics=metrics,
        step=3,
        max_steps=8,
    )
    assert valid is True
    assert message == "accepted"


def test_finish_blocked_until_coverage_complete_for_predominant_query(tmp_path: Path) -> None:
    """A/A.5 (ID968): a single confident inspect cannot end a predominant/main-type question.

    When ``coverage_complete`` is false (and, since coverage-robust evidence sufficiency
    entails coverage, ``evidence_sufficient`` is false too) neither the ReAct planner nor a
    rule-based fallback can FINISH: no FINISH candidate is generated, and the
    ActionValidator rejects FINISH even if it was constructed via another path.
    """
    _, database = _database(tmp_path)
    context = Stage2ToolContext(database=database)
    query = "What is the predominant architectural growth pattern?"
    state = AgentState()
    hits = RegionSearchTool().run(context, query="tumor", top_k=3)
    assert len(hits) >= 3
    primary_query = "representative tumor-rich architecture and cytology"
    state.search_results[primary_query] = hits
    state.search_roles[primary_query] = "primary"
    first = hits[0]
    state.inspections[first.region_id] = PatchInspectionResult(
        region_id=first.region_id,
        query=query,
        claim=query,
        visual_support="supported",
        image_quality="adequate",
        architecture_findings=["acinar architecture"],
        supporting_claims=["acinar architecture"],
        uncertainty="low",
        verification_status="verified",
        confidence=0.9,
    )

    metrics = _reflection_metrics(
        query=query, state=state, database=database, remaining_step_budget=5
    )
    assert metrics.distinct_target_rois == 1
    assert metrics.required_target_rois >= 3
    assert metrics.coverage_complete is False
    assert metrics.evidence_sufficient is False

    candidates = CandidateActionGenerator().generate(
        query=query,
        state=state,
        context=context,
        metrics=metrics,
        step=3,
        max_steps=8,
        answer_action_enabled=True,
    )
    assert not any(candidate.tool_name == "finish" for candidate in candidates)

    # Defense in depth: a FINISH constructed via any other path is still rejected.
    forced_finish = AgentAction(
        tool_name="finish",
        action_id="finish:emit",
        rationale="forced early finish",
        finish_payload={
            "answer": "A",
            "confidence": "low",
            "supporting_region_ids": [first.region_id],
            "supporting_unit_ids": [],
            "human_review_recommended": True,
        },
    )
    candidates_with_finish = [
        *candidates,
        CandidateAction(action_id="finish:emit", tool_name="finish", tags=["finish", "terminate"]),
    ]
    is_valid, message = ActionValidator().validate(
        action=forced_finish,
        candidates=candidates_with_finish,
        state=state,
        context=context,
        metrics=metrics,
        step=3,
        max_steps=8,
    )
    assert is_valid is False
    assert "coverage" in message.lower()


class _FinishNowPlanner(LLMGuidedPlanner):
    """LLM-guided planner stub that finishes as soon as ROI coverage is complete.

    It finishes the moment a coverage-gated FINISH candidate is offered, otherwise it
    prefers Patch Inspect so the loop first builds the required distinct-ROI coverage.
    """

    def __init__(self) -> None:
        super().__init__(model="stub", base_url="stub", api_key="stub", temperature=0.0, timeout=1)

    def select_action(self, *, state_summary, metrics, candidates):
        for candidate in candidates:
            if candidate.tool_name == "finish":
                return AgentAction(
                    tool_name="finish",
                    rationale="Stub ReAct planner decided to finish after coverage completed.",
                    action_id=candidate.action_id,
                    finish_payload={
                        "answer": "Necrosis is present.",
                        "answer_text": "Necrosis is present.",
                        "confidence": "moderate",
                        "supporting_region_ids": state_summary.inspected_roi_ids,
                        "supporting_unit_ids": [],
                        "evidence_summary": "Inspected regions contain coagulative necrosis.",
                        "unresolved_evidence": [],
                        "human_review_recommended": False,
                    },
                )
        chosen = next(
            (candidate for candidate in candidates if candidate.tool_name == "patch_inspect"),
            candidates[0],
        )
        return AgentAction(
            tool_name=chosen.tool_name,
            rationale=chosen.rationale,
            search_query=chosen.arguments.get("query", ""),
            region_id=chosen.arguments.get("region_id", ""),
            action_id=chosen.action_id,
        )


def test_react_planner_can_terminate_with_finish_action(tmp_path: Path) -> None:
    """A FINISH action ends the loop only after ROI coverage is complete."""
    config, database = _database(tmp_path)
    runner = AgenticSearchRunner(planner=_FinishNowPlanner(), app_config=config)
    assert runner.answer_action_enabled is True
    result = runner.run(
        database=database,
        query="Is there necrosis?",
        output_dir=config.case_output_dir,
        source_database_path=database.slide_registry.index_paths["database"],
        query_mode="focus",
        max_agent_steps=8,
        max_diagnostic_passes=3,
        max_steps_per_pass=3,
    )

    assert any(entry.get("action") == "finish" for entry in result.answer["tool_trace"])
    assert result.answer["answer_mode"] == "open"
    assert result.answer["answer_head"] == "orchestrator_finish"
    # FINISH was only taken once distinct-ROI coverage was complete.
    finish_entry = next(entry for entry in result.answer["tool_trace"] if entry.get("action") == "finish")
    coverage = finish_entry["reflection_metrics"]
    assert coverage["coverage_complete"] is True
    assert coverage["distinct_target_rois"] >= coverage["required_target_rois"] >= 1


def test_answer_contract_tags_close_mode_for_mcq(tmp_path: Path) -> None:
    """Phase 4: MCQ queries are tagged as the close-mode answer contract."""
    config, _ = _database(tmp_path)
    runner = AgenticSearchRunner(app_config=config)
    answer = runner._final_answer(query=_mcq_query(), state=AgentState(), query_mode="question")
    assert answer["answer_mode"] == "close"


def test_close_answer_keeps_query_related_browse_observation(tmp_path: Path) -> None:
    config, database = _database(tmp_path)
    query = _mcq_query()
    browse = SlideLevelBrowseTool().run(
        Stage2ToolContext(database=database),
        query="compare gland formation with solid architecture",
        mode="hybrid",
        top_k=3,
    )
    state = AgentState(
        browse_result=browse,
        browse_results={"hybrid:3:test": browse},
    )

    evidence = AgenticSearchRunner(app_config=config)._render_evidence_for_answer(
        query=query,
        state=state,
        query_mode="question",
    )

    assert "Query-related global Browse observation" in evidence
    assert "compare gland formation with solid architecture" in evidence
    assert browse.query_related_observation in evidence


def test_local_morphology_query_is_not_global_only() -> None:
    """Bug fix (ID57): morphology queries mentioning 'slide' must not be browse-only."""
    assert _is_global_only_query("What architectural pattern do the neoplastic cells exhibit?") is False
    assert _is_global_only_query("Describe the growth pattern seen throughout the slide.") is False
    assert _is_global_only_query("What is the predominant cytologic feature across the slide?") is False


def test_global_qc_query_still_classified_global_only() -> None:
    """Regression guard: genuine slide-level QC questions stay browse-only."""
    assert _is_global_only_query("Is the slide analyzable?") is True
    assert _is_global_only_query("Give a global overview of tissue coverage and artifacts.") is True


def test_extract_json_object_recovers_truncated_inspection_payload() -> None:
    """Bug fix (ID40): a token-truncated inspect JSON is salvaged, not fatal."""
    truncated = (
        '{\n  "region_id": "R007",\n  "visual_support": "supported",\n'
        '  "supporting_claims": ["acinar glands are present", "papillary tufts vis'
    )
    payload = _extract_json_object(truncated)
    assert payload["region_id"] == "R007"
    assert payload["visual_support"] == "supported"
    assert payload["supporting_claims"][0] == "acinar glands are present"


def test_extract_json_object_recovers_truncated_after_trailing_comma() -> None:
    """A truncation ending on a dangling separator/key still yields a usable object."""
    truncated = (
        '{"region_id": "R010", "uncertainty": "low", "evidence_units": ['
        '{"unit_id": "R010_P001", "supports_claim": true}], "confidence":'
    )
    payload = _extract_json_object(truncated)
    assert payload["region_id"] == "R010"
    assert payload["uncertainty"] == "low"
    assert payload["evidence_units"][0]["unit_id"] == "R010_P001"


def test_extract_json_object_passes_through_valid_and_fenced_json() -> None:
    """Well-formed and code-fenced JSON continue to parse unchanged."""
    assert _extract_json_object('{"region_id": "R001"}')["region_id"] == "R001"
    fenced = '```json\n{"region_id": "R002", "visual_support": "equivocal"}\n```'
    assert _extract_json_object(fenced)["visual_support"] == "equivocal"


def test_patch_inspect_retries_once_on_invalid_json_then_succeeds(tmp_path: Path) -> None:
    """Malformed inspect JSON triggers one nudged retry; a valid second reply is used."""
    config, database = _database(tmp_path)
    config.runtime.fail_open = False
    region_id = database.region_caption_index[0].region_id
    calls: list[str] = []

    def flaky_vlm_inspector(image_paths, metadata_text, labels):
        calls.append(metadata_text)
        if len(calls) == 1:
            # No braces so truncation-repair cannot invent a dict; forces the retry path.
            return "not a json object"
        return {
            "region_id": region_id,
            "visual_support": "equivocal",
            "architecture_findings": ["retry recovered"],
            "fine_morphology_findings": [],
            "supporting_claims": [],
            "contradicting_claims": [],
            "image_quality": "adequate",
            "uncertainty": "moderate",
            "confidence": 0.4,
            "evidence_units": [],
        }

    result = PatchInspectTool(vlm_inspector=flaky_vlm_inspector).run(
        Stage2ToolContext(
            database=database,
            inspection_image_dir=str(tmp_path / "inspect_inputs"),
            app_config=config,
        ),
        region_id,
        query="Is there necrosis?",
        optional_vlm_on_inspect=True,
    )

    assert len(calls) == 2
    assert "RETRY:" in calls[1]
    assert result.optional_vlm_called
    assert result.visual_support == "equivocal"
    assert "retry recovered" in result.architecture_findings
    assert not any("failed soft" in note for note in result.retrieval_notes)


def test_patch_inspect_fails_soft_when_json_still_invalid_after_retry(tmp_path: Path) -> None:
    """Even with fail_open=false, persistent JSON failure must not abort the inspect step."""
    config, database = _database(tmp_path)
    config.runtime.fail_open = False
    region_id = database.region_caption_index[0].region_id
    calls = 0

    def always_broken_vlm_inspector(image_paths, metadata_text, labels):
        nonlocal calls
        calls += 1
        return "still not a json object"

    result = PatchInspectTool(vlm_inspector=always_broken_vlm_inspector).run(
        Stage2ToolContext(
            database=database,
            inspection_image_dir=str(tmp_path / "inspect_inputs"),
            app_config=config,
        ),
        region_id,
        query="Is there necrosis?",
        optional_vlm_on_inspect=True,
    )

    assert calls == 2
    assert result.optional_vlm_called is False
    assert result.visual_support == "not_assessable"
    assert any("failed soft" in note for note in result.retrieval_notes)
    assert result.inspected_unit_ids
