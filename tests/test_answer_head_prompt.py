from lung_wsi_agent_v2.vlm.describe import (
    growth_pattern_answer_max_tokens,
    growth_pattern_contract,
    phrase_answer_format_instruction,
    violates_growth_pattern_contract,
)
from scripts.score_lung_agent_open_vqa import open_answer_format_rule, prompt_open_answer


def test_predominant_question_requires_single_label() -> None:
    """Contract D (single_dominant): 'predominant/main/dominant' -> one canonical label."""
    query = "What is the predominant pattern?"

    assert growth_pattern_contract(query) == "single_dominant"
    rule = phrase_answer_format_instruction(query)
    assert "exactly one canonical growth-pattern label" in rule
    assert "Do not use 'and'" in rule
    # single_dominant uses a very short query-specific token budget.
    assert growth_pattern_answer_max_tokens(query, 64) == 12
    assert violates_growth_pattern_contract("Acinar and papillary", "single_dominant") is True
    assert violates_growth_pattern_contract("Acinar", "single_dominant") is False


def test_additional_pattern_question_requires_one_additional_label() -> None:
    """Contract D (additional_pattern): 'in addition' -> one additional label, no forced main type."""
    query = "Which pattern is noted in addition to the predominant morphology?"

    assert growth_pattern_contract(query) == "additional_pattern"
    rule = phrase_answer_format_instruction(query)
    assert "additional pattern" in rule
    assert "Do not restate the predominant pattern" in rule
    assert growth_pattern_answer_max_tokens(query, 64) == 12
    assert violates_growth_pattern_contract("Papillary", "additional_pattern") is False
    assert violates_growth_pattern_contract("Papillary, acinar", "additional_pattern") is True


def test_plural_patterns_question_allows_up_to_two_labels() -> None:
    """Contract D (plural_patterns): explicit 'patterns' -> at most two canonical labels."""
    query = "Which patterns are present?"

    assert growth_pattern_contract(query) == "plural_patterns"
    rule = phrase_answer_format_instruction(query)
    assert "at most two" in rule
    assert violates_growth_pattern_contract("Acinar, papillary", "plural_patterns") is False
    assert violates_growth_pattern_contract("Acinar, papillary, solid", "plural_patterns") is True


def test_raw_answer_prompt_uses_question_wording_for_growth_pattern_contract() -> None:
    row = {
        "Question": "How are the tumor cells predominantly arranged?",
        "focus": "growth_pattern",
    }

    rule = open_answer_format_rule(row)
    prompt = prompt_open_answer(row, "three inspected ROIs favor acinar architecture")

    assert "exactly one best-supported dominant canonical pattern label" in rule
    assert rule in prompt
    assert "secondary patterns" in prompt


def test_raw_answer_prompt_allows_two_labels_for_plural_patterns() -> None:
    row = {
        "Question": "Which architectural patterns are present in the tumor?",
        "focus": "growth_pattern",
    }

    rule = open_answer_format_rule(row)
    assert "at most two canonical pattern labels" in rule


def test_non_growth_question_keeps_general_concise_rule() -> None:
    assert growth_pattern_contract("What is the histologic tumor type?") is None
    rule = phrase_answer_format_instruction("What is the histologic tumor type?")
    assert rule == "Return only the shortest pathology phrase that directly answers the question."
