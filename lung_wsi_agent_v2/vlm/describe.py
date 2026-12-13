"""VLM description of H&E ROI crops via an OpenAI-compatible API."""

from __future__ import annotations

import base64
import os
import re
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

from lung_wsi_agent_v2.config import default_api_base_url

DESCRIBER_SYSTEM_PROMPT = (
    "You are a professional pathology image description AI. "
    "Describe the H&E histopathology image objectively using standard pathological "
    "terminology. Report only what is visually present. Do NOT provide a final "
    "diagnosis, tumor subtype, or molecular/marker status. This is Stage 1 indexing, "
    "not query-time claim verification. Return valid JSON only."
)

DESCRIBER_USER_PROMPT = (
    "This is a selected H&E whole-slide image region from a LUNG specimen. "
    "Describe only visible content in this local ROI crop or representative patch group. Do not generalize "
    "to the whole slide. Do not infer a final diagnosis, clinical subtype, grade, "
    "molecular status, or treatment implication. Do not use information outside the image "
    "and ROI metadata. Do not verify a user claim and do not present the caption as final evidence. "
    "Return exactly one JSON object with this schema:\n"
    "{\n"
    '  "roi_id": "unknown",\n'
    '  "magnification": "unknown",\n'
    '  "level0_coordinate": "x=..., y=..., w=..., h=...",\n'
    '  "histology_caption": "one concise objective sentence",\n'
    '  "architecture": ["visible architecture terms"],\n'
    '  "stroma": ["visible stromal terms"],\n'
    '  "inflammation": ["visible inflammation terms"],\n'
    '  "necrosis": "identified | not identified | not assessable",\n'
    '  "artifact": "not prominent | present ... | not assessable",\n'
    '  "candidate_entities": ["visible histology entities only"],\n'
    '  "confidence": "low | moderate | high | not_assessable",\n'
    '  "uncertainty": "low | moderate | high | not_assessable",\n'
    '  "linked_inspection_unit_ids": ["local crop/patch ids supplied in the metadata"],\n'
    '  "caption_for_retrieval": "compact retrieval phrase using only visible findings"\n'
    "}\n"
    "Use empty arrays when a category is not identified. Use 'not assessable' when the "
    "crop quality or magnification prevents assessment. Do not perform claim verification; "
    "this output is a retrieval index, not final evidence."
)

PATCH_INSPECT_SYSTEM_PROMPT = (
    "You are a professional pathology visual VQA AI. You inspect query-time H&E local "
    "crops and high-magnification patches and answer an open-ended visual sub-question "
    "about them. Answer only from what is visible in the supplied crop/patch images. If the "
    "sub-question asks about tumor type/subtype, provide a morphology-based differential "
    "or most-likely subtype suggestion from the supplied images, clearly bounded as visual "
    "morphology only and not a final diagnosis. Do NOT infer molecular/marker status, grade, "
    "or treatment recommendation. Return valid JSON only."
)

PATCH_INSPECT_USER_PROMPT = (
    "Answer an open-ended visual sub-question for a selected WSI region. The inputs include "
    "the user query, region_id, the field inspection_question (the exact open sub-question to "
    "answer from these images), candidate_claim (a compact label for it), one or more 20x "
    "architecture crops, one or more 40x local patches, and per-unit "
    "coordinates/magnification/inspection_role. Optional Region "
    "Search context may explain why the ROI was retrieved, but it is NOT evidence by itself. "
    "Do not answer based on Region Search, VLM caption, or CONCH; use them only as context. "
    "Answer inspection_question using only the visible crop/patch images. If the metadata includes "
    "inspection_strategy/focused_instruction, treat it as the specific uncertainty to resolve during "
    "this inspection attempt. "
    "If the sub-question "
    "asks for lung tumor type/subtype, compare visible morphology for adenocarcinoma "
    "(glandular/acinar/papillary/lepidic growth or mucin), squamous cell carcinoma "
    "(keratinization, squamous nests, intercellular bridges), small cell carcinoma "
    "(small blue cells with scant cytoplasm, nuclear molding, finely granular chromatin, "
    "inconspicuous nucleoli, brisk mitoses/apoptosis or necrosis), "
    "and other/indeterminate. Calibration: do NOT call small-cell carcinoma from isolated high "
    "nuclear-to-cytoplasmic ratio, hyperchromatic small cells, nuclear crowding, or crush artifact "
    "alone (these are nonspecific, especially on small biopsies); require multiple independent "
    "features. When unequivocal keratinization, keratin pearls, or intercellular bridges are present, "
    "prioritize squamous over adenocarcinoma unless gland formation or intracellular mucin is also "
    "shown. Report a morphology-based suggestion only, and mention when IHC "
    "or human pathologist review would be needed.\n\n"
    "When metadata.question_options is non-empty, assess every listed option in this same "
    "response. Record each visible morphology finding separately. Positive means the finding "
    "supports that option; negative means it argues against that same option. Never convert "
    "negative evidence for one option into positive evidence for another option. A feature not "
    "seen is absence_only, negative, and strength -1 at most. Use strength +2/-2 only for "
    "option-specific positive/exclusionary morphology, and +1/-1 for compatible or weak evidence. "
    "overall_support_level is summary-only; preserve all positive and negative findings even when "
    "they conflict within one ROI.\n\n"
    "Return exactly one JSON object with this schema:\n"
    "{\n"
    '  "region_id": "R007",\n'
    '  "claim": "restate the inspection_question you answered",\n'
    '  "answer": "concise direct answer to inspection_question from the visible morphology",\n'
    '  "visual_support": "supported | not_supported | equivocal | not_assessable",\n'
    '  "architecture_findings": ["20x crop shows ..."],\n'
    '  "fine_morphology_findings": ["40x patch shows ..."],\n'
    '  "supporting_claims": ["observations that support your answer, e.g. necrotic debris is visible in P001"],\n'
    '  "contradicting_claims": ["observations that argue against your answer, e.g. patches mainly show viable tumor"],\n'
    '  "image_quality": "adequate | limited | poor",\n'
    '  "uncertainty": "low | moderate | high",\n'
    '  "confidence": 0.0,\n'
    '  "option_assessments": {\n'
    '    "A": {\n'
    '      "findings": [\n'
    "        {\n"
    '          "text": "visible option-specific positive finding",\n'
    '          "polarity": "positive",\n'
    '          "strength": 2,\n'
    '          "specificity": "specific",\n'
    '          "confidence": 0.0,\n'
    '          "morphology_basis": "concise visible morphology basis and unit reference"\n'
    "        },\n"
    "        {\n"
    '          "text": "option feature was not seen in sampled fields",\n'
    '          "polarity": "negative",\n'
    '          "strength": -1,\n'
    '          "specificity": "absence_only",\n'
    '          "confidence": 0.0,\n'
    '          "morphology_basis": "concise visible morphology basis and unit reference"\n'
    "        }\n"
    "      ],\n"
    '      "overall_support_level": 0\n'
    "    }\n"
    "  },\n"
    '  "evidence_units": [\n'
    "    {\n"
    '      "unit_id": "R007_P001",\n'
    '      "magnification": "40x",\n'
    '      "inspection_role": "cellular_detail",\n'
    '      "finding": "visible local finding",\n'
    '      "supports_claim": true\n'
    "    }\n"
    "  ]\n"
    "}\n\n"
    "If the morphology needed to answer the sub-question is not visible in the inspected images, "
    "return not_supported or equivocal rather than supported. If image quality or magnification "
    "prevents assessment, return not_assessable. For tumor subtype sub-questions, put the "
    "most-likely morphology-based subtype and the differential in supporting_claims, and put "
    "missing/contradictory subtype features in contradicting_claims. Confidence must be based on "
    "visual evidence only, not retrieval scores."
)

GLOBAL_QUERY_INSPECT_SYSTEM_PROMPT = (
    "You are a professional pathology visual browsing AI. Answer a query from a refreshed "
    "low-to-intermediate-magnification WSI package containing the Stage 1 slide thumbnail and "
    "query-retrieved ROI views. Report architecture, distribution, tissue context, and visible "
    "heterogeneity. Do not claim cellular details that require high magnification. Retrieval "
    "scores and candidate labels are navigation context, not visual evidence. Return valid JSON only."
)

GLOBAL_QUERY_INSPECT_USER_PROMPT = (
    "Review the supplied global thumbnail and query-retrieved ROI views for the exact user query "
    "in the metadata. Use the images themselves as evidence. State whether the global package is "
    "sufficient or whether local PatchInspect is still needed. Return exactly one JSON object:\n"
    "{\n"
    '  "answer": "concise query-specific global observation",\n'
    '  "findings": ["visible architecture/distribution finding with image label"],\n'
    '  "sufficiency": "sufficient | partial | insufficient",\n'
    '  "recommended_next_step": "answer | region_search | patch_inspect",\n'
    '  "uncertainty": "low | moderate | high"\n'
    "}\n"
    "Never infer fine cytology, molecular status, or a definitive subtype from low-resolution views."
)

ANSWER_HEAD_SYSTEM_PROMPT_LETTER = (
    "You are a careful pathology exam solver. You are given a multiple-choice question, "
    "its options, evidence collected by an upstream agent from one H&E whole-slide image, "
    "and (optionally) agent-selected H&E crop/patch images from that same slide. "
    "Decide the single best option using visual H&E morphology only. Do NOT use "
    "immunohistochemistry, molecular markers, staging, treatment, or clinical assumptions. "
    "Output exactly one uppercase option letter and nothing else."
)

# Lung-carcinoma subtype decision guardrails. Injected into the guarded answer-head
# prompt to counter two observed systematic biases: (a) squamous carcinoma being
# defaulted to adenocarcinoma, and (b) over-calling small-cell carcinoma from
# nonspecific crush/high-N:C features (especially on small biopsies).
LUNG_CARCINOMA_GUARDRAILS = (
    "Lung carcinoma morphology guardrails (apply when the question concerns tumor type/subtype):\n"
    "1. Squamous differentiation: Unequivocal keratinization, keratin pearls, or identifiable "
    "intercellular bridges are strong evidence of squamous differentiation. When present, prioritize "
    "squamous cell carcinoma over adenocarcinoma unless convincing gland formation, intracellular "
    "mucin, or a separate glandular component is also demonstrated. Dense eosinophilic cytoplasm and "
    "sharply defined cell borders are supportive but nonspecific and must not by themselves establish "
    "squamous cell carcinoma.\n"
    "2. Small-cell carcinoma: Do not diagnose small-cell carcinoma from isolated high "
    "nuclear-to-cytoplasmic ratio, hyperchromatic small cells, nuclear crowding, or crush artifact "
    "alone. A confident small-cell diagnosis requires a coherent constellation of features such as "
    "small cells with scant cytoplasm, nuclear molding, finely granular chromatin, absent or "
    "inconspicuous nucleoli, and conspicuous mitotic/apoptotic activity or necrosis; multiple "
    "independent features must support it, though not every feature need appear in one field. If only "
    "one or two nonspecific features are present, lower confidence for small-cell carcinoma and prefer "
    "a high-grade/NSCLC or indeterminate option. If forced to choose SCLC vs NSCLC on insufficient "
    "morphology, select NSCLC only as a low-confidence fallback.\n"
    "3. Evidence handling: Distinguish 'feature not observed in the inspected regions' from 'feature "
    "absent from the slide.' If the key discriminating features were never captured in the provided "
    "evidence or crops, treat the subtype as indeterminate and choose the most defensible option under "
    "that uncertainty rather than over-committing. Do not infer immunohistochemical or molecular "
    "findings from H&E alone."
)

# Guarded variant of the letter answer head: reason briefly under the guardrails, then
# emit a parseable final "Answer: X" line. Enabled at call time via the
# ANSWER_HEAD_GUARDED=1 environment variable so production defaults are unchanged.
ANSWER_HEAD_SYSTEM_PROMPT_LETTER_GUARDED = (
    "You are a careful pathology exam solver. You are given a multiple-choice question, "
    "its options, evidence collected by an upstream agent from one H&E whole-slide image, "
    "and (optionally) agent-selected H&E crop/patch images from that same slide. "
    "Decide the single best option using visual H&E morphology only. Do NOT use "
    "immunohistochemistry, molecular markers, staging, treatment, or clinical assumptions.\n\n"
    + LUNG_CARCINOMA_GUARDRAILS
    + "\n\nFirst weigh the discriminating morphology in at most four short sentences. "
    "Then, on the final line, output exactly 'Answer: X' where X is one uppercase option letter, "
    "with nothing else on that line."
)

ANSWER_HEAD_SYSTEM_PROMPT_PHRASE = (
    "You are a careful pathology exam solver. You are given an open-ended question, "
    "evidence collected by an upstream agent from one H&E whole-slide image, and "
    "(optionally) agent-selected H&E crop/patch images from that same slide. "
    "Answer using visual H&E morphology only. Do NOT use immunohistochemistry, molecular "
    "markers, staging, treatment, or clinical assumptions. Match the answer granularity "
    "requested by the question. For growth-pattern questions, output only the canonical "
    "growth-pattern label(s) the question asks for and never append secondary patterns, "
    "supporting morphology, stromal findings, evidence, or diagnostic interpretation. "
    "Respond with a single concise pathology phrase and no explanation."
)

ANSWER_HEAD_SYSTEM_PROMPT_REPORT = (
    "You are a careful pathology report writer. You are given an open-ended question, "
    "evidence collected by an upstream agent from one H&E whole-slide image, and "
    "(optionally) agent-selected H&E crop/patch images from that same slide. "
    "Answer using visual H&E morphology only. Do NOT use immunohistochemistry, molecular "
    "markers, staging, treatment, clinical history, margins, lymph-node status, or "
    "unsupported invasion/grade details. Write 2-5 complete sentences: first summarize "
    "the main supported morphology, then state the most likely diagnosis. Preserve uncertainty "
    "when the evidence does not support a specific subtype. Do not invent findings and do not "
    "return a multiple-choice label."
)


_GROWTH_PATTERN_QUERY_RE = re.compile(
    r"\b(?:growth|architectural)\s+patterns?\b|"
    r"\b(?:predominant|dominant|main|primary|characteristic)\b.{0,40}"
    r"\b(?:architecture|arranged|arrangement|pattern|patterns|morphology)\b|"
    r"\bpatterns?\b",
    re.I,
)

_ADDITIONAL_PATTERN_RE = re.compile(r"\b(?:in addition|additional|also (?:present|noted|seen))\b", re.I)
_SINGLE_DOMINANT_RE = re.compile(r"\b(?:predominant|dominant|main|primary)\b", re.I)
_PLURAL_PATTERN_RE = re.compile(r"\bpatterns\b", re.I)


def growth_pattern_contract(query: str) -> str | None:
    """Classify the growth-pattern answer contract implied by the question wording.

    Returns one of ``single_dominant`` (one canonical label), ``additional_pattern``
    (one requested additional label, no forced predominant), ``plural_patterns`` (at
    most two canonical labels), or ``None`` for non growth-pattern open questions.
    """
    question = " ".join(str(query).split())
    if not _GROWTH_PATTERN_QUERY_RE.search(question):
        return None
    if _ADDITIONAL_PATTERN_RE.search(question):
        return "additional_pattern"
    if _SINGLE_DOMINANT_RE.search(question):
        return "single_dominant"
    if _PLURAL_PATTERN_RE.search(question):
        return "plural_patterns"
    return "single_dominant"


def growth_pattern_answer_max_tokens(query: str, default_max_tokens: int) -> int:
    """Return a short, query-specific token budget for terse growth-pattern labels."""
    contract = growth_pattern_contract(query)
    if contract in {"single_dominant", "additional_pattern"}:
        return min(default_max_tokens, 12)
    if contract == "plural_patterns":
        return min(default_max_tokens, 24)
    return default_max_tokens


def violates_growth_pattern_contract(answer: str, contract: str | None) -> bool:
    """Return whether a phrase answer breaks its growth-pattern format contract.

    Format checking never truncates a medical label; it only signals that one
    constrained format-repair attempt is warranted.
    """
    if not contract:
        return False
    text = " ".join(str(answer).split())
    if not text:
        return False
    if contract in {"single_dominant", "additional_pattern"}:
        if re.search(r"[,/;:()]| and | with | plus ", text, flags=re.IGNORECASE):
            return True
        return len(text.split()) > 4
    if contract == "plural_patterns":
        labels = [part for part in re.split(r"\s*(?:,|/|\band\b|\bplus\b)\s*", text, flags=re.IGNORECASE) if part.strip()]
        if len(labels) > 2:
            return True
        return any(len(label.split()) > 4 for label in labels)
    return False


def phrase_answer_format_instruction(query: str) -> str:
    """Return a question-specific phrase-answer granularity contract."""
    contract = growth_pattern_contract(query)
    if contract is None:
        return "Return only the shortest pathology phrase that directly answers the question."
    if contract == "additional_pattern":
        return (
            "This growth-pattern question asks for the additional pattern present alongside the "
            "predominant morphology. Return exactly one canonical growth-pattern label (ideally "
            "1-3 words, for example 'Papillary') for the additional pattern the question names. Do "
            "not restate the predominant pattern, do not use 'and', '/', commas, or parentheses, "
            "and do not append descriptors, stromal findings, evidence, diagnosis, or explanation."
        )
    if contract == "plural_patterns":
        return (
            "This growth-pattern question asks which patterns are present. Return at most two "
            "canonical growth-pattern labels (each ideally 1-3 words, for example 'Acinar, "
            "Papillary'); separate two labels with a single comma. Do not output more than two "
            "labels, and do not append descriptors, stromal findings, evidence, diagnosis, or "
            "explanation."
        )
    return (
        "This growth-pattern question asks for the single dominant pattern. Return exactly one "
        "canonical growth-pattern label, ideally 1-3 words (for example, 'Acinar'), even if "
        "multiple patterns are visible or the question uses the plural. Do not use 'and', '/', "
        "commas, or parentheses, and do not append secondary components, architectural "
        "descriptors, stromal findings, evidence, diagnosis, or explanation."
    )


def report_answer_format_instruction() -> str:
    """Return the report-level answer contract used by report Open VQA."""
    return (
        "Report format: write 2-5 complete sentences. Describe the main supported H&E morphology "
        "first, then state the most likely diagnosis. Include only findings supported by the "
        "collected visual evidence; preserve uncertainty rather than inventing a subtype."
    )


def answer_vqa(
    query: str,
    evidence_text: str,
    image_paths: list[str | Path],
    cfg: VLMConfig,
    *,
    mode: str = "letter",
    image_labels: list[str] | None = None,
    max_tokens: int | None = None,
) -> str:
    """DVD-style final ANSWER head: emit a letter (MCQ) or concise phrase (open).

    The upstream agent's textual evidence and its own selected crop/patch pixels are
    supplied together; the model performs the final option/phrase decision. This is the
    perception->decision bridge the deterministic ``_compose_answer`` lacked.
    """
    from openai import OpenAI

    if mode == "letter":
        if os.environ.get("ANSWER_HEAD_GUARDED", "0") == "1":
            system_prompt = ANSWER_HEAD_SYSTEM_PROMPT_LETTER_GUARDED
        else:
            system_prompt = ANSWER_HEAD_SYSTEM_PROMPT_LETTER
    elif mode == "report":
        system_prompt = ANSWER_HEAD_SYSTEM_PROMPT_REPORT
    else:
        system_prompt = ANSWER_HEAD_SYSTEM_PROMPT_PHRASE
    call_cfg = replace(cfg, temperature=0.0)
    if max_tokens is not None:
        call_cfg = replace(call_cfg, max_tokens=max_tokens)

    client = OpenAI(
        api_key=call_cfg.resolve_api_key(),
        base_url=call_cfg.base_url,
        timeout=call_cfg.timeout,
        max_retries=0,
    )
    user_text = query.strip()
    if mode == "report":
        user_text += "\n\nAnswer format requirement:\n" + report_answer_format_instruction()
    elif mode != "letter":
        user_text += "\n\nAnswer format requirement:\n" + phrase_answer_format_instruction(query)
    if evidence_text and evidence_text.strip():
        user_text += "\n\nCollected agent evidence (context, not ground truth):\n" + evidence_text.strip()
    content: list[dict] = [{"type": "text", "text": user_text}]
    labels = image_labels or [f"agent crop {index}" for index, _ in enumerate(image_paths, start=1)]
    for label, image_path in zip(labels, image_paths):
        content.append({"type": "text", "text": f"Image label: {label}"})
        content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": _image_data_url(
                        image_path,
                        call_cfg.max_image_side,
                        image_format=call_cfg.image_format,
                        jpeg_quality=call_cfg.jpeg_quality,
                    )
                },
            }
        )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": content},
    ]
    resp = _create_chat_completion_with_retries(
        client=client,
        cfg=call_cfg,
        request_label=f"final answer head ({mode})",
        messages=messages,
    )
    result = resp.choices[0].message.content
    if not result or not str(result).strip():
        raise RuntimeError("VLM returned empty final answer")
    answer_text = str(result)

    if mode != "letter":
        contract = growth_pattern_contract(query)
        if contract and violates_growth_pattern_contract(answer_text, contract):
            # One constrained format-repair attempt only; never truncate the label ourselves.
            repair_messages = [
                *messages,
                {"role": "assistant", "content": answer_text},
                {
                    "role": "user",
                    "content": (
                        "Your previous answer did not follow the required format. "
                        + phrase_answer_format_instruction(query)
                        + " Output only the label(s); no other text."
                    ),
                },
            ]
            repair_resp = _create_chat_completion_with_retries(
                client=client,
                cfg=call_cfg,
                request_label=f"final answer head format-repair ({mode})",
                messages=repair_messages,
            )
            repaired = repair_resp.choices[0].message.content
            if repaired and str(repaired).strip():
                answer_text = str(repaired)
    return answer_text


GLOBAL_REGISTRY_SYSTEM_PROMPT = (
    "You are a professional pathology visual registry AI. Build a global, searchable "
    "slide-level visual registry from a prepared WSI visual package. The package contains "
    "a thumbnail, a tissue/artifact overlay, a representative ROI montage selected by CONCH, "
    "and ROI metadata with coordinates and concept scores. Treat CONCH scores only as "
    "relative retrieval/ranking cues, not diagnostic evidence. Do NOT request or assume "
    "access to the raw WSI. Do NOT provide a final diagnosis, clinical subtype, grade, "
    "molecular status, or treatment implication. Return valid JSON only."
)

GLOBAL_REGISTRY_USER_PROMPT = (
    "Create a slide-level registry for this LUNG WSI from the provided global visual package. "
    "Use the whole-slide thumbnail for global layout, the tissue/artifact overlay for computed "
    "QC context, the ROI montage for representative visual subjects, and the ROI metadata for "
    "coordinates and weak CONCH retrieval cues. CONCH can help name candidate search directions "
    "or ROI anchors, but it must not be described as confirming or supporting a diagnostic claim. "
    "QC conclusions must mainly follow the computed QC metadata; visible artifacts may be noted "
    "as supporting observations only. "
    "Return exactly one JSON object with this schema:\n"
    "{\n"
    '  "global_tissue_layout": "one concise sentence about tissue layout and ROI distribution",\n'
    '  "major_tissue_patterns": ["global slide-level patterns, not per-ROI captions"],\n'
    '  "candidate_diagnostic_entities": [\n'
    "    {\n"
    '      "entity": "visible histology entity or CONCH-retrieved candidate search direction",\n'
    '      "spatial_distribution": "where it appears on the slide using ROI IDs/coordinates",\n'
    '      "supporting_rois": ["R001"],\n'
    '      "confidence": "low | moderate | high | not_assessable"\n'
    "    }\n"
    "  ],\n"
    '  "available_roi_list": ["R001"],\n'
    '  "qc_notes": "computed QC: pass/warning/reject/unknown; visible artifact notes if any"\n'
    "}\n"
    "Keep the output global and index-like. Do not rewrite local ROI captions here."
)

_API_KEY_ENVS = ("OPENAI_API_KEY", "DASHSCOPE_API_KEY", "HEPAAGENT_QWEN_API_KEY", "NEW_API_KEY")


@dataclass
class VLMConfig:
    """Vision backend config for an OpenAI-compatible endpoint."""

    model: str = os.environ.get("HEPAAGENT_QWEN_MODEL", "qwen3-vl-plus")
    base_url: str = field(default_factory=default_api_base_url)
    api_key: str | None = None
    temperature: float = 0.2
    max_image_side: int | None = None
    image_format: str = "jpeg"
    jpeg_quality: int = 90
    max_tokens: int | None = 1024
    max_retries: int = 3
    retry_sleep_seconds: float = 2.0
    timeout: int = 120

    def resolve_api_key(self) -> str:
        """Resolve API key from explicit config or environment."""
        if self.api_key:
            return self.api_key
        for env in _API_KEY_ENVS:
            key = os.environ.get(env)
            if key:
                return key
        raise RuntimeError(f"VLM api key not set; pass one explicitly or export one of {_API_KEY_ENVS}.")


def _image_data_url(
    image_path: str | Path,
    max_side: int | None,
    *,
    image_format: str = "png",
    jpeg_quality: int = 95,
) -> str:
    """Return an image data URL, optionally downscaled.

    Resolution downscaling (``max_side``) and encoding are independent knobs:

    - ``image_format="png"`` keeps the image lossless (best fidelity). When
      ``max_side`` is ``None`` the original file bytes are sent untouched.
    - ``image_format="jpeg"`` re-encodes at ``jpeg_quality`` to shrink the
      request payload and avoid gateway disconnects/timeouts on large images.
    """
    import io
    from PIL import Image

    fmt = (image_format or "png").lower()

    if fmt != "jpeg" and not max_side:
        b64 = base64.b64encode(Path(image_path).read_bytes()).decode("utf-8")
        return f"data:image/png;base64,{b64}"

    im = Image.open(image_path).convert("RGB")
    if max_side:
        im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    if fmt == "jpeg":
        im.save(buf, format="JPEG", quality=jpeg_quality)
        mime = "image/jpeg"
    else:
        im.save(buf, format="PNG")
        mime = "image/png"
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:{mime};base64,{b64}"


def describe_roi_image(
    image_path: str | Path,
    cfg: VLMConfig,
    *,
    system_prompt: str = DESCRIBER_SYSTEM_PROMPT,
    user_prompt: str = DESCRIBER_USER_PROMPT,
) -> str:
    """Call the VLM on one ROI crop and return its description."""
    from openai import OpenAI

    client = OpenAI(api_key=cfg.resolve_api_key(), base_url=cfg.base_url, timeout=cfg.timeout, max_retries=0)
    data_url = _image_data_url(
        image_path, cfg.max_image_side, image_format=cfg.image_format, jpeg_quality=cfg.jpeg_quality
    )
    resp = _create_chat_completion_with_retries(
        client=client,
        cfg=cfg,
        request_label=f"ROI VLM describe for {Path(image_path).name}",
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_prompt},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            },
        ],
    )
    content = resp.choices[0].message.content
    if not content or not str(content).strip():
        raise RuntimeError("VLM returned empty description")
    return str(content)


def describe_global_registry(
    image_paths: list[str | Path],
    metadata_text: str,
    cfg: VLMConfig,
    *,
    system_prompt: str = GLOBAL_REGISTRY_SYSTEM_PROMPT,
    user_prompt: str = GLOBAL_REGISTRY_USER_PROMPT,
) -> str:
    """Call the VLM on a prepared global visual package and return JSON text."""
    from openai import OpenAI

    client = OpenAI(api_key=cfg.resolve_api_key(), base_url=cfg.base_url, timeout=cfg.timeout, max_retries=0)
    content: list[dict] = [
        {"type": "text", "text": user_prompt + "\n\nROI/QC metadata JSON:\n" + metadata_text}
    ]
    for image_path in image_paths:
        content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": _image_data_url(
                        image_path,
                        cfg.max_image_side,
                        image_format=cfg.image_format,
                        jpeg_quality=cfg.jpeg_quality,
                    )
                },
            }
        )
    resp = _create_chat_completion_with_retries(
        client=client,
        cfg=cfg,
        request_label="global VLM registry",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ],
    )
    result = resp.choices[0].message.content
    if not result or not str(result).strip():
        raise RuntimeError("VLM returned empty global registry")
    return str(result)


def describe_global_query_inspection(
    image_paths: list[str | Path],
    metadata_text: str,
    cfg: VLMConfig,
    *,
    image_labels: list[str] | None = None,
) -> str:
    """Run query-conditioned global visual browsing over Stage 1 and candidate-bank views."""
    from openai import OpenAI

    client = OpenAI(api_key=cfg.resolve_api_key(), base_url=cfg.base_url, timeout=cfg.timeout, max_retries=0)
    content: list[dict] = [
        {"type": "text", "text": GLOBAL_QUERY_INSPECT_USER_PROMPT + "\n\nBrowse metadata JSON:\n" + metadata_text}
    ]
    labels = image_labels or [f"global view {index}" for index, _ in enumerate(image_paths, start=1)]
    for label, image_path in zip(labels, image_paths):
        content.append({"type": "text", "text": f"Image label: {label}"})
        content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": _image_data_url(
                        image_path,
                        cfg.max_image_side,
                        image_format=cfg.image_format,
                        jpeg_quality=cfg.jpeg_quality,
                    )
                },
            }
        )
    resp = _create_chat_completion_with_retries(
        client=client,
        cfg=cfg,
        request_label="query-time global browse VLM",
        messages=[
            {"role": "system", "content": GLOBAL_QUERY_INSPECT_SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ],
    )
    result = resp.choices[0].message.content
    if not result or not str(result).strip():
        raise RuntimeError("VLM returned empty query-time global browse")
    return str(result)


def describe_patch_inspection(
    image_paths: list[str | Path],
    metadata_text: str,
    cfg: VLMConfig,
    *,
    image_labels: list[str] | None = None,
    system_prompt: str = PATCH_INSPECT_SYSTEM_PROMPT,
    user_prompt: str = PATCH_INSPECT_USER_PROMPT,
    max_tokens: int | None = None,
) -> str:
    """Call the VLM for query-time claim-specific local visual verification.

    ``max_tokens`` overrides ``cfg.max_tokens`` for this call only; the inspect JSON
    schema is large, so a generous cap avoids truncated / unparseable JSON output.
    """
    from openai import OpenAI

    if max_tokens is not None:
        cfg = replace(cfg, max_tokens=max_tokens)
    client = OpenAI(api_key=cfg.resolve_api_key(), base_url=cfg.base_url, timeout=cfg.timeout, max_retries=0)
    content: list[dict] = [
        {"type": "text", "text": user_prompt + "\n\nPatch Inspect metadata JSON:\n" + metadata_text}
    ]
    labels = image_labels or [f"inspection image {index}" for index, _ in enumerate(image_paths, start=1)]
    for label, image_path in zip(labels, image_paths):
        content.append({"type": "text", "text": f"Image label: {label}"})
        content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": _image_data_url(
                        image_path,
                        cfg.max_image_side,
                        image_format=cfg.image_format,
                        jpeg_quality=cfg.jpeg_quality,
                    )
                },
            }
        )
    resp = _create_chat_completion_with_retries(
        client=client,
        cfg=cfg,
        request_label="query-time Patch Inspect VLM",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ],
    )
    result = resp.choices[0].message.content
    if not result or not str(result).strip():
        raise RuntimeError("VLM returned empty patch inspection")
    return str(result)


def _create_chat_completion_with_retries(*, client, cfg: VLMConfig, request_label: str, messages: list[dict]):
    """Call chat.completions with explicit retry context for flaky compatible endpoints."""
    kwargs = {
        "model": cfg.model,
        "messages": messages,
        "temperature": cfg.temperature,
    }
    if cfg.max_tokens is not None:
        kwargs["max_tokens"] = cfg.max_tokens
    attempts = max(1, int(cfg.max_retries) + 1)
    last_exc: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return client.chat.completions.create(**kwargs)
        except Exception as exc:
            last_exc = exc
            if attempt >= attempts:
                break
            time.sleep(float(cfg.retry_sleep_seconds) * attempt)
    raise RuntimeError(
        f"{request_label} failed after {attempts} attempt(s) using model={cfg.model}, "
        f"base_url={cfg.base_url}, max_image_side={cfg.max_image_side}. "
        "If the endpoint disconnects on image requests, try a smaller runtime.vlm.max_image_side "
        "or verify that the model supports OpenAI-compatible image_url data URLs."
    ) from last_exc
