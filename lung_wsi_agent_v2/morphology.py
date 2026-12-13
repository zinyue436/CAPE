"""Shared morphology evidence families and deterministic retrieval mappings."""

from __future__ import annotations

from enum import Enum
import re
from typing import Any


class MorphologyEvidenceFamily(str, Enum):
    """Region-level morphology evidence families used by reflection and retrieval."""

    KERATINIZING_ARCHITECTURE = "keratinizing_architecture"
    GLANDULAR_ACINAR_ARCHITECTURE = "glandular_acinar_architecture"
    PAPILLARY_ARCHITECTURE = "papillary_architecture"
    LEPIDIC_ARCHITECTURE = "lepidic_architecture"
    SMALL_BLUE_CELL_HIGH_GRADE_PATTERN = "small_blue_cell_high_grade_pattern"


class MorphologyEvidenceStatus(str, Enum):
    """Runtime verification state for one morphology evidence family."""

    CONFIRMED_PRESENT = "confirmed_present"
    PARTIALLY_SUPPORTED = "partially_supported"
    NOT_ASSESSED = "not_assessed"
    INSUFFICIENT_QUALITY = "insufficient_quality"
    CONFLICTING = "conflicting"
    ADEQUATELY_EXCLUDED = "adequately_excluded"


MORPHOLOGY_EVIDENCE_MAP: dict[MorphologyEvidenceFamily, str] = {
    MorphologyEvidenceFamily.KERATINIZING_ARCHITECTURE: "morph_keratinizing_architecture",
    MorphologyEvidenceFamily.GLANDULAR_ACINAR_ARCHITECTURE: (
        "morph_malignant_glandular_acinar_architecture"
    ),
    MorphologyEvidenceFamily.PAPILLARY_ARCHITECTURE: "morph_papillary_architecture",
    MorphologyEvidenceFamily.LEPIDIC_ARCHITECTURE: "morph_lepidic_architecture",
    MorphologyEvidenceFamily.SMALL_BLUE_CELL_HIGH_GRADE_PATTERN: (
        "morph_small_blue_cell_high_grade_pattern"
    ),
}

MORPHOLOGY_CONCEPTS: tuple[str, ...] = tuple(MORPHOLOGY_EVIDENCE_MAP.values())

MORPHOLOGY_SEARCH_SPECS: dict[MorphologyEvidenceFamily, dict[str, Any]] = {
    MorphologyEvidenceFamily.KERATINIZING_ARCHITECTURE: {
        "search_query": (
            "keratin pearls, unequivocal keratinization, dyskeratotic malignant cells, "
            "or keratinizing tumor nests"
        ),
        "verification_targets": [
            "keratin pearl",
            "unequivocal keratinization",
            "single-cell dyskeratosis",
            "intercellular bridges",
            "distinction from necrotic eosinophilic debris",
        ],
    },
    MorphologyEvidenceFamily.GLANDULAR_ACINAR_ARCHITECTURE: {
        "search_query": (
            "malignant gland formation, acinar architecture, or malignant epithelial cells "
            "forming true luminal spaces"
        ),
        "verification_targets": [
            "true malignant glandular lumen",
            "acinar organization",
            "epithelial polarity",
            "intracytoplasmic or luminal mucin",
            "distinction from tissue clefts and pseudolumina",
        ],
    },
    MorphologyEvidenceFamily.PAPILLARY_ARCHITECTURE: {
        "search_query": "malignant papillary architecture with fibrovascular cores",
        "verification_targets": [
            "true fibrovascular core",
            "malignant epithelial lining",
            "distinction from tissue folds",
            "distinction from floating tumor fragments",
        ],
    },
    MorphologyEvidenceFamily.LEPIDIC_ARCHITECTURE: {
        "search_query": (
            "atypical epithelial cells growing along pre-existing alveolar septa with "
            "preserved alveolar architecture"
        ),
        "verification_targets": [
            "growth along pre-existing alveolar walls",
            "preserved alveolar framework",
            "atypical epithelial lining",
            "distinction from reactive pneumocytes",
            "distinction from normal alveolar epithelium",
        ],
    },
    MorphologyEvidenceFamily.SMALL_BLUE_CELL_HIGH_GRADE_PATTERN: {
        "search_query": (
            "densely packed small malignant blue cells with scant cytoplasm, nuclear molding, "
            "and high-grade morphology"
        ),
        "verification_targets": [
            "small malignant cells",
            "scant cytoplasm",
            "nuclear molding",
            "finely granular chromatin",
            "inconspicuous nucleoli",
            "brisk mitotic or apoptotic activity",
            "necrosis",
            "distinction from lymphocytes",
            "distinction from crush artifact",
            "distinction from basaloid carcinoma",
        ],
    },
}

_QUERY_ALIASES: dict[MorphologyEvidenceFamily, tuple[str, ...]] = {
    MorphologyEvidenceFamily.KERATINIZING_ARCHITECTURE: (
        "keratin",
        "keratin pearl",
        "keratinizing",
        "dyskeratosis",
        "intercellular bridge",
        "squamous differentiation",
    ),
    MorphologyEvidenceFamily.GLANDULAR_ACINAR_ARCHITECTURE: (
        "gland",
        "glandular",
        "acinar",
        "true lumen",
        "luminal",
        "mucin",
    ),
    MorphologyEvidenceFamily.PAPILLARY_ARCHITECTURE: (
        "papillary",
        "micropapillary",
        "fibrovascular core",
    ),
    MorphologyEvidenceFamily.LEPIDIC_ARCHITECTURE: (
        "lepidic",
        "alveolar septa",
        "alveolar wall",
    ),
    MorphologyEvidenceFamily.SMALL_BLUE_CELL_HIGH_GRADE_PATTERN: (
        "small blue cell",
        "small-cell",
        "small cell",
        "nuclear molding",
        "scant cytoplasm",
    ),
}


def morphology_concept_for_family(
    family: MorphologyEvidenceFamily | str | None,
) -> str | None:
    """Return the one deterministic Stage-1 concept for an evidence family."""
    if family is None or family == "":
        return None
    try:
        normalized = (
            family
            if isinstance(family, MorphologyEvidenceFamily)
            else MorphologyEvidenceFamily(str(family))
        )
    except ValueError:
        return None
    return MORPHOLOGY_EVIDENCE_MAP[normalized]


def infer_direct_query_evidence_family(query: str) -> MorphologyEvidenceFamily | None:
    """Infer a family only for direct/legacy morphology queries."""
    normalized = re.sub(r"\s+", " ", query.lower().replace("_", " ")).strip()
    matches = [
        family
        for family, aliases in _QUERY_ALIASES.items()
        if any(alias in normalized for alias in aliases)
    ]
    return matches[0] if len(matches) == 1 else None


def morphology_search_spec(
    family: MorphologyEvidenceFamily | str,
) -> dict[str, Any]:
    """Return the immutable shared search/verification specification."""
    normalized = (
        family
        if isinstance(family, MorphologyEvidenceFamily)
        else MorphologyEvidenceFamily(str(family))
    )
    spec = MORPHOLOGY_SEARCH_SPECS[normalized]
    return {
        "search_query": str(spec["search_query"]),
        "verification_targets": list(spec["verification_targets"]),
    }
