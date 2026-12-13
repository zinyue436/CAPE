#!/usr/bin/env python3
"""Build a conservative TCGA/HISTAI specimen-type audit.

The final VQA table does not carry a dedicated specimen-type field.  This audit
therefore keeps the lexical evidence used for every non-TCGA decision and does
not turn missing evidence into a positive resection/biopsy claim.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


BIOPSY_RE = re.compile(
    r"\b(?:biops(?:y|ies|ied)|bronchial\s+biopsy|fragment(?:s|ed)?|tissue\s+fragment(?:s)?|"
    r"\bcore\b|small\s+(?:sample|specimen)|limited\s+sample|scant\s+(?:sample|tissue|material))\b",
    re.I,
)
RESECTION_RE = re.compile(
    r"\b(?:resection|lobectomy|wedge\s+resection|pneumonectomy|surgical\s+specimen)\b",
    re.I,
)


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def text_for(row: dict[str, str]) -> str:
    return " ".join(
        (row.get(key) or "").strip()
        for key in ("Question", "report_evidence", "visual_basis", "source_answer")
    )


def classify(slide_rows: list[dict[str, str]]) -> tuple[str, str, str]:
    dataset = (slide_rows[0].get("dataset") or "").upper()
    text = " ".join(text_for(row) for row in slide_rows)
    biopsy_hits = sorted({m.group(0) for m in BIOPSY_RE.finditer(text)}, key=str.lower)
    resection_hits = sorted({m.group(0) for m in RESECTION_RE.finditer(text)}, key=str.lower)
    if dataset == "TCGA":
        # Project-level assumption used for this audit; not a per-slide report claim.
        return "resection_assumed_project", "assessable_assumed", "TCGA project cohort; specimen assumed surgical/resection for this audit"
    if biopsy_hits:
        return "biopsy_like", "architecture_not_assessable", "; ".join(biopsy_hits)
    if resection_hits:
        return "resection_like", "assessable_text_supported", "; ".join(resection_hits)
    return "uncertain", "architecture_unknown", "no specimen-type lexical evidence in retained VQA text"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vqa-csv", type=Path, required=True)
    parser.add_argument("--predictions-csv", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_csv(args.vqa_csv)
    by_slide: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_slide[row["Slide"]].append(row)

    audit_rows: list[dict[str, str]] = []
    for slide, slide_rows in sorted(by_slide.items()):
        specimen_type, architecture, evidence = classify(slide_rows)
        first = slide_rows[0]
        audit_rows.append(
            {
                "slide": slide,
                "case_id": first.get("case_id", ""),
                "dataset": first.get("dataset", ""),
                "cohort": first.get("cohort", ""),
                "tumor": first.get("Tumor", ""),
                "n_vqa_rows": str(len(slide_rows)),
                "focus_set": ";".join(sorted({r.get("focus", "") for r in slide_rows})),
                "specimen_type": specimen_type,
                "architecture_status": architecture,
                "specimen_evidence": evidence,
            }
        )

    pred_by_id: dict[str, dict[str, str]] = {}
    if args.predictions_csv and args.predictions_csv.exists():
        pred_by_id = {r["ID"]: r for r in load_csv(args.predictions_csv)}
    for row in audit_rows:
        matching = [r for r in rows if r["Slide"] == row["slide"] and r.get("ID") in pred_by_id]
        pred_rows = [pred_by_id[r["ID"]] for r in matching]
        row["model_80_n"] = str(len(pred_rows))
        row["model_80_correct"] = str(sum(int(r.get("correct", 0)) for r in pred_rows))
        row["model_80_accuracy"] = (
            f"{sum(int(r.get('correct', 0)) for r in pred_rows) / len(pred_rows):.6f}" if pred_rows else ""
        )

    fieldnames = list(audit_rows[0]) if audit_rows else []
    with (args.out_dir / "slide_audit.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(audit_rows)

    summary: dict[str, object] = {
        "vqa_rows": len(rows),
        "slides": len(audit_rows),
        "by_dataset": dict(Counter(r["dataset"] for r in audit_rows)),
        "by_cohort": dict(Counter(r["cohort"] for r in audit_rows)),
        "by_specimen_type": dict(Counter(r["specimen_type"] for r in audit_rows)),
        "by_architecture_status": dict(Counter(r["architecture_status"] for r in audit_rows)),
        "model_80": {},
    }
    if pred_by_id:
        for specimen in sorted({r["specimen_type"] for r in audit_rows}):
            slide_set = {r["slide"] for r in audit_rows if r["specimen_type"] == specimen}
            joined = [r for r in pred_by_id.values() if r.get("Slide") in slide_set]
            summary["model_80"][specimen] = {
                "n": len(joined),
                "correct": sum(int(r.get("correct", 0)) for r in joined),
                "accuracy": (sum(int(r.get("correct", 0)) for r in joined) / len(joined)) if joined else None,
            }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
