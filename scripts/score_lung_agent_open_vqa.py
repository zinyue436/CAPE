#!/usr/bin/env python3
"""Score lung_agent_code_v2 direct answers on open-ended morph_lung VQA metrics.

This script does not run WSI Stage1/Stage2. It consumes the run_index.json
produced by run_morph_lung_vqa_agent.py, reads each Stage 2 answer directly,
and writes the same open_predictions.csv/open_report.json format used by
benchmark/open_vqa_eval.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BENCH_ROOT = PROJECT_ROOT / "third_party/benchmark"
DEFAULT_VQA_CSV = PROJECT_ROOT / "data/questions.csv"
DEFAULT_OUT_ROOT = PROJECT_ROOT / "outputs/benchmark"

LETTERS = ("A", "B", "C", "D")


def clean_text(value: object) -> str:
    return " ".join(str(value or "").split())


def safe_name(value: str) -> str:
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    return name.strip("._") or "item"


def run_key(row: dict[str, str], query_mode: str) -> str:
    slide = safe_name(row["Slide"])
    if query_mode == "question":
        return f"{slide}__ID_{safe_name(row['ID'])}"
    if query_mode == "open":
        return f"{slide}__open_ID_{safe_name(row['ID'])}"
    focus = safe_name((row.get("focus") or row.get("Narrow Category") or "general").lower())
    return f"{slide}__focus_{focus}"


def load_csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def load_json(path: Path | str, default: Any = None) -> Any:
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except Exception:
        return default


def gold_text(row: dict[str, str]) -> str:
    answer = str(row.get("Answer", "")).strip().upper()
    if answer in LETTERS and clean_text(row.get(answer)):
        return clean_text(row[answer])
    return clean_text(row.get("source_answer") or row.get("Answer"))


def import_open_metrics(benchmark_root: Path):
    if not (benchmark_root / "open_vqa_eval.py").is_file():
        raise FileNotFoundError("External open_vqa_eval.py is required; see scripts/README.md")
    sys.path.insert(0, str(benchmark_root))
    from open_vqa_eval import aggregate, group_report, row_metrics, _round  # type: ignore

    return aggregate, group_report, row_metrics, _round


def compact_agent_evidence(answer_path: str, evidence_path: str, max_items: int, max_chars: int) -> str:
    answer = load_json(answer_path, {}) or {}
    bank = load_json(evidence_path, {}) or {}
    lines = [
        f"agent_query: {clean_text(answer.get('query') or bank.get('query'))}",
        f"agent_answer: {clean_text(answer.get('answer'))}",
        f"evidence_sufficiency: {answer.get('evidence_sufficiency', '')}",
        f"human_review_reason: {clean_text(answer.get('human_review_reason'))}",
    ]
    if answer.get("subtype_impression") is not None:
        lines.append("subtype_impression: " + json.dumps(answer["subtype_impression"], ensure_ascii=False)[:3000])
    if answer.get("claim_polarity") is not None:
        lines.append("claim_polarity: " + json.dumps(answer["claim_polarity"], ensure_ascii=False)[:2000])
    items = bank.get("items") or []
    lines.append("dynamic_evidence_items:")
    for item in items[:max_items]:
        lines.append(
            "- "
            f"tool={item.get('tool_name')} "
            f"type={item.get('evidence_type')} "
            f"conf={item.get('confidence')} "
            f"query={clean_text(item.get('query'))} "
            f"finding={clean_text(item.get('finding') or item.get('observation'))}"
        )
    text = "\n".join(lines)
    if len(text) > max_chars:
        text = text[:max_chars] + "\n[TRUNCATED]"
    return text


def prompt_open_answer(row: dict[str, str], evidence: str) -> str:
    format_rule = open_answer_format_rule(row)
    return (
        "You are converting a lung H&E WSI agent evidence bundle into an open-ended VQA answer.\n"
        "Use ONLY the visual morphology evidence below. Do not use immunohistochemistry, molecular markers, "
        "staging, treatment, clinical assumptions, or report-only clues.\n"
        "Answer the question with a concise pathology phrase. Do not include explanation, uncertainty prose, "
        "or a sentence. Prefer the shortest phrase that directly answers the question. "
        "Examples of style: 'Adenocarcinoma', 'Solid-nested', 'Poorly differentiated', 'Tumor necrosis present'.\n"
        f"{format_rule}\n"
        "If evidence is insufficient, still give the best visually supported phrase; use UNKNOWN only if there is "
        "no relevant visual evidence at all.\n\n"
        f"Question:\n{clean_text(row.get('Question'))}\n\n"
        f"Benchmark focus: {clean_text(row.get('focus') or row.get('Narrow Category'))}\n\n"
        f"Agent visual evidence:\n{evidence}\n\n"
        "Concise answer:"
    )


def open_answer_format_rule(row: dict[str, str]) -> str:
    """Keep raw-agent answer granularity aligned with the main Answer Head.

    Mirrors ``lung_wsi_agent_v2.vlm.describe.growth_pattern_contract``: the question
    wording (not the benchmark focus category) decides whether one dominant label, one
    additional label, or up to two labels are requested.
    """
    question = clean_text(row.get("Question"))
    focus = clean_text(row.get("focus") or row.get("Narrow Category")).lower().replace("_", " ")
    is_growth_pattern = "growth pattern" in focus or bool(
        re.search(
            r"\b(?:growth|architectural)\s+patterns?\b|"
            r"\b(?:predominant|dominant|main|primary|characteristic)\b.{0,40}"
            r"\b(?:architecture|arranged|arrangement|pattern|patterns|morphology)\b|"
            r"\bpatterns?\b",
            question,
            flags=re.I,
        )
    )
    if not is_growth_pattern:
        return "Output only the shortest phrase that directly answers the question."
    if re.search(r"\b(?:in addition|additional|also (?:present|noted|seen))\b", question, flags=re.I):
        return (
            "Growth-pattern output rule: output exactly one canonical label for the additional pattern "
            "the question asks for (do not restate the predominant pattern); 1-3 words, no 'and', '/', "
            "commas, or parentheses, and omit descriptors, stroma, diagnosis, and explanation."
        )
    if re.search(r"\b(?:predominant|dominant|main|primary)\b", question, flags=re.I):
        return (
            "Growth-pattern output rule: output exactly one best-supported dominant canonical pattern "
            "label, ideally 1-3 words, even if multiple patterns are visible or the question uses the plural; "
            "do not use 'and', '/', commas, or parentheses, and omit secondary patterns, descriptors, stroma, "
            "diagnosis, and explanation."
        )
    if re.search(r"\bpatterns\b", question, flags=re.I):
        return (
            "Growth-pattern output rule: output at most two canonical pattern labels (each 1-3 words), "
            "separated by a single comma if two are present; do not output more than two labels, and omit "
            "descriptors, stroma, diagnosis, and explanation."
        )
    return (
        "Growth-pattern output rule: output exactly one best-supported dominant canonical pattern "
        "label, ideally 1-3 words, even if multiple patterns are visible or the question uses the plural; "
        "do not use 'and', '/', commas, or parentheses, and omit secondary patterns, descriptors, stroma, "
        "diagnosis, and explanation."
    )


def api_key(args: argparse.Namespace) -> str:
    key = (
        args.api_key
        or os.environ.get("OPENAI_API_KEY")
        or os.environ.get("DASHSCOPE_API_KEY")
        or os.environ.get("QWEN_API_KEY")
    )
    if not key:
        raise RuntimeError("Set OPENAI_API_KEY, DASHSCOPE_API_KEY, QWEN_API_KEY, or --api-key.")
    return key


def build_client(args: argparse.Namespace):
    from openai import OpenAI

    return OpenAI(api_key=api_key(args), base_url=args.base_url, timeout=args.timeout)


def call_llm(client: Any, row: dict[str, str], evidence: str, args: argparse.Namespace) -> str:
    prompt = prompt_open_answer(row, evidence)
    last_error: Exception | None = None
    for attempt in range(args.retries + 1):
        try:
            resp = client.chat.completions.create(
                model=args.model,
                temperature=0,
                max_tokens=args.max_tokens,
                timeout=args.timeout,
                messages=[{"role": "user", "content": prompt}],
            )
            return clean_prediction(resp.choices[0].message.content or "")
        except Exception as exc:  # pragma: no cover - depends on remote API
            last_error = exc
            if attempt < args.retries:
                time.sleep(args.retry_sleep)
    return "API_ERROR: " + repr(last_error)[:300]


def clean_prediction(text: str) -> str:
    text = clean_text(text)
    text = re.sub(r"^Concise answer:\s*", "", text, flags=re.I)
    text = text.strip("`'\" ")
    if "\n" in text:
        text = text.splitlines()[0].strip()
    return text


def agent_answer_text(answer_path: str | Path) -> str:
    answer = load_json(answer_path, {}) or {}
    if isinstance(answer, dict):
        return str(answer.get("answer") or "").strip()
    return str(answer or "").strip()


def skip_reason(prediction: str) -> str:
    if not prediction:
        return "empty"
    if prediction.startswith("API_ERROR"):
        return "api_error"
    if prediction.upper() == "UNKNOWN":
        return "unknown"
    if prediction.startswith("MISSING_AGENT_RUN"):
        return "missing_agent_run"
    if prediction.startswith("MISSING_AGENT_ANSWER"):
        return "missing_agent_answer"
    return ""


def write_outputs(out_dir: Path, rows: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    aggregate, group_report, _row_metrics, _round = import_open_metrics(args.benchmark_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "ID",
        "Slide",
        "Tumor",
        "Broad",
        "Narrow",
        "focus",
        "question",
        "gold_letter",
        "gold_text",
        "prediction",
        "skip_reason",
        "exact_match",
        "relaxed_match",
        "bleu1",
        "bleu2",
        "bleu4",
        "rouge_l",
        "meteor",
        "agent_run_key",
        "answer_path",
        "evidence_path",
    ]
    with open(out_dir / "open_predictions.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    report = aggregate(rows)
    report.update(
        {
            "adapter": "lung_agent_v2",
            "model": "lung_agent_v2",
            "prompt_version": "open_visual_hne_short_answer_20260707",
            "scoring_method": "raw_agent_answer_no_llm",
            "reference": "gold option text selected by Answer letter",
            "source_run_index": str(args.run_index),
            "agent_query_mode": args.agent_query_mode,
            "by_broad": group_report(rows, "Broad"),
            "by_narrow": group_report(rows, "Narrow"),
            "by_focus": group_report(rows, "focus"),
        }
    )
    with open(out_dir / "open_report.json", "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    return report


def load_existing(path: Path) -> tuple[list[dict[str, Any]], set[str]]:
    if not path.exists():
        return [], set()
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    done = {str(row["ID"]) for row in rows if row.get("prediction") and not row.get("prediction", "").startswith("API_ERROR")}
    return rows, done


def process_row(row: dict[str, str], run_index: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    aggregate, group_report, row_metrics, _round = import_open_metrics(args.benchmark_root)
    key = run_key(row, args.agent_query_mode)
    item = run_index.get(key)
    if not item:
        pred = "MISSING_AGENT_RUN"
        answer_path = ""
        evidence_path = ""
    else:
        answer_path = item.get("answer_path", "")
        evidence_path = item.get("evidence_path", "")
        pred = agent_answer_text(answer_path)
        if not pred:
            pred = "MISSING_AGENT_ANSWER"
    ref = gold_text(row)
    metrics = row_metrics(pred, ref)
    out = {
        "ID": row.get("ID", ""),
        "Slide": row.get("Slide", ""),
        "Tumor": row.get("Tumor", ""),
        "Broad": row.get("Broad Category", ""),
        "Narrow": row.get("Narrow Category", ""),
        "focus": row.get("focus") or row.get("Narrow Category", ""),
        "question": row.get("Question", ""),
        "gold_letter": row.get("Answer", ""),
        "gold_text": ref,
        "prediction": pred[: args.raw_max_chars],
        "skip_reason": skip_reason(pred),
        "agent_run_key": key,
        "answer_path": answer_path,
        "evidence_path": evidence_path,
    }
    out.update({name: _round(value) for name, value in metrics.items()})
    return out


def filter_rows(rows: list[dict[str, str]], args: argparse.Namespace) -> list[dict[str, str]]:
    if getattr(args, "ids", None):
        wanted_ids = {str(item).strip() for item in args.ids}
        rows = [row for row in rows if str(row.get("ID", "")).strip() in wanted_ids]
    if getattr(args, "ids_file", None):
        with open(args.ids_file, encoding="utf-8") as handle:
            file_ids = {line.strip() for line in handle if line.strip()}
        rows = [row for row in rows if str(row.get("ID", "")).strip() in file_ids]
    if args.tumor:
        rows = [row for row in rows if row.get("Tumor") in set(args.tumor)]
    if args.focus:
        wanted = {focus.lower() for focus in args.focus}
        rows = [row for row in rows if (row.get("focus") or "").lower() in wanted]
    if args.slides:
        rows = [row for row in rows if row.get("Slide") in set(args.slides)]
    if args.limit:
        rows = rows[: args.limit]
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vqa-csv", type=Path, default=DEFAULT_VQA_CSV)
    parser.add_argument("--benchmark-root", type=Path, required=True, help="External evaluation checkout containing open_vqa_eval.py.")
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--run-index", type=Path, default=None)
    parser.add_argument("--agent-query-mode", choices=["focus", "question", "open"], default="open")
    parser.add_argument("--tumor", nargs="*", default=[])
    parser.add_argument("--focus", nargs="*", default=[])
    parser.add_argument("--slides", nargs="*", default=[])
    parser.add_argument("--ids", nargs="*", default=[], help="Only score these VQA row IDs (subset validation).")
    parser.add_argument("--ids-file", type=Path, default=None, help="File with one VQA row ID per line to score.")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--model", default="qwen3.6-plus")
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"))
    parser.add_argument("--api-key", default="")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--retry-sleep", type=float, default=3.0)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--raw-max-chars", type=int, default=2000)
    parser.add_argument("--max-evidence-items", type=int, default=24)
    parser.add_argument("--max-evidence-chars", type=int, default=16000)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.out_root = args.out_root.resolve()
    args.run_index = args.run_index or (args.out_root / "run_index.json")
    out_dir = args.out or (args.out_root / "open_lung_agent")
    run_index = load_json(args.run_index, {}) or {}
    rows = filter_rows(load_csv(args.vqa_csv), args)
    print(
        f"rows={len(rows)} run_index={len(run_index)} out={out_dir} "
        f"agent_query_mode={args.agent_query_mode}",
        flush=True,
    )

    existing, done_ids = load_existing(out_dir / "open_predictions.csv") if args.resume else ([], set())
    pending = [row for row in rows if str(row.get("ID", "")) not in done_ids]
    out_rows = list(existing)
    for index, row in enumerate(pending, 1):
        item = process_row(row, run_index, args)
        out_rows.append(item)
        if index == 1 or index == len(pending) or index % 20 == 0:
            print(f"[{index}/{len(pending)}] ID={row.get('ID')} pred={item['prediction'][:80]}", flush=True)

    id_order = {str(row.get("ID", "")): i for i, row in enumerate(rows)}
    out_rows.sort(key=lambda item: id_order.get(str(item.get("ID", "")), 10**9))
    report = write_outputs(out_dir, out_rows, args)
    print(
        f"open lung_agent_v2: n={report['n']} coverage={report['coverage']} "
        f"bleu1={report['bleu1']} rouge_l={report['rouge_l']} -> {out_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
