#!/usr/bin/env python3
"""Run lung_agent_code_v2 on the morph_lung public VQA benchmark.

This is glue code around the v2 agent:
1. read the benchmark CSV and slide manifest,
2. build one Stage 1 database per slide,
3. run targeted Stage 2 answering per slide/focus, MCQ question, or open question,
4. parse the Stage 2 answer into A/B/C/D for MCQ scoring,
5. write harness-like predictions.csv and report.json.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml

os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

from lung_wsi_agent_v2.config import AppConfig, default_api_base_url
from lung_wsi_agent_v2.main import validate_slide_input  # noqa: E402
from lung_wsi_agent_v2.schemas import VisualUnit, WSIStaticDatabase  # noqa: E402
from lung_wsi_agent_v2.stage1.builder import Stage1DatabaseBuilder  # noqa: E402
from lung_wsi_agent_v2.stage1.cell_features import StarDistCellFeatureExtractor  # noqa: E402
from lung_wsi_agent_v2.stage2.agent import AgenticSearchRunner  # noqa: E402


DEFAULT_CHOICES = ("A", "B", "C", "D")
NUMERIC_CHOICES = tuple(str(index) for index in range(1, 31))
DEFAULT_VQA_CSV = PROJECT_ROOT / "data/questions.csv"
DEFAULT_MANIFEST_CSV = PROJECT_ROOT / "data/slides.csv"
DEFAULT_OUT_ROOT = PROJECT_ROOT / "outputs/benchmark"
DEFAULT_TEMPLATE_CONFIG = PROJECT_ROOT / "configs/real.local.yaml"

FOCUS_QUERIES = {
    "histologic_type": (
        "Assess the most likely lung tumor histologic type or subtype on H&E. "
        "Focus on adenocarcinoma, squamous cell carcinoma, small cell carcinoma, "
        "large cell/neuroendocrine carcinoma, and other morphology-based alternatives. "
        "Use only visual H&E morphology from inspected tumor-rich regions."
    ),
    "grade": (
        "Assess tumor differentiation or histologic grade on H&E. "
        "Look for gland/squamous differentiation, cytologic atypia, mitotic activity, "
        "solid growth, necrosis, and other morphology relevant to well, moderate, or poor differentiation. "
        "Use only visual H&E morphology from inspected tumor-rich regions."
    ),
    "growth_pattern": (
        "Assess the dominant tumor architectural growth pattern on H&E. "
        "Look for lepidic, acinar/glandular, papillary, micropapillary, solid/nested/sheet-like, "
        "keratinizing squamous, neuroendocrine, or other visible architecture. "
        "Use only visual H&E morphology from inspected tumor-rich regions."
    ),
    "necrosis": (
        "Assess whether tumor necrosis is present on H&E. "
        "Inspect candidate tumor-rich regions for geographic/coagulative necrosis, comedo-type necrosis, "
        "necrotic debris, and viable tumor context. Use only visual H&E morphology."
    ),
}


def clean_text(value: object) -> str:
    return " ".join(str(value or "").split())


def safe_name(value: str) -> str:
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    return name.strip("._") or "item"


def round_or_none(value: float | None, ndigits: int = 4) -> float | None:
    return None if value is None else round(float(value), ndigits)


def valid_letters(row: dict[str, str]) -> list[str]:
    """Return the choice labels present in either A--D or numeric MCQ form."""
    letters = [choice for choice in DEFAULT_CHOICES if clean_text(row.get(choice))]
    if letters:
        return letters
    numbers = [choice for choice in NUMERIC_CHOICES if clean_text(row.get(choice))]
    return numbers or list(DEFAULT_CHOICES)


def option_lines(row: dict[str, str]) -> str:
    return "\n".join(f"{letter}. {clean_text(row.get(letter))}" for letter in valid_letters(row))


def load_csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def load_manifest(path: Path) -> dict[str, dict[str, str]]:
    rows = load_csv(path)
    out: dict[str, dict[str, str]] = {}
    for row in rows:
        slide = row.get("slide_id") or row.get("Slide") or row.get("slide")
        if slide:
            out[slide] = row
    return out


def filter_rows(rows: list[dict[str, str]], args: argparse.Namespace) -> list[dict[str, str]]:
    if args.ids:
        wanted_ids = set(args.ids)
        rows = [row for row in rows if row.get("ID") in wanted_ids]
    if args.slides:
        wanted_slides = set(args.slides)
        rows = [row for row in rows if row.get("Slide") in wanted_slides]
    if args.tumor:
        wanted = set(args.tumor)
        rows = [row for row in rows if row.get("Tumor") in wanted]
    if args.focus:
        wanted_focus = {item.lower() for item in args.focus}
        rows = [row for row in rows if (row.get("focus") or "").lower() in wanted_focus]
    if args.slide_limit:
        seen: set[str] = set()
        keep_slides: set[str] = set()
        for row in rows:
            slide = row["Slide"]
            if slide not in seen:
                seen.add(slide)
                if len(keep_slides) < args.slide_limit:
                    keep_slides.add(slide)
            if len(keep_slides) >= args.slide_limit and len(seen) > args.slide_limit:
                break
        rows = [row for row in rows if row["Slide"] in keep_slides]
    if args.limit:
        rows = rows[: args.limit]
    return rows


def shard_rows(rows: list[dict[str, str]], args: argparse.Namespace) -> list[dict[str, str]]:
    if args.num_shards <= 1:
        return rows
    if args.shard_index < 0 or args.shard_index >= args.num_shards:
        raise ValueError(f"--shard-index must be in [0, {args.num_shards - 1}]")
    if args.shard_by == "slide":
        keys = []
        seen = set()
        for row in rows:
            key = row["Slide"]
            if key not in seen:
                seen.add(key)
                keys.append(key)
        selected = {key for i, key in enumerate(keys) if i % args.num_shards == args.shard_index}
        return [row for row in rows if row["Slide"] in selected]
    keys = []
    seen = set()
    for row in rows:
        key = run_key(row, args.agent_query_mode)
        if key not in seen:
            seen.add(key)
            keys.append(key)
    selected = {key for i, key in enumerate(keys) if i % args.num_shards == args.shard_index}
    return [row for row in rows if run_key(row, args.agent_query_mode) in selected]


def run_key(row: dict[str, str], query_mode: str) -> str:
    slide = safe_name(row["Slide"])
    if query_mode == "question":
        return f"{slide}__ID_{safe_name(row['ID'])}"
    if query_mode == "open":
        return f"{slide}__open_ID_{safe_name(row['ID'])}"
    focus = safe_name((row.get("focus") or row.get("Narrow Category") or "general").lower())
    return f"{slide}__focus_{focus}"


def prediction_uid(row: dict[str, str]) -> str:
    """Return the stable cross-batch VQA identifier when one is available."""
    return str(row.get("public_vqa_id") or row["ID"])


def agent_query(row: dict[str, str], query_mode: str) -> str:
    if query_mode == "question":
        return (
            f"Question:\n{clean_text(row.get('Question'))}\n\n"
            f"Options:\n{option_lines(row)}\n\n"
            "The available evidence comes from the same H&E whole-slide image. "
            "Use visual H&E morphology only. Do not use immunohistochemistry, molecular markers, "
            "staging, treatment, or clinical assumptions.\n\n"
            f"Return exactly one choice label from: {', '.join(valid_letters(row))}.\n"
            "Answer:"
        )
    if query_mode == "open":
        return (
            f"Question:\n{clean_text(row.get('Question'))}\n\n"
            "The available evidence comes from the same H&E whole-slide image. "
            "Use visual H&E morphology only. Do not use immunohistochemistry, molecular markers, "
            "staging, treatment, or clinical assumptions.\n\n"
            "Answer with a concise pathology phrase. Do not choose from options and do not include explanation.\n"
            "Answer:"
        )
    focus = (row.get("focus") or "").lower()
    base = FOCUS_QUERIES.get(
        focus,
        "Assess the visual H&E morphology relevant to the benchmark question using inspected tumor-rich regions only.",
    )
    return (
        f"{base}\n\n"
        f"Benchmark focus: {clean_text(row.get('focus') or row.get('Narrow Category'))}.\n"
        "Do not use IHC, molecular markers, staging, treatment, clinical assumptions, or report-only clues."
    )


def read_template_config(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"template config is not a mapping: {path}")
    return data


def make_config(
    template: dict[str, Any],
    slide_id: str,
    wsi_path: str,
    out_root: Path,
    args: argparse.Namespace,
) -> AppConfig:
    data = json.loads(json.dumps(template))
    data["case_id"] = safe_name(slide_id)
    data["slide_id"] = slide_id
    data["wsi_path"] = wsi_path
    data["output_dir"] = str(out_root / "agent_outputs")
    if args.planner_mode:
        data.setdefault("stage2", {})["planner_mode"] = args.planner_mode
    if args.optional_vlm_on_inspect is not None:
        data.setdefault("stage2", {})["optional_vlm_on_inspect"] = args.optional_vlm_on_inspect
    for key in [
        "top_k_regions",
        "inspection_units_per_region",
        "max_agent_steps",
        "max_diagnostic_passes",
        "max_steps_per_pass",
    ]:
        value = getattr(args, key)
        if value is not None:
            data.setdefault("stage2", {})[key] = value
    if args.conch_device:
        data.setdefault("runtime", {}).setdefault("conch", {})["device"] = args.conch_device
    if args.musk_device:
        data.setdefault("runtime", {}).setdefault("musk", {})["device"] = args.musk_device
    if args.cell_feature_extractor:
        data.setdefault("runtime", {})["cell_feature_extractor"] = args.cell_feature_extractor
    elif args.stage == "stardist":
        data.setdefault("runtime", {})["cell_feature_extractor"] = "stardist"
    if args.stardist_gpu is not None:
        data.setdefault("runtime", {}).setdefault("stardist", {})["gpu"] = args.stardist_gpu
    vlm_config = data.setdefault("runtime", {}).setdefault("vlm", {})
    if args.vlm_model:
        vlm_config["model"] = args.vlm_model
    if args.vlm_base_url:
        vlm_config["base_url"] = args.vlm_base_url
    if args.vlm_max_image_side is not None:
        vlm_config["max_image_side"] = args.vlm_max_image_side
    if args.vlm_max_retries is not None:
        vlm_config["max_retries"] = args.vlm_max_retries
    if args.vlm_retry_sleep_seconds is not None:
        vlm_config["retry_sleep_seconds"] = args.vlm_retry_sleep_seconds
    if args.thumbnail_max_size:
        data["thumbnail_max_size"] = args.thumbnail_max_size
    return AppConfig.model_validate(data)


def save_generated_config(config: AppConfig, out_root: Path) -> Path:
    path = out_root / "generated_configs" / f"{safe_name(config.resolved_slide_id)}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = config.model_dump(mode="json")
    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, sort_keys=False)
    return path


def database_path(config: AppConfig) -> Path:
    return config.static_database_dir / "database.json"


def build_or_load_database(config: AppConfig, args: argparse.Namespace) -> Path:
    db_path = database_path(config)
    if db_path.exists() and not args.rebuild_db:
        return db_path
    print(f"[stage1] build {config.resolved_slide_id} -> {db_path}", flush=True)
    validate_slide_input(config)
    built = Stage1DatabaseBuilder.from_config(config).build_to_path(config)
    return Path(built)


def backfill_stardist_database(config: AppConfig, db_path: Path, args: argparse.Namespace) -> dict[str, Any]:
    """Add StarDist features to an existing database without rerunning VLM/CONCH."""
    database = WSIStaticDatabase.load_json(db_path)
    extractor = StarDistCellFeatureExtractor(config)
    updated = 0
    skipped = 0
    failed = 0
    for record in database.patch_crop_inspection_index:
        if record.unit_type != "patch" or float(record.magnification) < 30.0:
            skipped += 1
            continue
        if record.cell_level_features.get("stardist_segmentation_success") is not None and not args.rerun_stardist:
            skipped += 1
            continue
        unit = VisualUnit(
            slide_id=record.slide_id,
            unit_id=record.inspection_unit_id,
            unit_type=record.unit_type,
            level0_bbox=record.level0_bbox,
            magnification=record.magnification,
            openslide_level=record.lazy_crop.openslide_level if record.lazy_crop else 0,
            parent_id=record.parent_region_id,
            image_path=record.representative_image_path,
            lazy_crop=record.lazy_crop,
        )
        try:
            features = extractor.extract_features(unit, config)
        except Exception as exc:
            failed += 1
            append_jsonl(
                args.out_root / "errors_stardist.jsonl",
                {
                    "stage": "stardist",
                    "slide": database.slide_id,
                    "inspection_unit_id": record.inspection_unit_id,
                    "database_path": str(db_path),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                },
            )
            if args.fail_fast:
                raise
            continue
        record.cell_level_features = features
        updated += 1

    if updated:
        database.save_json(db_path)
        index_path = database.slide_registry.index_paths.get("patch_crop_inspection_index")
        if index_path:
            with open(index_path, "w", encoding="utf-8") as handle:
                for record in database.patch_crop_inspection_index:
                    handle.write(record.model_dump_json() + "\n")
    summary = {
        "stage": "stardist",
        "slide": database.slide_id,
        "database_path": str(db_path),
        "updated": updated,
        "skipped": skipped,
        "failed": failed,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    append_jsonl(args.out_root / "stardist_backfill.jsonl", summary)
    return summary


def load_json(path: str | Path, default: Any = None) -> Any:
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except Exception:
        return default


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)


def append_jsonl(path: Path, item: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(item, ensure_ascii=False) + "\n")


def load_run_index(path: Path) -> dict[str, dict[str, Any]]:
    data = load_json(path, {})
    return data if isinstance(data, dict) else {}


def save_run_index_entry(path: Path, key: str, item: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(path.suffix + ".lock")
    with open(lock_path, "w", encoding="utf-8") as lock_handle:
        fcntl.flock(lock_handle, fcntl.LOCK_EX)
        data = load_run_index(path)
        data[key] = item
        tmp_path = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
        save_json(tmp_path, data)
        os.replace(tmp_path, path)
        fcntl.flock(lock_handle, fcntl.LOCK_UN)


def run_agent_for_key(
    key: str,
    rows: list[dict[str, str]],
    config: AppConfig,
    db_path: Path,
    run_index: dict[str, dict[str, Any]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    cached = run_index.get(key)
    if (
        cached
        and not args.rerun_agent
        and Path(cached.get("answer_path", "")).exists()
        and Path(cached.get("evidence_path", "")).exists()
    ):
        return cached

    row = rows[0]
    query = agent_query(row, args.agent_query_mode)
    print(f"[stage2] {key} rows={len(rows)}", flush=True)
    database = WSIStaticDatabase.load_json(db_path)
    runner = AgenticSearchRunner.from_config(config)
    result = runner.run(
        database=database,
        query=query,
        query_mode=args.agent_query_mode,
        output_dir=config.case_output_dir,
        source_database_path=str(db_path),
        top_k_regions=config.stage2.top_k_regions,
        inspection_units_per_region=config.stage2.inspection_units_per_region,
        optional_vlm_on_inspect=config.stage2.optional_vlm_on_inspect,
        max_agent_steps=config.stage2.max_agent_steps,
        max_diagnostic_passes=config.stage2.max_diagnostic_passes,
        max_steps_per_pass=config.stage2.max_steps_per_pass,
    )
    item = {
        "run_key": key,
        "slide": row["Slide"],
        "focus": row.get("focus", ""),
        "query_mode": args.agent_query_mode,
        "agent_query": query,
        "database_path": str(db_path),
        "answer_path": str(result.answer_path),
        "evidence_path": str(result.evidence_bank_path),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "row_ids": [r["ID"] for r in rows],
        "public_vqa_ids": [prediction_uid(r) for r in rows],
    }
    run_index[key] = item
    save_run_index_entry(args.out_root / "run_index.json", key, item)
    return item


def compact_agent_evidence(answer_path: str, evidence_path: str, max_items: int = 24, max_chars: int = 16000) -> str:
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
        finding = clean_text(item.get("finding") or item.get("observation"))
        lines.append(
            "- "
            f"tool={item.get('tool_name')} "
            f"type={item.get('evidence_type')} "
            f"conf={item.get('confidence')} "
            f"query={clean_text(item.get('query'))} "
            f"finding={finding}"
        )
    text = "\n".join(lines)
    if len(text) > max_chars:
        text = text[:max_chars] + "\n[TRUNCATED]"
    return text


def api_key(args: argparse.Namespace) -> str:
    key = (
        args.judge_api_key
        or os.environ.get("OPENAI_API_KEY")
        or os.environ.get("DASHSCOPE_API_KEY")
        or os.environ.get("QWEN_API_KEY")
    )
    if not key:
        raise RuntimeError("Set OPENAI_API_KEY, DASHSCOPE_API_KEY, QWEN_API_KEY, or --judge-api-key.")
    return key


def base_url(args: argparse.Namespace) -> str:
    return args.judge_base_url or os.environ.get("OPENAI_BASE_URL") or default_api_base_url()


def judge_prompt(row: dict[str, str], evidence: str) -> str:
    choices = valid_letters(row)
    allowed = ", ".join(choices)
    return (
        "You are a strict multiple-choice evaluator for a lung H&E WSI benchmark.\n"
        "Use ONLY the agent's visual morphology evidence below. Do not infer from the gold label, "
        "IHC, molecular markers, staging, treatment, or report-only clues.\n"
        "You MUST choose exactly one listed option. Abstention, UNKNOWN, indeterminate, and requests "
        "for additional tests or human review are not permitted. If the evidence is incomplete or "
        "ambiguous, choose the option with the strongest relative support from the available evidence.\n"
        "Return only JSON with keys: letter, confidence, rationale. "
        f"letter must be exactly one of: {allowed}.\n\n"
        f"Question:\n{clean_text(row.get('Question'))}\n\n"
        f"Options:\n{option_lines(row)}\n\n"
        f"Agent visual evidence:\n{evidence}"
    )


def parse_letter(text: object, choices: list[str] | tuple[str, ...] | None = None) -> str | None:
    if not text:
        return None
    valid = tuple(str(choice).upper() for choice in (choices or DEFAULT_CHOICES))
    raw = str(text).strip()
    # The benchmark judge is asked for a JSON object.  Parse this first rather
    # than relying on a free-text letter regex, which cannot see
    # {"letter": "A"} reliably.
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            letter = str(parsed.get("letter") or "").strip().upper()
            if letter in valid:
                return letter
    except json.JSONDecodeError:
        pass
    escaped = "|".join(sorted((re.escape(choice) for choice in valid), key=len, reverse=True))
    patterns = (
        rf"^\s*({escaped})\s*(?:[.)\]:,-]|\b|$)",
        rf"\b(?:ANSWER|OPTION|CHOICE|PREDICTION)\s*(?:IS|:|=)?\s*({escaped})\b",
        rf"\b(?:CORRECT\s+)?(?:ANSWER|OPTION|CHOICE)\s*(?:IS|:|=)\s*[\(\[]?({escaped})[\)\]]?",
    )
    for pattern in patterns:
        match = re.search(pattern, raw, re.I)
        if match:
            return match.group(1).upper()
    return None


def parse_confidence(text: object) -> str:
    try:
        data = json.loads(str(text or ""))
        value = data.get("confidence")
        return "" if value is None else str(value)
    except Exception:
        return ""


def agent_answer_text(answer_path: str | Path) -> str:
    answer = load_json(answer_path, {}) or {}
    if isinstance(answer, dict):
        return str(answer.get("answer") or "").strip()
    return str(answer or "").strip()


def skip_reason(raw: object, pred: str | None) -> str:
    text = str(raw or "")
    if pred:
        return ""
    if text.startswith("MISSING_AGENT_RUN"):
        return "missing_agent_run"
    if text.startswith("MISSING_AGENT_ANSWER"):
        return "missing_agent_answer"
    if "UNKNOWN" in text.upper():
        return "unknown"
    if text.startswith("API_ERROR"):
        return "api_error"
    if not text.strip():
        return "empty"
    return "unparseable"


def build_judge_client(args: argparse.Namespace):
    from openai import OpenAI

    return OpenAI(api_key=api_key(args), base_url=base_url(args), timeout=args.judge_timeout)


def call_judge(client: Any, row: dict[str, str], evidence: str, args: argparse.Namespace) -> str:
    choices = valid_letters(row)
    allowed = ", ".join(choices)
    prompt = judge_prompt(row, evidence)
    last_error: Exception | None = None
    last_raw = ""
    for attempt in range(args.judge_retries + 1):
        try:
            response = client.chat.completions.create(
                model=args.judge_model,
                temperature=0,
                max_tokens=256,
                timeout=args.judge_timeout,
                messages=[{"role": "user", "content": prompt}],
            )
            last_raw = str(response.choices[0].message.content or "").strip()
            if parse_letter(last_raw, choices):
                return last_raw
            prompt = (
                "Your previous response was invalid for a forced-choice benchmark. "
                "Do not abstain and do not explain outside JSON. Choose the closest best-supported option "
                "even when evidence is incomplete.\n"
                f"Return exactly: {{\"letter\": \"X\", \"confidence\": \"low|medium|high\", "
                f"\"rationale\": \"brief evidence-based reason\"}}, where X is one of: {allowed}.\n\n"
                f"Previous invalid response:\n{last_raw[:1000]}\n\n"
                f"{judge_prompt(row, evidence)}"
            )
        except Exception as exc:  # pragma: no cover - depends on remote API
            last_error = exc
        if attempt < args.judge_retries:
            time.sleep(args.judge_retry_sleep)
    if last_raw:
        return last_raw
    return f"API_ERROR: {last_error!r}"


def class_metrics(items: list[dict[str, Any]]) -> dict[str, Any]:
    labels = sorted(
        {str(item["gold"]) for item in items if str(item.get("gold") or "")},
        key=lambda value: (not value.isdigit(), int(value) if value.isdigit() else value),
    )
    per_class: dict[str, Any] = {}
    f1s: list[float] = []
    recalls: list[float] = []
    for label in labels:
        tp = sum(1 for item in items if item["gold"] == label and item["pred"] == label)
        fp = sum(1 for item in items if item["gold"] != label and item["pred"] == label)
        fn = sum(1 for item in items if item["gold"] == label and item["pred"] != label)
        support = sum(1 for item in items if item["gold"] == label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {
            "support": support,
            "precision": round_or_none(precision),
            "recall": round_or_none(recall),
            "f1": round_or_none(f1),
        }
        f1s.append(f1)
        recalls.append(recall)
    acc = sum(int(item["pred"] == item["gold"]) for item in items) / max(len(items), 1)
    return {
        "acc": round_or_none(acc),
        "macro_f1": round_or_none(sum(f1s) / len(f1s) if f1s else None),
        "balanced_acc": round_or_none(sum(recalls) / len(recalls) if recalls else None),
        "per_class": per_class,
    }


def group_report(items: list[dict[str, Any]]) -> dict[str, Any]:
    metrics = class_metrics(items)
    return {"n": len(items), "acc": metrics["acc"], "macro_f1": metrics["macro_f1"], "balanced_acc": metrics["balanced_acc"]}


def write_report(preds: list[dict[str, Any]], out_root: Path, args: argparse.Namespace) -> dict[str, Any]:
    overall = class_metrics(preds)
    answered = [item for item in preds if item["pred"]]
    answered_overall = class_metrics(answered) if answered else {
        "acc": None,
        "macro_f1": None,
        "balanced_acc": None,
        "per_class": {},
    }
    by_broad: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_narrow: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_focus: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in preds:
        by_broad[item["Broad"]].append(item)
        by_narrow[item["Narrow"]].append(item)
        by_focus[item["focus"]].append(item)
    report = {
        "adapter": "lung_agent_v2",
        "agent_query_mode": args.agent_query_mode,
        "scoring_method": (
            "parse_agent_answer_letter"
            if args.prediction_source == "agent"
            else "secondary_evidence_judge"
        ),
        "prompt_version": "v1_visual_hne_letter_20260619",
        "n": len(preds),
        "n_answered": len(answered),
        "coverage": round_or_none(len(answered) / max(len(preds), 1)),
        "skipped_no_answer": len(preds) - len(answered),
        "skip_reasons": dict(Counter(item["skip_reason"] for item in preds if item["skip_reason"])),
        "overall_acc": overall["acc"],
        "macro_f1": overall["macro_f1"],
        "balanced_acc": overall["balanced_acc"],
        "per_class": overall["per_class"],
        "answered_only": {
            "n": len(answered),
            "acc": answered_overall["acc"],
            "macro_f1": answered_overall["macro_f1"],
            "balanced_acc": answered_overall["balanced_acc"],
        },
        "by_broad": {key: group_report(value) for key, value in by_broad.items()},
        "by_narrow": {key: group_report(value) for key, value in by_narrow.items()},
        "by_focus": {key: group_report(value) for key, value in by_focus.items()},
    }
    save_json(out_root / "report.json", report)
    return report


def load_existing_predictions(path: Path) -> tuple[list[dict[str, Any]], set[str]]:
    if not path.exists():
        return [], set()
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    done = {
        str(row.get("public_vqa_id") or row.get("ID"))
        for row in rows
        if (row.get("public_vqa_id") or row.get("ID")) and row.get("pred")
    }
    return rows, done


def write_prediction_header(path: Path, fieldnames: list[str], append: bool) -> csv.DictWriter:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(path, "a" if append else "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(handle, fieldnames=fieldnames)
    if not append or path.stat().st_size == 0:
        writer.writeheader()
    writer._benchmark_handle = handle  # type: ignore[attr-defined]
    return writer


def close_writer(writer: csv.DictWriter) -> None:
    handle = getattr(writer, "_benchmark_handle", None)
    if handle is not None:
        handle.flush()
        handle.close()


def summarize_selection(rows: list[dict[str, str]], query_mode: str) -> None:
    groups = defaultdict(list)
    for row in rows:
        groups[run_key(row, query_mode)].append(row)
    print(f"rows={len(rows)} slides={len(set(row['Slide'] for row in rows))} agent_runs={len(groups)}")
    print("by_tumor", dict(Counter(row.get("Tumor", "") for row in rows)))
    print("by_focus", dict(Counter(row.get("focus", "") for row in rows)))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vqa-csv", type=Path, default=DEFAULT_VQA_CSV)
    parser.add_argument("--manifest-csv", type=Path, default=DEFAULT_MANIFEST_CSV)
    parser.add_argument("--template-config", type=Path, default=DEFAULT_TEMPLATE_CONFIG)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--tumor", nargs="*", default=[])
    parser.add_argument("--ids", nargs="*", default=[], help="Explicit VQA IDs; useful for a reproducible smoke subset.")
    parser.add_argument("--slides", nargs="*", default=[])
    parser.add_argument("--focus", nargs="*", default=[])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--slide-limit", type=int, default=0)
    parser.add_argument("--agent-query-mode", choices=["focus", "question", "open"], default="question")
    parser.add_argument(
        "--prediction-source",
        choices=["agent", "evidence-judge"],
        default="agent",
        help=(
            "How to score close VQA. 'agent' directly parses the Lung Agent answer (the historical "
            "1208 protocol); 'evidence-judge' explicitly opts into a second LLM pass over compacted evidence."
        ),
    )
    parser.add_argument("--stage", choices=["all", "build-db", "stardist", "agent", "judge"], default="all")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-by", choices=["slide", "run"], default="slide")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-agent", action="store_true", help="Only judge existing run_index entries.")
    parser.add_argument("--skip-judge", action="store_true", help="Only build DBs and agent evidence.")
    parser.add_argument("--rebuild-db", action="store_true")
    parser.add_argument("--build-missing-db", action="store_true", help="In --stage agent, build a missing DB instead of skipping it.")
    parser.add_argument("--rerun-agent", action="store_true")
    parser.add_argument("--rerun-judge", action="store_true")
    parser.add_argument("--rerun-stardist", action="store_true")
    parser.add_argument("--fail-fast", action="store_true", help="Stop the shard on the first build/agent error.")
    parser.add_argument("--planner-mode", choices=["rule_only", "llm_guided"], default=None)
    parser.add_argument("--optional-vlm-on-inspect", dest="optional_vlm_on_inspect", action="store_true", default=None)
    parser.add_argument("--no-optional-vlm-on-inspect", dest="optional_vlm_on_inspect", action="store_false")
    parser.add_argument("--top-k-regions", type=int, default=None)
    parser.add_argument("--inspection-units-per-region", type=int, default=None)
    parser.add_argument("--max-agent-steps", type=int, default=None)
    parser.add_argument("--max-diagnostic-passes", type=int, default=None)
    parser.add_argument("--max-steps-per-pass", type=int, default=None)
    parser.add_argument("--thumbnail-max-size", type=int, default=0)
    parser.add_argument("--conch-device", default="")
    parser.add_argument("--musk-device", default="")
    parser.add_argument("--cell-feature-extractor", choices=["none", "stardist"], default="")
    parser.add_argument("--stardist-gpu", type=int, default=None)
    parser.add_argument("--vlm-model", default="")
    parser.add_argument("--vlm-base-url", default="")
    parser.add_argument("--vlm-max-image-side", type=int, default=None)
    parser.add_argument("--vlm-max-retries", type=int, default=None)
    parser.add_argument("--vlm-retry-sleep-seconds", type=float, default=None)
    parser.add_argument("--judge-model", default="qwen-plus")
    parser.add_argument("--judge-base-url", default="")
    parser.add_argument("--judge-api-key", default="")
    parser.add_argument("--judge-timeout", type=float, default=120.0)
    parser.add_argument("--judge-retries", type=int, default=2)
    parser.add_argument("--judge-retry-sleep", type=float, default=3.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.out_root = args.out_root.resolve()
    args.out_root.mkdir(parents=True, exist_ok=True)

    rows = filter_rows(load_csv(args.vqa_csv), args)
    manifest = load_manifest(args.manifest_csv)
    rows = [row for row in rows if row.get("Slide") in manifest]
    rows = shard_rows(rows, args)
    summarize_selection(rows, args.agent_query_mode)
    if args.num_shards > 1:
        print(
            f"shard={args.shard_index}/{args.num_shards} shard_by={args.shard_by} stage={args.stage}",
            flush=True,
        )
    if args.dry_run:
        print(f"out_root={args.out_root}")
        return 0

    template = read_template_config(args.template_config)
    run_index_path = args.out_root / "run_index.json"
    run_index = load_run_index(run_index_path)

    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        groups[run_key(row, args.agent_query_mode)].append(row)

    configs: dict[str, AppConfig] = {}
    db_paths: dict[str, Path] = {}
    for slide in sorted({row["Slide"] for row in rows}):
        mrow = manifest[slide]
        wsi_path = mrow.get("path") or mrow.get("wsi_path")
        if not wsi_path:
            print(f"[skip] no WSI path for slide={slide}", flush=True)
            continue
        config = make_config(template, slide, wsi_path, args.out_root, args)
        save_generated_config(config, args.out_root)
        configs[slide] = config
        if args.stage in {"all", "build-db"} and not args.skip_agent:
            try:
                db_paths[slide] = build_or_load_database(config, args)
            except Exception as exc:
                append_jsonl(
                    args.out_root / "errors_build_db.jsonl",
                    {
                        "stage": "build-db",
                        "slide": slide,
                        "wsi_path": wsi_path,
                        "database_path": str(database_path(config)),
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    },
                )
                print(f"[error] build-db slide={slide}: {type(exc).__name__}: {exc}", flush=True)
                if args.fail_fast:
                    raise
                continue
        elif args.stage == "agent":
            db_path = database_path(config)
            if db_path.exists():
                db_paths[slide] = db_path
            elif args.build_missing_db:
                try:
                    db_paths[slide] = build_or_load_database(config, args)
                except Exception as exc:
                    append_jsonl(
                        args.out_root / "errors_build_db.jsonl",
                        {
                            "stage": "agent-build-missing-db",
                            "slide": slide,
                            "wsi_path": wsi_path,
                            "database_path": str(database_path(config)),
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                        },
                    )
                    print(f"[error] build-missing-db slide={slide}: {type(exc).__name__}: {exc}", flush=True)
                    if args.fail_fast:
                        raise
                    continue
            else:
                print(f"[skip] missing database for slide={slide}: {db_path}", flush=True)
        elif args.stage == "stardist":
            db_path = database_path(config)
            if db_path.exists():
                db_paths[slide] = db_path
            else:
                print(f"[skip] missing database for stardist slide={slide}: {db_path}", flush=True)

    if args.stage == "build-db":
        print(f"built/checked {len(db_paths)} database(s)")
        return 0

    if args.stage == "stardist":
        for index, (slide, db_path) in enumerate(sorted(db_paths.items()), 1):
            print(f"[stardist {index}/{len(db_paths)}] {slide}", flush=True)
            try:
                summary = backfill_stardist_database(configs[slide], db_path, args)
                print(
                    f"[stardist done] {slide} updated={summary['updated']} "
                    f"skipped={summary['skipped']} failed={summary['failed']}",
                    flush=True,
                )
            except Exception as exc:
                append_jsonl(
                    args.out_root / "errors_stardist.jsonl",
                    {
                        "stage": "stardist",
                        "slide": slide,
                        "database_path": str(db_path),
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    },
                )
                print(f"[error] stardist slide={slide}: {type(exc).__name__}: {exc}", flush=True)
                if args.fail_fast:
                    raise
                continue
        print(f"stardist stage done for {len(db_paths)} database(s)")
        return 0

    if args.stage in {"all", "agent"} and not args.skip_agent:
        for index, (key, group_rows) in enumerate(groups.items(), 1):
            slide = group_rows[0]["Slide"]
            if slide not in configs or slide not in db_paths:
                continue
            print(f"[agent-run {index}/{len(groups)}]", flush=True)
            try:
                run_agent_for_key(key, group_rows, configs[slide], db_paths[slide], run_index, args)
            except Exception as exc:
                append_jsonl(
                    args.out_root / "errors_agent.jsonl",
                    {
                        "stage": "agent",
                        "run_key": key,
                        "slide": slide,
                        "row_ids": [row["ID"] for row in group_rows],
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    },
                )
                print(f"[error] agent run_key={key}: {type(exc).__name__}: {exc}", flush=True)
                if args.fail_fast:
                    raise
                continue

    if args.stage == "agent":
        print(f"agent stage done for shard; run_index={run_index_path}")
        return 0

    if args.skip_judge:
        save_json(run_index_path, run_index)
        print(f"wrote {run_index_path}")
        return 0

    if args.stage != "judge":
        run_index = load_run_index(run_index_path)

    pred_path = args.out_root / "predictions.csv"
    existing, done_ids = load_existing_predictions(pred_path)
    append = bool(existing and not args.rerun_judge)
    if args.rerun_judge:
        existing, done_ids = [], set()

    # In question mode the Lung Agent is explicitly instructed to return one
    # option label, so direct parsing is the historical 1208 evaluation
    # protocol and the default.  A second evidence-only LLM pass is retained
    # solely as an explicit ablation; it must never silently replace the
    # agent's own close-VQA answer.
    judge_client = build_judge_client(args) if args.prediction_source == "evidence-judge" else None

    fieldnames = [
        "public_vqa_id",
        "ID",
        "Slide",
        "Tumor",
        "Broad",
        "Narrow",
        "focus",
        "gold",
        "pred",
        "raw",
        "correct",
        "skip_reason",
        "confidence",
        "score_A",
        "score_B",
        "score_C",
        "score_D",
        "evidence_path",
        "trace_path",
    ]
    writer = write_prediction_header(pred_path, fieldnames, append=append)
    preds: list[dict[str, Any]] = list(existing)

    try:
        for i, row in enumerate(rows, 1):
            if prediction_uid(row) in done_ids:
                continue
            key = run_key(row, args.agent_query_mode)
            item = run_index.get(key)
            if not item:
                raw = "MISSING_AGENT_RUN"
                pred = None
                confidence = ""
            else:
                answer_path = item.get("answer_path", "")
                evidence_path = item.get("evidence_path", "")
                if not Path(answer_path).is_file() or not Path(evidence_path).is_file():
                    raw = "MISSING_AGENT_ANSWER"
                    pred = None
                    confidence = ""
                elif args.prediction_source == "agent":
                    raw = agent_answer_text(answer_path)
                    pred = parse_letter(raw, valid_letters(row))
                    confidence = ""
                else:
                    evidence = compact_agent_evidence(answer_path, evidence_path)
                    raw = call_judge(judge_client, row, evidence, args)
                    pred = parse_letter(raw, valid_letters(row))
                    confidence = parse_confidence(raw)
            correct = int(pred == row["Answer"]) if pred else 0
            out_row = {
                "public_vqa_id": prediction_uid(row),
                "ID": row["ID"],
                "Slide": row["Slide"],
                "Tumor": row.get("Tumor", ""),
                "Broad": row.get("Broad Category", ""),
                "Narrow": row.get("Narrow Category", ""),
                "focus": row.get("focus", ""),
                "gold": row["Answer"],
                "pred": pred or "",
                "raw": str(raw)[:2000],
                "correct": correct,
                "skip_reason": skip_reason(raw, pred),
                "confidence": confidence,
                "score_A": "",
                "score_B": "",
                "score_C": "",
                "score_D": "",
                "evidence_path": (item or {}).get("evidence_path", ""),
                "trace_path": (item or {}).get("answer_path", ""),
            }
            writer.writerow(out_row)
            getattr(writer, "_benchmark_handle").flush()  # type: ignore[attr-defined]
            preds.append(out_row)
            if i == 1 or i == len(rows) or i % 20 == 0:
                print(f"[judge {i}/{len(rows)}] ID={row['ID']} pred={pred or '-'} gold={row['Answer']}", flush=True)
    finally:
        close_writer(writer)

    report = write_report(preds, args.out_root, args)
    print(
        "=== lung_agent_v2 "
        f"acc={report['overall_acc']:.3f} "
        f"macro-F1={report['macro_f1']:.3f} "
        f"bal-acc={report['balanced_acc']:.3f} "
        f"coverage={report['coverage']:.3f} ===",
        flush=True,
    )
    print(f"wrote {pred_path} and {args.out_root / 'report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
