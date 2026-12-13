"""CLI for the v2 WSI agent framework."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from lung_wsi_agent_v2.config import AppConfig, Stage2Config, load_config
from lung_wsi_agent_v2.schemas import WSIStaticDatabase
from lung_wsi_agent_v2.stage1.builder import Stage1DatabaseBuilder
from lung_wsi_agent_v2.stage2.agent import AgenticSearchRunner, LLMGuidedPlanner, RuleBasedPlanner


def validate_slide_input(config: AppConfig) -> None:
    """Reject unavailable real slides before the reader can use its mock fallback."""
    if config.mock_mode:
        print("Mock mode: synthetic data; no WSI, checkpoint, or API key is needed.")
        return
    if config.runtime.wsi_backend != "openslide_tiler":
        raise ValueError("Real runs require runtime.wsi_backend: openslide_tiler")
    slide_path = Path(config.wsi_path).expanduser()
    if not slide_path.is_file():
        raise FileNotFoundError(f"WSI is missing: {slide_path}")
    try:
        import openslide
    except (ImportError, OSError) as exc:
        raise RuntimeError("Real runs require OpenSlide and openslide-python; see models/README.md") from exc
    with openslide.OpenSlide(str(slide_path)) as slide:
        if min(slide.dimensions) <= 0:
            raise ValueError(f"WSI has invalid dimensions: {slide_path}")
    config.wsi_path = str(slide_path.resolve())


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""
    parser = argparse.ArgumentParser(description="CAPE: build a WSI database and answer questions with evidence.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_db = subparsers.add_parser("build-db", help="Build the Stage 1 static WSI database.")
    build_db.add_argument("--config", default="configs/default.yaml", help="Path to YAML config.")
    build_db.add_argument("--wsi", default=None, help="Override the slide path in the config.")
    build_db.add_argument("--case-id", default=None, help="Override the case/output folder ID.")
    build_db.add_argument("--slide-id", default=None, help="Override the slide ID.")
    build_db.add_argument("--output-dir", default=None, help="Override the output root.")

    ask = subparsers.add_parser("ask", help="Run a Stage 2 query over an existing database.")
    ask.add_argument("--database", required=True, help="Path to static database.json.")
    ask.add_argument(
        "--config",
        default=None,
        help="Optional original YAML config; required for query-time global visual browsing.",
    )
    ask.add_argument("--query", required=True, help="User query.")
    ask.add_argument("--out", default=None, help="Output directory for agent_runs.")
    ask.add_argument("--query-mode", choices=["question", "open", "focus"], default="")
    ask.add_argument("--top-k-regions", type=int, default=None)
    ask.add_argument("--inspection-units-per-region", type=int, default=None)
    ask.add_argument("--max-agent-steps", type=int, default=None)
    ask.add_argument("--max-diagnostic-passes", type=int, default=None)
    ask.add_argument("--max-steps-per-pass", type=int, default=None)
    ask.add_argument("--optional-vlm-on-inspect", action=argparse.BooleanOptionalAction, default=None)
    ask.add_argument("--planner-mode", choices=["rule_only", "llm_guided"], default=None)
    ask.add_argument("--planner-model", default=None)
    ask.add_argument("--planner-base-url", default=None)
    ask.add_argument("--planner-api-key", default=None)
    ask.add_argument("--planner-temperature", type=float, default=None)
    ask.add_argument("--planner-timeout", type=int, default=None)

    demo = subparsers.add_parser("run-demo", help="Build Stage 1 then run one Stage 2 query.")
    demo.add_argument("--config", default="configs/default.yaml", help="Path to YAML config.")
    demo.add_argument("--query", default=None, help="Optional query override.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    args = build_arg_parser().parse_args(argv)
    if args.command == "build-db":
        config = load_config(args.config)
        for arg_name, field_name in (("wsi", "wsi_path"), ("case_id", "case_id"),
                                     ("slide_id", "slide_id"), ("output_dir", "output_dir")):
            value = getattr(args, arg_name)
            if value is not None:
                setattr(config, field_name, value)
        validate_slide_input(config)
        path = Stage1DatabaseBuilder.from_config(config).build_to_path(config)
        print(f"Stage 1 database: {path}")
        return 0
    if args.command == "ask":
        database = WSIStaticDatabase.load_json(args.database)
        output_dir = Path(args.out) if args.out else Path(args.database).parent.parent
        config = load_config(args.config) if args.config else None
        # Explicit flags override the YAML; omitted flags inherit its Stage 2 settings.
        stage2 = config.stage2 if config else Stage2Config(max_agent_steps=6, max_diagnostic_passes=2)
        overrides = {
            name: getattr(args, name) for name in (
                "top_k_regions", "inspection_units_per_region", "max_agent_steps",
                "max_diagnostic_passes", "max_steps_per_pass", "optional_vlm_on_inspect",
                "planner_mode", "planner_model", "planner_base_url", "planner_api_key",
                "planner_temperature", "planner_timeout",
            ) if getattr(args, name) is not None
        }
        stage2 = Stage2Config.model_validate({**stage2.model_dump(), **overrides})
        if config:
            config.stage2 = stage2
        fallback = RuleBasedPlanner()
        if config:
            runner = AgenticSearchRunner.from_config(config)
        elif stage2.planner_mode == "llm_guided":
            runner = AgenticSearchRunner(
                planner=LLMGuidedPlanner(
                    model=stage2.planner_model,
                    base_url=stage2.planner_base_url,
                    api_key=stage2.planner_api_key,
                    temperature=stage2.planner_temperature,
                    timeout=stage2.planner_timeout,
                    fallback=fallback,
                ),
                fallback_planner=fallback,
                app_config=config,
            )
        else:
            runner = AgenticSearchRunner()
        result = runner.run(
            database=database,
            query=args.query,
            output_dir=output_dir,
            source_database_path=args.database,
            query_mode=args.query_mode,
            top_k_regions=stage2.top_k_regions,
            inspection_units_per_region=stage2.inspection_units_per_region,
            optional_vlm_on_inspect=stage2.optional_vlm_on_inspect,
            max_agent_steps=stage2.max_agent_steps,
            max_diagnostic_passes=stage2.max_diagnostic_passes,
            max_steps_per_pass=stage2.max_steps_per_pass,
        )
        print(f"Evidence bank: {result.evidence_bank_path}")
        print(f"Answer: {result.answer_path}")
        return 0
    if args.command == "run-demo":
        config = load_config(args.config)
        validate_slide_input(config)
        database_path = Stage1DatabaseBuilder.from_config(config).build_to_path(config)
        database = WSIStaticDatabase.load_json(database_path)
        query = args.query or config.stage2.query
        result = AgenticSearchRunner.from_config(config).run(
            database=database,
            query=query,
            output_dir=config.case_output_dir,
            source_database_path=str(database_path),
            top_k_regions=config.stage2.top_k_regions,
            inspection_units_per_region=config.stage2.inspection_units_per_region,
            optional_vlm_on_inspect=config.stage2.optional_vlm_on_inspect,
            max_agent_steps=config.stage2.max_agent_steps,
            max_diagnostic_passes=config.stage2.max_diagnostic_passes,
            max_steps_per_pass=config.stage2.max_steps_per_pass,
        )
        print(f"Stage 1 database: {database_path}")
        print(f"Evidence bank: {result.evidence_bank_path}")
        print(f"Answer: {result.answer_path}")
        return 0
    raise ValueError(f"unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
