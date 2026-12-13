"""Small IO helpers for v2."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from pydantic import BaseModel


def ensure_dir(path: str | Path) -> Path:
    """Create and return a directory path."""
    output_path = Path(path)
    output_path.mkdir(parents=True, exist_ok=True)
    return output_path


def write_model_json(model: BaseModel, path: str | Path) -> Path:
    """Write a Pydantic model as pretty JSON."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(model.model_dump_json(indent=2), encoding="utf-8")
    return output_path


def write_json(payload: Any, path: str | Path) -> Path:
    """Write a plain JSON payload."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return output_path


def write_jsonl(models: Iterable[BaseModel], path: str | Path) -> Path:
    """Write models to JSONL."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for model in models:
            handle.write(json.dumps(model.model_dump(mode="json"), ensure_ascii=True) + "\n")
    return output_path
