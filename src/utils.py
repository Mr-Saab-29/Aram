"""Utility helpers for configuration, JSON, and filesystem paths."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file relative to the project root unless absolute."""

    file_path = Path(path)
    if not file_path.is_absolute():
        file_path = PROJECT_ROOT / file_path
    with file_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def ensure_outputs_dir() -> Path:
    """Create and return the outputs directory."""

    output_dir = PROJECT_ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)
    return output_dir


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract the first JSON object from a model response."""

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError("No JSON object found in response.")
    return json.loads(match.group(0))


def clamp(value: float, lower: float, upper: float) -> float:
    """Clamp a numeric value to an inclusive range."""

    return max(lower, min(upper, value))

