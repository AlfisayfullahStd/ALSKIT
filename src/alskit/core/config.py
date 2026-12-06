"""Lightweight JSON/YAML configuration loading utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping


def merge_dict(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge two dictionaries without mutating inputs."""
    result: dict[str, Any] = dict(base)
    for key, val in override.items():
        if isinstance(val, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = merge_dict(result[key], val)
        else:
            result[key] = val
    return result


def load_config(source: str | Path | Mapping[str, Any]) -> dict[str, Any]:
    """Load configuration from a dict, JSON file, or YAML file (if PyYAML is installed)."""
    if isinstance(source, Mapping):
        return dict(source)

    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    text = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()
    if suffix == ".json":
        data = json.loads(text)
    elif suffix in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore
        except ImportError as exc:
            raise ImportError(
                f"PyYAML is required to load '{path.name}'. Install with: pip install pyyaml"
            ) from exc
        data = yaml.safe_load(text) or {}
    else:
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            import yaml  # type: ignore

            data = yaml.safe_load(text) or {}

    if not isinstance(data, dict):
        raise ValueError(f"Configuration root in '{path}' must be a mapping/object.")
    return data
