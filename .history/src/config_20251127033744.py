from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


def load_config(config_path: str | Path) -> Dict[str, Any]:
    """Load a YAML configuration file."""
    path = Path(config_path).expanduser().resolve()
    with path.open("r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Config file {path} must contain a dictionary at the root level.")
    loaded["_config_path"] = str(path)
    loaded["_config_dir"] = str(path.parent)
    return loaded


def save_config(config: Dict[str, Any], output_path: str | Path) -> None:
    path = Path(output_path).expanduser().resolve()
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, allow_unicode=False, sort_keys=False)


def merge_dicts(base: Dict[str, Any], overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Deep-merge two dictionaries."""
    if overrides is None:
        return copy.deepcopy(base)
    result = copy.deepcopy(base)
    for key, value in overrides.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = merge_dicts(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def export_run_config(config: Dict[str, Any], run_dir: str | Path) -> None:
    run_path = ensure_dir(run_dir)
    save_config(config, run_path / "config.resolved.yaml")
    with (run_path / "config.resolved.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
