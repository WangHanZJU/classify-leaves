from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict

from src.config import merge_dicts
from src.experiments.runner import run_experiment


PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def parse_cli_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Leaf classification experiment runner")
    parser.add_argument("--config", "-c", type=str, default="egs/base.yaml", help="Path to the YAML experiment config")
    parser.add_argument(
        "--task",
        "-t",
        type=str,
        choices=["train", "infer", "train_infer"],
        help="Override experiment.task if provided",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Override config keys via key=value (dot-notation supported, repeatable)",
    )
    return parser.parse_args()


def infer_value(raw: str) -> Any:
    lowered = raw.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    try:
        if "." in raw:
            return float(raw)
        return int(raw)
    except ValueError:
        return raw


def build_override_dict(pairs: list[str]) -> Dict[str, Any]:
    overrides: Dict[str, Any] = {}
    for item in pairs:
        if "=" not in item:
            raise ValueError(f"Invalid override '{item}'. Expected format key=value.")
        key, value = item.split("=", 1)
        target = overrides
        parts = key.split(".")
        for part in parts[:-1]:
            target = target.setdefault(part, {})  # type: ignore[assignment]
        target[parts[-1]] = infer_value(value)
    return overrides


def main() -> None:
    args = parse_cli_args()
    overrides: Dict[str, Any] = {}
    if args.task:
        overrides = merge_dicts(overrides, {"experiment": {"task": args.task}})
    if args.override:
        overrides = merge_dicts(overrides, build_override_dict(args.override))
    final_overrides = overrides or None
    run_experiment(args.config, overrides=final_overrides)


if __name__ == "__main__":
    main()