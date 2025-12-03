from __future__ import annotations

from typing import Any, Dict, List

import albumentations as A
from albumentations.pytorch import ToTensorV2


def build_transform(config: Dict[str, Any] | None) -> A.Compose:
    """Build an albumentations transform pipeline from config."""
    if config is None:
        config = {}
    steps: List[A.BasicTransform] = []
    if config.get("resize"):
        height, width = config["resize"]
        steps.append(A.Resize(height=height, width=width))
    if config.get("horizontal_flip"):
        steps.append(A.HorizontalFlip(p=float(config["horizontal_flip"])))
    if config.get("vertical_flip"):
        steps.append(A.VerticalFlip(p=float(config["vertical_flip"])))
    if config.get("rotate"):
        rotate_cfg = config["rotate"]
        if isinstance(rotate_cfg, dict):
            steps.append(
                A.Rotate(
                    limit=float(rotate_cfg.get("limit", 0.0)),
                    p=float(rotate_cfg.get("p", 0.5)),
                )
            )
        else:
            steps.append(A.Rotate(limit=float(rotate_cfg), p=float(config.get("rotate_p", 0.5))))
    if config.get("random_brightness_contrast"):
        params = config["random_brightness_contrast"]
        if isinstance(params, dict):
            steps.append(A.RandomBrightnessContrast(**params))
        else:
            steps.append(A.RandomBrightnessContrast())
    if config.get("shift_scale_rotate"):
        ssr_cfg = config["shift_scale_rotate"]
        steps.append(
            A.ShiftScaleRotate(
                shift_limit=float(ssr_cfg.get("shift_limit", 0.0)),
                scale_limit=float(ssr_cfg.get("scale_limit", 0.0)),
                rotate_limit=float(ssr_cfg.get("rotate_limit", 0.0)),
                p=float(ssr_cfg.get("p", 0.5)),
            )
        )
    if config.get("normalize"):
        norm_cfg = config["normalize"]
        steps.append(
            A.Normalize(
                mean=norm_cfg.get("mean", [0.485, 0.456, 0.406]),
                std=norm_cfg.get("std", [0.229, 0.224, 0.225]),
            )
        )
    if config.get("to_tensor", True):
        steps.append(ToTensorV2())
    return A.Compose(steps)
