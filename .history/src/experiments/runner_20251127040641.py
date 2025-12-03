from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import LabelEncoder

from src.config import ensure_dir, export_run_config, load_config, merge_dicts
from src.data.dataset import LeafDataset, create_dataloader
from src.data.transforms import build_transform
from src.inference.predictor import Predictor
from src.models.backbones import build_backbone
from src.models.leaf_ensemble import LeafEnsemble
from src.training.trainer import Trainer
from src.utils.label_encoder import fit_and_save_label_encoder, load_label_encoder
from src.utils.seed import seed_everything


def resolve_path(base_dir: str | Path, target_path: str | Path) -> Path:
    target = Path(target_path)
    if target.is_absolute():
        return target
    return Path(base_dir) / target


def build_model(model_cfg: Dict, num_classes: int) -> LeafEnsemble:
    modules = {}
    for name, branch_cfg in model_cfg.get("modules", {}).items():
        if not branch_cfg.get("enabled", True):
            continue
        module = build_backbone(branch_cfg.get("timm_name", name), branch_cfg, num_classes)
        modules[name] = module
    fusion = model_cfg.get("fusion", "mean")
    return LeafEnsemble(modules, fusion=fusion)


def format_lr_suffix(value: float | int | str) -> str:
    try:
        as_float = float(value)
        return f"lr_{as_float:.0e}"
    except (TypeError, ValueError):
        safe = str(value).replace(".", "_").replace("-", "m")
        return f"lr_{safe}"


def build_optimizer(model: nn.Module, optim_cfg: Dict) -> torch.optim.Optimizer:
    name = optim_cfg.get("name", "adam").lower()
    lr = optim_cfg.get("lr", 1e-3)
    weight_decay = optim_cfg.get("weight_decay", 0.0)
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        momentum = optim_cfg.get("momentum", 0.9)
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay, nesterov=True)
    raise ValueError(f"Unsupported optimizer: {name}")


def build_scheduler(optimizer: torch.optim.Optimizer, sched_cfg: Dict | None):
    if not sched_cfg:
        return None
    name = sched_cfg.get("name", "exponential").lower()
    if name == "exponential":
        gamma = sched_cfg.get("gamma", 0.95)
        return torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=gamma)
    if name == "cosine":
        t0 = sched_cfg.get("t0", 10)
        t_mult = sched_cfg.get("t_mult", 2)
        return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=t0, T_mult=t_mult)
    raise ValueError(f"Unsupported scheduler: {name}")


def build_dataset(
    frame: pd.DataFrame,
    data_cfg: Dict,
    data_root: Path,
    transform,
    label_encoder: Optional[LabelEncoder],
) -> LeafDataset:
    return LeafDataset(
        frame=frame,
        root_dir=data_root,
        image_column=data_cfg.get("image_column", "image"),
        label_column=data_cfg.get("label_column", "label"),
        transform=transform,
        label_encoder=label_encoder,
    )


def run_experiment(config_path: str | Path, overrides: Dict | None = None) -> None:
    cfg = load_config(config_path)
    if overrides:
        cfg = merge_dicts(cfg, overrides)
    exp_cfg = cfg.get("experiment", {})
    config_dir = Path(cfg.get("_config_dir", Path(config_path).parent))
    project_root = Path(exp_cfg.get("project_root", config_dir.parent))
    seed = seed_everything(exp_cfg.get("seed"))
    print(f"Using seed {seed}")

    default_run = project_root / "runs" / exp_cfg.get("name", "default")
    if exp_cfg.get("run_dir"):
        run_dir = ensure_dir(resolve_path(project_root, exp_cfg["run_dir"]))
    else:
        run_dir = ensure_dir(default_run)
    export_run_config(cfg, run_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_cfg = cfg["data"]
    data_root = resolve_path(project_root, data_cfg.get("root", "."))
    label_encoder_path = resolve_path(project_root, data_cfg.get("label_encoder_path", "label_encoder.npy"))

    task = exp_cfg.get("task", "train")

    train_csv = resolve_path(data_root, data_cfg["train_csv"])
    train_df = pd.read_csv(train_csv)
    val_df: Optional[pd.DataFrame] = None
    if data_cfg.get("val_csv"):
        val_df = pd.read_csv(resolve_path(data_root, data_cfg["val_csv"]))

    if task in ("train", "train_infer"):
        label_encoder = fit_and_save_label_encoder(
            train_df[data_cfg.get("label_column", "label")],
            label_encoder_path,
        )
    else:
        label_encoder = load_label_encoder(label_encoder_path)

    transforms_cfg = cfg.get("transforms", {})
    train_transform = build_transform(transforms_cfg.get("train", {}))
    val_transform = build_transform(transforms_cfg.get("val", transforms_cfg.get("test", {})))

    train_dataset = build_dataset(train_df, data_cfg, data_root, train_transform, label_encoder)
    val_dataset = build_dataset(val_df, data_cfg, data_root, val_transform, label_encoder) if val_df is not None else None

    batch_cfg = data_cfg.get("batch_size", {"train": 64, "eval": 64})
    if isinstance(batch_cfg, int):
        train_batch = eval_batch = batch_cfg
    else:
        train_batch = batch_cfg.get("train", 64)
        eval_batch = batch_cfg.get("eval", train_batch)

    train_loader = create_dataloader(
        train_dataset,
        batch_size=train_batch,
        shuffle=True,
        num_workers=data_cfg.get("num_workers", 8),
    )
    val_loader = None
    if val_dataset is not None:
        val_loader = create_dataloader(
            val_dataset,
            batch_size=eval_batch,
            shuffle=False,
            num_workers=data_cfg.get("num_workers", 8),
        )

    num_classes = data_cfg.get("num_classes") or len(label_encoder.classes_)
    model = build_model(cfg["model"], num_classes=num_classes)
    if exp_cfg.get("use_data_parallel", True) and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    model = model.to(device)

    optim_block = cfg.get("optimization", {})
    optim_cfg = optim_block.get("optimizer", {})
    lr_setting = optim_cfg.get("lr", 1e-3)
    if isinstance(lr_setting, (list, tuple)):
        lr_list = [float(value) for value in lr_setting]
    else:
        lr_list = [float(lr_setting)]

    inference_needed = task in ("infer", "train_infer")
    test_loader = None
    test_df = None
    if inference_needed:
        test_path_cfg = data_cfg.get("test_csv") or data_cfg.get("val_csv")
        if test_path_cfg is None:
            raise ValueError("'test_csv' must be provided for inference when no validation CSV is configured.")
        test_csv = resolve_path(data_root, test_path_cfg)
        test_df = pd.read_csv(test_csv)
        test_transform = build_transform(cfg.get("transforms", {}).get("test", cfg.get("transforms", {}).get("val", {})))
        test_dataset = LeafDataset(
            frame=test_df,
            root_dir=data_root,
            image_column=data_cfg.get("image_column", "image"),
            transform=test_transform,
        )
        test_loader = create_dataloader(
            test_dataset,
            batch_size=eval_batch,
            shuffle=False,
            num_workers=data_cfg.get("num_workers", 8),
        )

    for lr_value in lr_list:
        lr_suffix = format_lr_suffix(lr_value)
        current_run_dir = ensure_dir(run_dir / lr_suffix)
        print(f"\n==== Training with lr={lr_value} (outputs -> {current_run_dir}) ====")

        model = build_model(cfg["model"], num_classes=num_classes)
        if exp_cfg.get("use_data_parallel", True) and torch.cuda.device_count() > 1:
            model = nn.DataParallel(model)
        model = model.to(device)

        effective_optim_cfg = dict(optim_cfg)
        effective_optim_cfg["lr"] = lr_value
        optimizer = build_optimizer(model, effective_optim_cfg)
        scheduler = build_scheduler(optimizer, optim_block.get("scheduler"))
        criterion = nn.CrossEntropyLoss()

        trainer = Trainer(
            model=model,
            optimizer=optimizer,
            criterion=criterion,
            scheduler=scheduler,
            device=device,
            config=optim_block,
            output_dir=current_run_dir / "checkpoints",
        )

        checkpoint_path = None
        if task in ("train", "train_infer"):
            trainer.fit(train_loader, val_loader)
            checkpoint_path = trainer.checkpoint_path

        if inference_needed:
            inference_cfg = cfg.get("inference", {})
            checkpoint_override = inference_cfg.get("checkpoint")
            selected_checkpoint = (
                resolve_path(project_root, checkpoint_override)
                if checkpoint_override
                else checkpoint_path
            )
            if selected_checkpoint is None:
                raise ValueError("No checkpoint available for inference. Train first or set inference.checkpoint.")
            predictor_model = build_model(cfg["model"], num_classes=num_classes)
            predictor = Predictor(predictor_model, selected_checkpoint, device)
            assert test_loader is not None and test_df is not None
            predictions = predictor.predict(test_loader, label_encoder)
            submission = test_df.copy()
            submission[data_cfg.get("label_column", "label")] = predictions
            submission_name = inference_cfg.get("submission_name", f"predictions_{lr_suffix}.csv")
            output_csv = resolve_path(current_run_dir, submission_name)
            submission.to_csv(output_csv, index=False)
            print(f"Saved predictions to {output_csv}")
