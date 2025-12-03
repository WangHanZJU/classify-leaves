"""Training pipeline orchestrator."""
from __future__ import annotations

import gc
import os
import random
from copy import deepcopy
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .data import LeafDataset, build_transforms
from .inference import InferenceRunner
from .models import LeafClassifier


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class Trainer:
    def __init__(self, cfg: Dict[str, Any]) -> None:
        self.cfg = cfg
        self.training_cfg = cfg.get("training", {})
        self.augmentation_cfg = cfg.get("augmentation", {})
        self.paths = cfg.get("paths", {})
        self.seed = self.training_cfg.get("seed", 42)
        set_seed(self.seed)

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() and self.training_cfg.get("use_cuda", True) else "cpu"
        )
        requested_amp = self.training_cfg.get("use_amp", True) and self.device.type == "cuda"
        self.use_amp = requested_amp
        if self.use_amp:
            major, minor = torch.cuda.get_device_capability()
            if major < 7:
                print(
                    f"[Trainer] AMP disabled: GPU compute capability {major}.{minor} is unstable with autocast; "
                    "set training.use_amp=false if you want to silence this warning."
                )
                self.use_amp = False
        self.use_data_parallel = self.training_cfg.get("use_data_parallel", False) and torch.cuda.device_count() > 1

        self.image_root = self.paths.get("image_root", os.path.dirname(self.paths.get("train_csv", ".")))
        self.model_dir = self.paths.get("model_dir", os.path.join(os.getcwd(), "models"))
        self.submission_dir = self.paths.get("submission_dir", os.path.join(os.getcwd(), "submissions"))
        os.makedirs(self.model_dir, exist_ok=True)
        os.makedirs(self.submission_dir, exist_ok=True)

        if "train_csv" not in self.paths or "test_csv" not in self.paths:
            raise KeyError("paths.train_csv and paths.test_csv must be specified in the config")

        self.train_df = pd.read_csv(self.paths["train_csv"])

        label_col = self.training_cfg.get("label_column", "label")
        self.label_encoder = LabelEncoder()
        self.train_df[label_col] = self.label_encoder.fit_transform(self.train_df[label_col])
        encoder_path = self.paths.get("label_encoder", os.path.join(self.model_dir, "label_encoder.npy"))
        np.save(encoder_path, self.label_encoder.classes_)
        self.num_classes = len(self.label_encoder.classes_)
        self.label_col = label_col

        self.n_splits = self.training_cfg.get("n_splits", 5)
        self.num_repeats = self.training_cfg.get("num_repeats", 1)
        self.batch_size = self.training_cfg.get("batch_size", 64)
        self.num_workers = self.training_cfg.get("num_workers", 4)
        self.pin_memory = self.training_cfg.get("pin_memory", True)
        self.kfold = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.seed)

    def run(self) -> None:
        learning_rates = self.training_cfg.get("learning_rates", [self.training_cfg.get("learning_rate", 1e-3)])
        for lr in learning_rates:
            best_acc, best_state = self._train_for_learning_rate(float(lr))
            ckpt_path = os.path.join(self.model_dir, f"best_lr{lr}.pth")
            torch.save(best_state, ckpt_path)
            print(f"[LR {lr}] best val acc: {best_acc:.4f} -> {ckpt_path}")
            if self.cfg.get("inference", {}).get("generate_submission", True):
                runner = InferenceRunner(self.cfg)
                runner.run_from_checkpoint(ckpt_path, suffix=f"lr{lr}")

    def _train_for_learning_rate(self, lr: float) -> Tuple[float, Dict[str, torch.Tensor]]:
        best_acc_lr = 0.0
        best_state = None
        for fold, (train_idx, val_idx) in enumerate(self.kfold.split(self.train_df, self.train_df[self.label_col])):
            train_frame = self.train_df.iloc[train_idx].reset_index(drop=True)
            val_frame = self.train_df.iloc[val_idx].reset_index(drop=True)
            train_loader = self._build_dataloader(train_frame, is_train=True)
            val_loader = self._build_dataloader(val_frame, is_train=False)
            for repeat in range(self.num_repeats):
                print(f"Training LR {lr} | fold {fold + 1}/{self.n_splits} | repeat {repeat + 1}/{self.num_repeats}")
                fold_acc, fold_state = self._train_single_model(lr, train_loader, val_loader)
                if fold_acc > best_acc_lr:
                    best_acc_lr = fold_acc
                    best_state = fold_state
                self._cleanup()
        if best_state is None:
            raise RuntimeError("Training did not produce any model state.")
        return best_acc_lr, best_state

    def _build_dataloader(self, frame: pd.DataFrame, is_train: bool) -> DataLoader:
        transforms = build_transforms(self.augmentation_cfg, is_train=is_train)
        dataset = LeafDataset(
            frame,
            image_root=self.image_root,
            transform=transforms,
            is_test=False,
            image_col=self.training_cfg.get("image_column", "image"),
            label_col=self.label_col,
        )
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=is_train,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
        )

    def _build_model(self) -> LeafClassifier:
        model_cfg = self.cfg.get("model", {})
        model = LeafClassifier(self.num_classes, model_cfg)
        model = model.to(self.device)
        if self.use_data_parallel:
            model = nn.DataParallel(model)
        return model

    def _train_single_model(
        self,
        lr: float,
        train_loader: DataLoader,
        val_loader: DataLoader,
    ) -> Tuple[float, Dict[str, torch.Tensor]]:
        model = self._build_model()
        criterion = nn.CrossEntropyLoss(label_smoothing=self.training_cfg.get("label_smoothing", 0.0))
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=self.training_cfg.get("weight_decay", 1e-4)
        )
        scheduler_cfg = self.training_cfg.get("scheduler", {"type": "cosine"})
        scheduler = self._build_scheduler(optimizer, scheduler_cfg)
        use_amp = self.use_amp
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

        epochs = self.training_cfg.get("epochs", 10)
        best_acc = 0.0
        best_state = None
        for epoch in range(epochs):
            train_loss, train_acc = self._run_epoch(model, train_loader, criterion, optimizer, scaler, use_amp)
            val_acc = self._evaluate(model, val_loader)
            scheduler.step()
            print(
                f"Epoch {epoch + 1}/{epochs} | loss {train_loss:.4f} | train acc {train_acc:.4f} | val acc {val_acc:.4f}"
            )
            if val_acc > best_acc:
                best_acc = val_acc
                best_state = self._get_model_state(model)
        if best_state is None:
            best_state = self._get_model_state(model)
        del model, optimizer, scheduler, criterion
        return best_acc, best_state

    def _run_epoch(
        self,
        model: torch.nn.Module,
        loader: DataLoader,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        scaler: torch.cuda.amp.GradScaler,
        use_amp: bool,
    ) -> Tuple[float, float]:
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for inputs, labels in tqdm(loader, leave=False):
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                combined, branch_outputs = model(inputs, return_all=True)
                loss = self._compute_branch_loss(branch_outputs, labels, criterion)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            running_loss += loss.item() * inputs.size(0)
            preds = combined.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
        epoch_loss = running_loss / max(total, 1)
        epoch_acc = correct / max(total, 1)
        return epoch_loss, epoch_acc

    def _evaluate(self, model: torch.nn.Module, loader: DataLoader) -> float:
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, labels in loader:
                inputs = inputs.to(self.device)
                labels = labels.to(self.device)
                outputs = model(inputs)
                preds = outputs.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        return correct / max(total, 1)

    def _compute_branch_loss(
        self,
        branch_outputs: Dict[str, torch.Tensor],
        labels: torch.Tensor,
        criterion: nn.Module,
    ) -> torch.Tensor:
        losses = [criterion(output, labels) for output in branch_outputs.values()]
        reduction = self.training_cfg.get("branch_loss_reduction", "sum")
        if reduction == "mean":
            return torch.stack(losses).mean()
        return torch.stack(losses).sum()

    def _get_model_state(self, model: torch.nn.Module) -> Dict[str, torch.Tensor]:
        if isinstance(model, nn.DataParallel):
            return deepcopy(model.module.state_dict())
        return deepcopy(model.state_dict())

    def _build_scheduler(self, optimizer: torch.optim.Optimizer, sched_cfg: Dict[str, Any]):
        sched_type = sched_cfg.get("type", "cosine").lower()
        if sched_type == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=sched_cfg.get("T_max", self.training_cfg.get("epochs", 10))
            )
        if sched_type == "step":
            return torch.optim.lr_scheduler.StepLR(
                optimizer,
                step_size=sched_cfg.get("step_size", 5),
                gamma=sched_cfg.get("gamma", 0.1),
            )
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)

    def _cleanup(self) -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()


def run_training(cfg: Dict[str, Any]) -> None:
    trainer = Trainer(cfg)
    trainer.run()
