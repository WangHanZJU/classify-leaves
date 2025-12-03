from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm


class Trainer:
    """Utility class that owns the training loop."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        scheduler: Optional[Any],
        device: torch.device,
        config: Dict,
        output_dir: str | Path,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.scheduler = scheduler
        self.device = device
        self.config = config
        self.num_epochs = config.get("epochs", 30)
        self.early_stopping = config.get("early_stopping", {"patience": 5, "min_delta": 0.0})
        self.branch_loss_weight = config.get("branch_loss_weight", 1.0)
        self.log_interval = config.get("log_interval", 50)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.best_acc = 0.0
        self.best_epoch = -1
        self.checkpoint_path = self.output_dir / "best_model.pth"

    def fit(self, train_loader: DataLoader, val_loader: Optional[DataLoader] = None) -> None:
        patience = self.early_stopping.get("patience", 5)
        min_delta = self.early_stopping.get("min_delta", 0.0)
        epochs_no_improve = 0
                self.run_dir = Path(output_dir).parent
                self.output_dir = Path(output_dir)
        for epoch in range(1, self.num_epochs + 1):
                self.log_to_file = config.get("log_to_file", True)
                self.log_path = None
                if self.log_to_file:
                    logs_dir = self.run_dir / "logs"
                    logs_dir.mkdir(parents=True, exist_ok=True)
                    self.log_path = logs_dir / "train.log"
            start = time.time()
            train_loss, train_acc = self._run_epoch(train_loader, train=True)
            if val_loader is not None:
                val_loss, val_acc = self._run_epoch(val_loader, train=False)
            else:
                val_loss, val_acc = train_loss, train_acc

            duration = time.time() - start
            self._log(
                f"Epoch {epoch}/{self.num_epochs} | Train Loss {train_loss:.4f} Acc {train_acc:.4f} | "
                f"Val Loss {val_loss:.4f} Acc {val_acc:.4f} | Time {duration:.1f}s"
            )

            if val_acc >= self.best_acc + min_delta:
                self.best_acc = val_acc
                self.best_epoch = epoch
                epochs_no_improve = 0
                self._save_checkpoint()
            else:
                epochs_no_improve += 1

            if self.scheduler is not None:
                self.scheduler.step()

            if epochs_no_improve >= patience:
                self._log("Early stopping triggered.")
                break

            self._log(f"Best val acc: {self.best_acc:.4f} at epoch {self.best_epoch}")

    def _run_epoch(self, loader: DataLoader, train: bool) -> tuple[float, float]:
        if train:
            self.model.train()
        else:
            self.model.eval()

        total_loss = 0.0
        correct = 0
        total_samples = 0

        iterator = tqdm(loader, desc="Train" if train else "Eval", leave=False)
        for batch_idx, batch in enumerate(iterator, start=1):
            inputs = batch[0].to(self.device, non_blocking=True)
            labels = batch[1].to(self.device, non_blocking=True)

            if train:
                self.optimizer.zero_grad()

            with torch.set_grad_enabled(train):
                outputs, branch_outputs = self.model(inputs, return_branches=True)
                loss = self.criterion(outputs, labels)
                if self.branch_loss_weight > 0 and branch_outputs is not None:
                    num_branches = branch_outputs.size(1)
                    for idx in range(num_branches):
                        branch_logits = branch_outputs[:, idx, :]
                        loss += self.branch_loss_weight * self.criterion(branch_logits, labels)

                if train:
                    loss.backward()
                    self.optimizer.step()

            total_loss += loss.item() * labels.size(0)
            preds = torch.argmax(outputs, dim=1)
            correct += torch.sum(preds == labels).item()
            total_samples += labels.size(0)

            if train:
                iterator.set_postfix(
                    loss=total_loss / max(total_samples, 1),
                    acc=correct / max(total_samples, 1),
                )

        avg_loss = total_loss / max(total_samples, 1)
        accuracy = correct / max(total_samples, 1)
        return avg_loss, accuracy

    def _save_checkpoint(self) -> None:
        state = self.model.module.state_dict() if hasattr(self.model, "module") else self.model.state_dict()
        torch.save(state, self.checkpoint_path)
        self._log(f"Saved checkpoint to {self.checkpoint_path}")

    def _log(self, message: str) -> None:
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        formatted = f"[{timestamp}] {message}"
        print(formatted)
        if self.log_path is not None:
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(formatted + "\n")
