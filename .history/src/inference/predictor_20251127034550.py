from __future__ import annotations

from pathlib import Path
from typing import List, Sequence

import numpy as np
import torch
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader


class Predictor:
    def __init__(self, model: torch.nn.Module, checkpoint_path: str | Path, device: torch.device) -> None:
        self.model = model
        self.device = device
        self.checkpoint_path = Path(checkpoint_path)
        self._load_weights()

    def _load_weights(self) -> None:
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {self.checkpoint_path}")
        state_dict = torch.load(self.checkpoint_path, map_location=self.device)
        missing, unexpected = self.model.load_state_dict(state_dict, strict=False)
        if missing or unexpected:
            print(f"Warning: checkpoint missing={missing}, unexpected={unexpected}")
        self.model.to(self.device)
        self.model.eval()

    def predict(self, dataloader: DataLoader, label_encoder: LabelEncoder | None = None) -> List[str] | List[int]:
        predictions: List[int] = []
        self.model.eval()
        with torch.no_grad():
            for batch in dataloader:
                inputs = batch[0] if isinstance(batch, (tuple, list)) else batch
                inputs = inputs.to(self.device, non_blocking=True)
                outputs = self.model(inputs)
                logits = outputs if not isinstance(outputs, tuple) else outputs[0]
                preds = torch.argmax(logits, dim=1)
                predictions.extend(preds.cpu().tolist())
        if label_encoder is None:
            return predictions
        np_preds = np.array(predictions)
        decoded = label_encoder.inverse_transform(np_preds)
        return decoded.tolist()
