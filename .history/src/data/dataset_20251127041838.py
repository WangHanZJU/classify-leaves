from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, Dataset


class LeafDataset(Dataset):
    """Dataset that reads images from CSV definitions."""

    def __init__(
        self,
        frame: pd.DataFrame,
        root_dir: str | Path,
        image_column: str = "image",
        label_column: Optional[str] = None,
        transform=None,
        label_encoder: Optional[LabelEncoder] = None,
    ) -> None:
        self.frame = frame.reset_index(drop=True)
        self.root_dir = Path(root_dir)
        self.image_column = image_column
        self.label_column = label_column
        self.transform = transform
        self.label_encoder = label_encoder
        if (
            self.label_column is not None
            and self.label_column in self.frame
            and label_encoder is not None
        ):
            labels = self.frame[self.label_column].astype(str).tolist()
            self.labels = label_encoder.transform(labels)
        elif self.label_column is not None and self.label_column in self.frame:
            # Assume values already numerical
            self.labels = self.frame[self.label_column].astype(int).tolist()
        else:
            self.labels = None

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, idx: int):
        row = self.frame.iloc[idx]
        image_path = self.root_dir / row[self.image_column]
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Failed to read image: {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.transform is not None:
            transformed = self.transform(image=image)
            image = transformed["image"]

        if not torch.is_tensor(image):
            image = torch.from_numpy(np.transpose(image, (2, 0, 1))).float()

        image = image.contiguous()

        if self.labels is None:
            return image
        label = torch.tensor(self.labels[idx]).long()
        return image, label


def create_dataloader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 4,
    pin_memory: bool = True,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
