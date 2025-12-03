from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
from sklearn.preprocessing import LabelEncoder


def fit_and_save_label_encoder(labels: Iterable[str], save_path: str | Path) -> LabelEncoder:
    encoder = LabelEncoder()
    encoder.fit(list(labels))
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(save_path, encoder.classes_)
    return encoder


def load_label_encoder(path: str | Path) -> LabelEncoder:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Label encoder file not found at {path}")
    classes = np.load(path, allow_pickle=True)
    encoder = LabelEncoder()
    encoder.classes_ = classes
    return encoder
