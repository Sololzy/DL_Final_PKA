"""Dataset loading and standardization for Phenikaa lamp crops (ON=1, OFF=0)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
CLASS_TO_LABEL = {"OFF": 0, "ON": 1}


@dataclass
class Standardizer:
    """Feature-wise standardization fit strictly on training data."""

    mean: np.ndarray | None = None
    std: np.ndarray | None = None
    eps: float = 1e-8

    def fit(self, x: np.ndarray) -> "Standardizer":
        arr = np.asarray(x, dtype=np.float64)
        self.mean = np.mean(arr, axis=0, keepdims=True)
        self.std = np.std(arr, axis=0, keepdims=True)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean is None or self.std is None:
            raise RuntimeError("Standardizer must be fit before transform")
        return (np.asarray(x, dtype=np.float64) - self.mean) / (self.std + self.eps)

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        return self.fit(x).transform(x)


def load_image_folder(
    split_dir: str | Path,
    image_size: tuple[int, int] = (32, 32),
    grayscale: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load images from `<split_dir>/ON` and `<split_dir>/OFF` into flattened float64 arrays."""
    root = Path(split_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Split directory not found: {root}")

    features: list[np.ndarray] = []
    labels: list[int] = []
    paths: list[str] = []
    width, height = image_size

    for class_name, label in CLASS_TO_LABEL.items():
        class_dir = root / class_name
        if not class_dir.is_dir():
            continue
        for img_path in sorted(p for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS):
            flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
            img = cv2.imread(str(img_path), flag)
            if img is None:
                raise ValueError(f"Failed to read image: {img_path}")
            if not grayscale:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
            features.append(resized.astype(np.float64).reshape(-1) / 255.0)
            labels.append(label)
            paths.append(str(img_path))

    if not features:
        raise ValueError(f"No valid images found under {root}/ON or {root}/OFF")

    x = np.stack(features, axis=0)
    y = np.asarray(labels, dtype=np.float64).reshape(-1, 1)
    return x, y, paths


def load_dataset(
    data_dir: str | Path,
    image_size: tuple[int, int] = (32, 32),
    grayscale: bool = False,
    standardize: bool = True,
) -> dict[str, object]:
    """Load train/val (and optional test) splits from `cnn_train_val_851` layout."""
    root = Path(data_dir)
    x_train, y_train, train_paths = load_image_folder(root / "train", image_size, grayscale)
    x_val, y_val, val_paths = load_image_folder(root / "val", image_size, grayscale)

    scaler = Standardizer() if standardize else None
    if scaler is not None:
        x_train = scaler.fit_transform(x_train)
        x_val = scaler.transform(x_val)

    bundle: dict[str, object] = {
        "X_train": x_train,
        "y_train": y_train,
        "train_paths": train_paths,
        "X_val": x_val,
        "y_val": y_val,
        "val_paths": val_paths,
        "scaler": scaler,
    }

    test_dir = root / "test"
    if test_dir.is_dir():
        x_test, y_test, test_paths = load_image_folder(test_dir, image_size, grayscale)
        if scaler is not None:
            x_test = scaler.transform(x_test)
        bundle["X_test"] = x_test
        bundle["y_test"] = y_test
        bundle["test_paths"] = test_paths

    return bundle


def batch_iterator(
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int = 32,
    shuffle: bool = True,
    rng: np.random.Generator | None = None,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield mini-batches of (X_batch, y_batch)."""
    n = x.shape[0]
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    indices = np.arange(n)
    if shuffle:
        gen = rng if rng is not None else np.random.default_rng()
        gen.shuffle(indices)
    for start in range(0, n, batch_size):
        idx = indices[start : start + batch_size]
        yield x[idx], y[idx]
