"""Calibrated per-dimension binary quantizer with validated persistence."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np


class CalibratedBinaryQuantizer:
    def __init__(self, dim: int = 384):
        if dim < 8 or dim % 8 != 0:
            raise ValueError("Embedding dimension must be a positive multiple of 8.")
        self.dim = int(dim)
        self.thresholds: np.ndarray | None = None

    def fit(self, embeddings: np.ndarray) -> None:
        """Compute per-dimension medians from a calibration set."""
        values = np.asarray(embeddings, dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != self.dim:
            raise ValueError(f"Expected embeddings with shape (N, {self.dim}).")
        if values.shape[0] == 0:
            raise ValueError("Cannot calibrate on an empty embedding set.")
        if not np.isfinite(values).all():
            raise ValueError("Embeddings contain NaN or infinite values.")
        self.thresholds = np.median(values, axis=0).astype(np.float32)

    def quantize(self, embeddings: np.ndarray) -> np.ndarray:
        """Convert (N, D) float vectors to (N, D // 8) packed uint8 bits."""
        if self.thresholds is None:
            raise RuntimeError("Quantizer must be fitted before quantizing.")
        values = np.asarray(embeddings, dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != self.dim:
            raise ValueError(f"Expected embeddings with shape (N, {self.dim}).")
        if values.shape[0] == 0:
            raise ValueError("Cannot quantize an empty embedding set.")
        bits = (values > self.thresholds).astype(np.uint8)
        packed = np.packbits(bits, axis=1)
        return np.ascontiguousarray(packed, dtype=np.uint8)

    def save(self, path: str) -> None:
        if self.thresholds is None:
            raise RuntimeError("Cannot save an unfitted quantizer.")
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = str(target) + ".tmp.npy"
        np.save(temp, self.thresholds, allow_pickle=False)
        os.replace(temp, target)

    def load(self, path: str) -> None:
        values = np.load(path, allow_pickle=False)
        if values.ndim != 1 or values.shape[0] != self.dim:
            raise ValueError(
                f"Threshold file has shape {values.shape}, expected ({self.dim},)."
            )
        if not np.isfinite(values).all():
            raise ValueError("Threshold file contains NaN or infinite values.")
        self.thresholds = np.ascontiguousarray(values, dtype=np.float32)


def infer_dim(path: str | Path) -> int:
    """Read a threshold file and return its validated dimension."""
    values = np.load(path, allow_pickle=False)
    if values.ndim != 1 or values.size < 8 or values.size % 8 != 0:
        raise ValueError(f"Invalid threshold shape {values.shape} in {path}.")
    return int(values.size)
