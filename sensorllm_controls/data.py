"""Processed windows, subject splits, per-window statistics and the encoder-token cache."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .utils import read_json


def processed_dir(data_root, ds) -> Path:
    return Path(data_root) / "processed" / ds


def cache_dir(data_root, ds, encoder) -> Path:
    return Path(data_root) / "cache" / ds / encoder


def load_processed(data_root, ds) -> dict:
    d = processed_dir(data_root, ds)
    if not (d / "windows.npz").exists():
        raise FileNotFoundError(
            f"{d / 'windows.npz'} not found. Run: python scripts/prepare_data.py --dataset {ds}")
    z = np.load(d / "windows.npz")
    return {
        "X": z["X"].astype(np.float32),          # [N, C, T] raw sensor values
        "y": z["y"].astype(np.int64),            # [N] class index 0..K-1
        "subject": z["subject"].astype(np.int64),  # [N]
        "meta": read_json(d / "meta.json"),
    }


def make_splits(subject: np.ndarray, ds_cfg: dict) -> dict:
    """Train / val / test by subject. Val = held-out TRAINING subjects (checkpoint selection)."""
    test = np.isin(subject, ds_cfg["test_subjects"])
    val = np.isin(subject, ds_cfg.get("val_subjects", []))
    if (test & val).any():
        raise ValueError("val_subjects and test_subjects overlap")
    idx = np.arange(len(subject))
    splits = {"train": idx[~test & ~val], "val": idx[val], "test": idx[test]}
    for k, v in splits.items():
        if len(v) == 0:
            raise ValueError(f"empty {k} split: check test_subjects / val_subjects in datasets.yaml")
    return splits


def window_stats(X: np.ndarray):
    """Per-window, per-channel Mean and StdDev of the RAW signal: [N, C] each."""
    return X.mean(-1).astype(np.float32), X.std(-1).astype(np.float32)


def znorm_np(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """z-normalize along the last axis (each channel of each window separately)."""
    m = x.mean(-1, keepdims=True)
    s = x.std(-1, keepdims=True)
    return ((x - m) / (s + eps)).astype(np.float32)


def znorm_torch(x, eps: float = 1e-5):
    m = x.mean(-1, keepdim=True)
    s = x.std(-1, keepdim=True, correction=0)
    return (x - m) / (s + eps)


def cache_info(data_root, ds, encoder):
    d = cache_dir(data_root, ds, encoder)
    meta_p = d / "meta.json"
    if not meta_p.exists() or not read_json(meta_p).get("complete"):
        raise FileNotFoundError(
            f"No complete encoder cache at {d}. Run: python scripts/cache_embeddings.py "
            f"--dataset {ds} --encoder {encoder} --yes")
    return d, read_json(meta_p)


def require_full_cache(d, meta, ds):
    if meta.get("pooled_only"):
        raise FileNotFoundError(
            f"{d} holds pooled features only. For {ds}, set online_encoder for it in the matrix "
            f"config (stage1 and stage2), or build the full cache without --pooled-only.")


class TokenStore:
    """Frozen encoder tokens [N, C, L, d] (float16): memory-mapped, or preloaded into RAM.

    The memmap is opened lazily so DataLoader workers each open their own handle.
    """

    def __init__(self, path, preload: bool = False):
        self.path = str(path)
        self.preload = preload
        self._arr = np.load(self.path) if preload else None

    @property
    def arr(self):
        if self._arr is None:
            self._arr = np.load(self.path, mmap_mode="r")
        return self._arr

    def __getstate__(self):
        d = self.__dict__.copy()
        if not self.preload:
            d["_arr"] = None
        return d
