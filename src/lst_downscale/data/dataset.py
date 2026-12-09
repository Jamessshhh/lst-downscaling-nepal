"""Patch dataset. Expects data/processed/patches.npz with:
  x:      (N, C, H, W) float32 input stack (Sentinel-2 bands, indices, DEM, texture)
  y:      (N, 1, H, W) float32 LST target
  coords: (N, 2) int patch grid indices (row, col), used for spatial splits
"""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class PatchDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.x = torch.from_numpy(x).float()
        self.y = torch.from_numpy(y).float()

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


def load_patches(processed_dir: str | Path, name: str = "patches.npz", with_dates: bool = False):
    d = np.load(Path(processed_dir) / name)
    if with_dates:
        return d["x"], d["y"], d["coords"], d["dates"]
    return d["x"], d["y"], d["coords"]