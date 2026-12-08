"""Random Forest baseline, evaluated on the same spatial split as the U-Net.

Usage (from project root):
    python scripts/rf_baseline.py --config configs/default.yaml
"""
import argparse

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from lst_downscale.data.dataset import load_patches
from lst_downscale.data.splits import spatial_block_folds
from lst_downscale.eval.metrics import r2, rmse
from lst_downscale.utils import load_config


def to_pixels(x, y):
    """(N, C, H, W) patches -> (N*H*W, C) pixel rows and (N*H*W,) targets."""
    c = x.shape[1]
    return x.transpose(0, 2, 3, 1).reshape(-1, c), y.reshape(-1)


def main(config_path, n_train=300_000, seed=42):
    cfg = load_config(config_path)
    x, y, coords = load_patches(cfg["data"]["processed_dir"])
    folds = spatial_block_folds(coords, cfg["split"]["block_size"], cfg["split"]["n_folds"], cfg["seed"])
    val = folds == cfg["split"]["val_fold"]
    xtr, ytr = to_pixels(x[~val], y[~val])
    xva, yva = to_pixels(x[val], y[val])

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(xtr), size=min(n_train, len(xtr)), replace=False)
    print(f"train pixels used: {len(idx):,} of {len(xtr):,} | val pixels: {len(xva):,}")

    mean_pred = np.full_like(yva, ytr.mean())
    print(f"Mean predictor  RMSE {rmse(mean_pred, yva):.3f} K")

    rf = RandomForestRegressor(n_estimators=100, min_samples_leaf=5, n_jobs=-1, random_state=seed)
    rf.fit(xtr[idx], ytr[idx])
    pred = rf.predict(xva)
    print(f"Random Forest   RMSE {rmse(pred, yva):.3f} K   R2 {r2(pred, yva):.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    main(ap.parse_args().config)