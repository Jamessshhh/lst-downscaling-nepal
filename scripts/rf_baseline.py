"""Random Forest baselines on the same spatial split as the U-Net.

Two variants, trained on the same pixels with the same settings:
  1. pixel-only: each pixel's 10 bands
  2. + context: also local averages of every band over 3x3, 9x9 and 21x21 windows
     (90 m, 270 m, 630 m at 30 m resolution), computed inside each patch

Usage (from project root):
    python scripts/rf_baseline.py --config configs/default.yaml
"""
import argparse

import numpy as np
from scipy.ndimage import uniform_filter
from sklearn.ensemble import RandomForestRegressor

from lst_downscale.data.dataset import load_patches
from lst_downscale.data.splits import make_masks
from lst_downscale.eval.metrics import r2, rmse
from lst_downscale.utils import load_config

WINDOWS = (3, 9, 21)


def to_pixels(x, y=None):
    """(N, C, H, W) patches -> (N*H*W, C) pixel rows (and (N*H*W,) targets)."""
    xp = x.transpose(0, 2, 3, 1).reshape(-1, x.shape[1])
    return xp if y is None else (xp, y.reshape(-1))


def add_context(x, windows=WINDOWS):
    """Append local-mean features of every band at several window sizes."""
    feats = [x] + [uniform_filter(x, size=(1, 1, k, k), mode="reflect") for k in windows]
    return np.concatenate(feats, axis=1)


def fit_eval(name, xtr, ytr, xva, yva, idx, seed):
    rf = RandomForestRegressor(n_estimators=100, min_samples_leaf=5, n_jobs=-1, random_state=seed)
    rf.fit(xtr[idx], ytr[idx])
    pred = rf.predict(xva)
    print(f"{name:26s} ({xtr.shape[1]:2d} features)  RMSE {rmse(pred, yva):.3f} K   R2 {r2(pred, yva):.3f}", flush=True)


def main(config_path, n_train=300_000, seed=42):
    cfg = load_config(config_path)
    x, y, coords, dates = load_patches(cfg["data"]["processed_dir"], with_dates=True)
    train_mask, val_mask = make_masks(coords, dates, cfg["split"], cfg["seed"])
    print("split mode:", cfg["split"].get("mode", "spatial"))
    x_tr, x_va = x[train_mask], x[val_mask]
    ytr, yva = y[train_mask].reshape(-1), y[val_mask].reshape(-1)

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(ytr), size=min(n_train, len(ytr)), replace=False)
    print(f"train pixels used: {len(idx):,} of {len(ytr):,} | val pixels: {len(yva):,}")
    print(f"Mean predictor              RMSE {rmse(np.full_like(yva, ytr.mean()), yva):.3f} K", flush=True)

    fit_eval("RF pixel-only", to_pixels(x_tr), ytr, to_pixels(x_va), yva, idx, seed)
    fit_eval("RF + neighbourhood context", to_pixels(add_context(x_tr)), ytr,
             to_pixels(add_context(x_va)), yva, idx, seed)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--n-train", type=int, default=300_000)
    a = ap.parse_args()
    main(a.config, a.n_train)