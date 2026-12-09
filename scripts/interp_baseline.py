"""Smooth-interpolation baselines for the coarse-LST downscaling setup.

Instead of repeating each coarse LST value over its whole block ("coarse as is"), upsample the
coarse LST smoothly (bilinear / bicubic). This is the baseline that matters: if a model cannot
beat plain interpolation, the optical data is not adding information. It uses the same split
as training, so the numbers are directly comparable.

Usage (from project root):
    python scripts/interp_baseline.py --config configs/default.yaml
"""
import argparse

import numpy as np
from scipy.ndimage import map_coordinates

from lst_downscale.data.splits import make_masks
from lst_downscale.eval.metrics import r2, rmse
from lst_downscale.utils import load_config


def main(config_path):
    cfg = load_config(config_path)
    d = np.load(f'{cfg["data"]["processed_dir"]}/patches.npz')
    k = int(d["coarse_k"])
    assert k > 0, "needs a patches file that has the coarse-LST channel"
    x, y = d["x"], d["y"][:, 0]                                    # y: residual (N, H, W) in K
    coarse = x[:, -1] * d["x_std"][-1] + d["x_mean"][-1]           # coarse LST in K, blocky (N, H, W)
    n, h, w = coarse.shape
    assert h == w and h % k == 0
    blocks = coarse[:, ::k, ::k]                                   # one value per coarse block

    _, val = make_masks(d["coords"], d["dates"], cfg["split"], cfg["seed"])
    print("split mode:", cfg["split"].get("mode", "spatial"), "| val patches:", int(val.sum()))
    yv = y[val]
    print(f"Coarse as-is (blocky)      RMSE {rmse(np.zeros_like(yv), yv):.3f} K   R2 {r2(np.zeros_like(yv), yv):.3f}")

    idx = (np.arange(h) + 0.5) / k - 0.5                           # fine-pixel centres in coarse units
    gi, gj = np.meshgrid(idx, idx, indexing="ij")
    for name, order in (("Bilinear upsampling", 1), ("Bicubic upsampling", 3)):
        smooth = np.stack([map_coordinates(b, [gi, gj], order=order, mode="nearest") for b in blocks[val]])
        pred = smooth - coarse[val]                                # predicted residual
        print(f"{name:26s} RMSE {rmse(pred, yv):.3f} K   R2 {r2(pred, yv):.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    main(ap.parse_args().config)