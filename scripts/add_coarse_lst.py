"""Add the coarse-LST input channel to an optical-only patches file (no raw tifs needed).

This works because the patches are aligned to the scene grid and the coarse window divides the
patch size, so each patch's coarse LST can be computed from its own fine LST. After this, the
target becomes the residual  fine LST - coarse LST  (K); predicting zero = "use the coarse LST".

Usage (from project root):
    python scripts/add_coarse_lst.py --inp data/processed/patches_12scenes_optical.npz \
        --out data/processed/patches.npz --k 8
"""
import argparse

import numpy as np


def main(inp, out, k):
    d = np.load(inp)
    if "coarse_k" in d.files and int(d["coarse_k"]) > 0:
        raise SystemExit("this file already has a coarse channel")
    x, y = d["x"], d["y"]                       # x: (N,10,H,W) standardized; y: (N,1,H,W) = LST - y_mean
    n, _, h, w = y.shape
    assert h % k == 0 and w % k == 0, "coarse window must divide the patch size"

    lst = y[:, 0].astype(np.float64) + float(d["y_mean"])                 # fine LST in Kelvin
    blocks = lst.reshape(n, h // k, k, w // k, k).mean(axis=(2, 4))       # (N, H/k, W/k)
    coarse = np.repeat(np.repeat(blocks, k, axis=1), k, axis=2)           # back onto the fine grid
    residual = (lst - coarse).astype(np.float32)[:, None]                 # target, in K

    c_mean, c_std = coarse.mean(), coarse.std() + 1e-6
    coarse_ch = ((coarse - c_mean) / c_std).astype(np.float32)[:, None]
    x_new = np.concatenate([x, coarse_ch], axis=1)                        # 10 optical + coarse LST

    np.savez(out, x=x_new, y=residual, coords=d["coords"], dates=d["dates"],
             x_mean=np.append(d["x_mean"], c_mean).astype(np.float32),
             x_std=np.append(d["x_std"], c_std).astype(np.float32),
             y_mean=np.float32(0.0), coarse_k=np.int64(k))
    print(f"saved {out}: x {x_new.shape}, y {residual.shape}")
    print(f"coarse window: {k}x{k} px = {k * 30} m")
    print(f"'just use the coarse LST' RMSE over all patches: {float(np.sqrt((residual ** 2).mean())):.3f} K")
    print(f"residual std: {float(residual.std()):.3f} K")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=8)
    a = ap.parse_args()
    main(a.inp, a.out, a.k)