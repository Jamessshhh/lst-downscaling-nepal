"""Turn the exported GeoTIFFs into training patches on a 30 m grid.

Each tif has 11 bands: 10 inputs + LST_K (target). We average 3x3 blocks of 10 m pixels
down to 30 m, cut non-overlapping patches, keep only fully valid ones, standardize inputs,
and center the target (still in Kelvin, so RMSE stays in Kelvin).

Usage (from project root):
    python scripts/make_patches.py --raw /content/drive/MyDrive/lst_nepal_raw
"""
import argparse
import glob
import os

import numpy as np
import rasterio

NODATA = -9999
K = 3  # 10 m -> 30 m


def block_mean(arr, k=K):
    """Mean over k x k blocks, ignoring nodata. Blocks with no valid pixel become NaN."""
    valid = (arr != NODATA) & np.isfinite(arr)
    c, h, w = arr.shape
    h2, w2 = h // k * k, w // k * k
    a = np.where(valid, arr, 0.0)[:, :h2, :w2].astype(np.float32)
    v = valid[:, :h2, :w2].astype(np.float32)
    a = a.reshape(c, h2 // k, k, w2 // k, k).sum(axis=(2, 4))
    v = v.reshape(c, h2 // k, k, w2 // k, k).sum(axis=(2, 4))
    out = np.full(a.shape, np.nan, dtype=np.float32)
    np.divide(a, v, out=out, where=v > 0)
    return out


def main(raw, out, patch, stride):
    files = sorted(glob.glob(os.path.join(raw, "*.tif")))
    assert files, f"no .tif files found in {raw}"
    xs, ys, coords, dates = [], [], [], []
    ref_shape = None

    for f in files:
        name = os.path.basename(f)
        date = int(name[10:20].replace("-", ""))         # kathmandu_YYYY-MM-DD_...
        with rasterio.open(f) as src:
            arr = src.read().astype(np.float32)          # (11, H, W)
        g = block_mean(arr)                              # (11, h, w) on the 30 m grid
        del arr
        ok = np.isfinite(g).all(axis=0)
        if ref_shape is None:
            ref_shape = ok.shape
        assert ok.shape == ref_shape, "all scenes must share the same grid"

        kept = 0
        h, w = ok.shape
        for r in range(0, h - patch + 1, stride):
            for c in range(0, w - patch + 1, stride):
                if ok[r:r + patch, c:c + patch].all():
                    xs.append(g[:10, r:r + patch, c:c + patch])
                    ys.append(g[10:11, r:r + patch, c:c + patch])
                    coords.append((r // stride, c // stride))
                    dates.append(date)
                    kept += 1
        print(f"{name[:20]}: 30 m grid {h}x{w} -> kept {kept} patches")

    x = np.stack(xs).astype(np.float32)
    y = np.stack(ys).astype(np.float32)
    coords = np.array(coords, dtype=np.int64)
    dates = np.array(dates, dtype=np.int64)

    x_mean = x.mean(axis=(0, 2, 3))
    x_std = x.std(axis=(0, 2, 3)) + 1e-6
    x = (x - x_mean[None, :, None, None]) / x_std[None, :, None, None]
    y_mean = float(y.mean())
    y = y - y_mean

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    np.savez(out, x=x, y=y, coords=coords, dates=dates,
             x_mean=x_mean, x_std=x_std, y_mean=np.float32(y_mean))
    print(f"\nsaved {out}")
    print("x", x.shape, "y", y.shape, "| scenes", len(np.unique(dates)),
          "| mean LST (K)", round(y_mean, 2), "| y std (K)", round(float(y.std()), 2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="folder with the exported .tif files")
    ap.add_argument("--out", default="data/processed/patches.npz")
    ap.add_argument("--patch", type=int, default=64, help="patch size in 30 m pixels")
    ap.add_argument("--stride", type=int, default=None, help="default = patch (no overlap)")
    a = ap.parse_args()
    main(a.raw, a.out, a.patch, a.stride or a.patch)