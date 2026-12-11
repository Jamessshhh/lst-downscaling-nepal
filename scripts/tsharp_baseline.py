"""TsHARP-style thermal sharpening baseline (the classic method), on the same splits as the U-Net.

For every scene (date) separately, using only inputs that are available at prediction time:
  1. fractional vegetation cover  fc = clip((NDVI - NDVI_p5) / (NDVI_p95 - NDVI_p5), 0, 1)^2
  2. fit  coarse LST = a + b * coarse fc  by least squares over the coarse blocks of the scene
  3. predict fine LST = a + b * fine fc, then add back the coarse residual (what the fit missed)
Two variants: the residual added blockwise (textbook) and smoothly (bicubic), the latter being
bicubic interpolation plus an NDVI-based correction.

Usage (from the project root):
    python scripts/tsharp_baseline.py --config configs/unet_spatial.yaml
    python scripts/tsharp_baseline.py --config configs/unet_season.yaml
    python scripts/tsharp_baseline.py --config configs/unet_spatial.yaml --ndvi-sigma 1.5
"""
import argparse

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from lst_downscale.data.splits import make_masks
from lst_downscale.eval.metrics import r2, rmse
from lst_downscale.utils import load_config

NDVI_CH = 6   # channel order: B2 B3 B4 B8 B11 B12 NDVI NDBI MNDWI elevation coarse-LST


def upsample(blocks, k, h, order=3):
    idx = (np.arange(h) + 0.5) / k - 0.5
    gi, gj = np.meshgrid(idx, idx, indexing="ij")
    return np.stack([map_coordinates(b, [gi, gj], order=order, mode="nearest") for b in blocks])


def main(config_path, ndvi_sigma=0.0):
    cfg = load_config(config_path)
    d = np.load(f'{cfg["data"]["processed_dir"]}/patches.npz')
    k = int(d["coarse_k"])
    assert k > 0, "needs a patches file with the coarse-LST channel"
    x, y, dates, coords = d["x"], d["y"][:, 0], d["dates"], d["coords"]
    ndvi = x[:, NDVI_CH] * d["x_std"][NDVI_CH] + d["x_mean"][NDVI_CH]
    if ndvi_sigma > 0:      # blur NDVI to the target's effective resolution (~100 m for sigma 1.5 px)
        ndvi = gaussian_filter(ndvi, sigma=(0, ndvi_sigma, ndvi_sigma), mode="nearest")
    coarse = x[:, -1] * d["x_std"][-1] + d["x_mean"][-1]
    n, h, _ = coarse.shape
    b = h // k
    blocks = coarse[:, ::k, ::k]

    bicubic = upsample(blocks, k, h) - coarse
    ts_block = np.zeros_like(y)
    ts_smooth = np.zeros_like(y)
    for dt in np.unique(dates):
        m = dates == dt
        lo, hi = np.percentile(ndvi[m], [5, 95])
        fc = np.clip((ndvi[m] - lo) / (hi - lo), 0, 1) ** 2
        fc_c = fc.reshape(-1, b, k, b, k).mean(axis=(2, 4))
        slope, icpt = np.polyfit(fc_c.ravel(), blocks[m].ravel(), 1)
        res_c = blocks[m] - (icpt + slope * fc_c)                   # what the coarse fit missed
        fine_fit = icpt + slope * fc
        ts_block[m] = fine_fit + np.repeat(np.repeat(res_c, k, 1), k, 2) - coarse[m]
        ts_smooth[m] = fine_fit + upsample(res_c, k, h) - coarse[m]
        print(f"scene {dt}: coarse LST = {icpt:.1f} + {slope:.2f} * fc")

    mode = cfg["split"].get("mode", "spatial")
    folds = list(range(cfg["split"]["n_folds"])) if mode == "spatial" else [cfg["split"]["val_fold"]]
    print(f"\nsplit mode: {mode} | NDVI blur sigma: {ndvi_sigma} px")
    print(f"{'fold':>4} {'val':>5} | {'as-is':>6} {'bicubic':>8} {'TsHARP':>7} {'TsHARP+bic':>10} | R2: {'bicubic':>7} {'TsHARP':>7} {'TsHARP+bic':>10}")
    rows = []
    for f in folds:
        _, val = make_masks(coords, dates, {**cfg["split"], "val_fold": f}, cfg["seed"])
        yv = y[val]
        r = [rmse(np.zeros_like(yv), yv)] + [rmse(p[val], yv) for p in (bicubic, ts_block, ts_smooth)]
        q = [r2(p[val], yv) for p in (bicubic, ts_block, ts_smooth)]
        rows.append(r + q)
        print(f"{f:>4} {int(val.sum()):>5} | {r[0]:6.3f} {r[1]:8.3f} {r[2]:7.3f} {r[3]:10.3f} |     {q[0]:7.2f} {q[1]:7.2f} {q[2]:10.2f}")
    if len(rows) > 1:
        a = np.array(rows)
        m_, s_ = a.mean(axis=0), a.std(axis=0, ddof=1)
        print(f"\nmean +- std over {len(rows)} folds (RMSE, K):")
        for name, i in (("coarse as-is", 0), ("bicubic", 1), ("TsHARP (blockwise residual)", 2), ("TsHARP + bicubic residual", 3)):
            print(f"  {name:28s} {m_[i]:.3f} +- {s_[i]:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/unet_spatial.yaml")
    ap.add_argument("--ndvi-sigma", type=float, default=0.0,
                    help="Gaussian blur (30 m pixels) applied to NDVI first; 1.5 is about 100 m")
    a = ap.parse_args()
    main(a.config, a.ndvi_sigma)