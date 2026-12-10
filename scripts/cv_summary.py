"""Per-fold summary: coarse as-is, bicubic interpolation and the trained U-Net (final epoch).

Usage (from the project root):
    python scripts/cv_summary.py --config configs/unet_spatial.yaml
Fold 0 is read from outputs/checkpoints_unet_spatial/log.csv, folds 1-4 from outputs/cv/fold{f}/log.csv.
Folds that have not finished training are listed but left out of the U-Net averages.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from lst_downscale.data.splits import make_masks
from lst_downscale.eval.metrics import r2, rmse
from lst_downscale.utils import load_config

FOLD0_LOG = "outputs/checkpoints_unet_spatial/log.csv"


def last_row(log_path, total_epochs):
    p = Path(log_path)
    if not p.exists():
        return None
    rows = list(csv.DictReader(open(p)))
    if len(rows) < total_epochs:
        return None
    return float(rows[-1]["val_rmse"]), float(rows[-1]["val_r2"])


def main(config_path):
    cfg = load_config(config_path)
    d = np.load(f'{cfg["data"]["processed_dir"]}/patches.npz')
    k = int(d["coarse_k"])
    y = d["y"][:, 0]
    coarse = d["x"][:, -1] * d["x_std"][-1] + d["x_mean"][-1]
    h = coarse.shape[1]
    blocks = coarse[:, ::k, ::k]
    idx = (np.arange(h) + 0.5) / k - 0.5
    gi, gj = np.meshgrid(idx, idx, indexing="ij")
    total = cfg["train"]["epochs"]

    res = []
    print(f"{'fold':>4} {'val':>5} | {'as-is':>6} {'bicubic':>8} {'U-Net':>7} | {'bic R2':>6} {'UNet R2':>7} | U-Net vs bicubic")
    for f in range(cfg["split"]["n_folds"]):
        split = {**cfg["split"], "val_fold": f}
        _, val = make_masks(d["coords"], d["dates"], split, cfg["seed"])
        yv = y[val]
        asis = rmse(np.zeros_like(yv), yv)
        smooth = np.stack([map_coordinates(b, [gi, gj], order=3, mode="nearest") for b in blocks[val]])
        bic_pred = smooth - coarse[val]
        bic, bic_r2 = rmse(bic_pred, yv), r2(bic_pred, yv)
        log = FOLD0_LOG if f == 0 else f"outputs/cv/fold{f}/log.csv"
        net = last_row(log, total)
        if net is None:
            print(f"{f:>4} {int(val.sum()):>5} | {asis:6.3f} {bic:8.3f} {'(not finished)':>7}")
            continue
        res.append((asis, bic, net[0], bic_r2, net[1]))
        print(f"{f:>4} {int(val.sum()):>5} | {asis:6.3f} {bic:8.3f} {net[0]:7.3f} | {bic_r2:6.2f} {net[1]:7.2f} | {100 * (1 - net[0] / bic):.0f}% lower")

    if len(res) >= 2:
        a = np.array(res)
        m, s = a.mean(axis=0), a.std(axis=0, ddof=1)
        print(f"\nmean +- std over {len(res)} folds:")
        print(f"  coarse as-is     {m[0]:.3f} +- {s[0]:.3f} K")
        print(f"  bicubic          {m[1]:.3f} +- {s[1]:.3f} K   R2 {m[3]:.2f} +- {s[3]:.2f}")
        print(f"  U-Net            {m[2]:.3f} +- {s[2]:.3f} K   R2 {m[4]:.2f} +- {s[4]:.2f}")
        print(f"  U-Net beats bicubic in {int((a[:, 2] < a[:, 1]).sum())} of {len(res)} folds")
        Path("docs/results").mkdir(parents=True, exist_ok=True)
        np.savetxt("docs/results/cv_summary.csv", a, delimiter=",", fmt="%.4f",
                   header="asis_rmse,bicubic_rmse,unet_rmse,bicubic_r2,unet_r2", comments="")
        print("saved docs/results/cv_summary.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/unet_spatial.yaml")
    main(ap.parse_args().config)