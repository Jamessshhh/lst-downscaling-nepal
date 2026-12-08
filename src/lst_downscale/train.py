"""Training entrypoint (device-agnostic, resumable).

Usage:
    python -m lst_downscale.train --config configs/default.yaml
"""
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data.dataset import PatchDataset, load_patches
from .data.splits import spatial_block_folds
from .eval.metrics import r2, rmse
from .models import UNet
from .utils import get_device, load_config, set_seed


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    set_seed(cfg["seed"])
    device = get_device(cfg["device"])
    print(f"device: {device}")

    x, y, coords = load_patches(cfg["data"]["processed_dir"])
    folds = spatial_block_folds(coords, cfg["split"]["block_size"], cfg["split"]["n_folds"], cfg["seed"])
    val_mask = folds == cfg["split"]["val_fold"]
    train_ds = PatchDataset(x[~val_mask], y[~val_mask])
    val_ds = PatchDataset(x[val_mask], y[val_mask])

    t = cfg["train"]
    train_dl = DataLoader(train_ds, batch_size=t["batch_size"], shuffle=True, num_workers=t["num_workers"])
    val_dl = DataLoader(val_ds, batch_size=t["batch_size"], num_workers=t["num_workers"])

    m = cfg["model"]
    model = UNet(cfg["data"]["input_channels"], cfg["data"]["target_channels"], m["base_channels"], m["depth"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    loss_fn = torch.nn.MSELoss()

    ckpt_dir = Path(t["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "last.pt"
    start_epoch = 0
    if t["resume"] and ckpt_path.exists():
        state = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        start_epoch = state["epoch"] + 1
        print(f"resumed from epoch {start_epoch}")

    for epoch in range(start_epoch, t["epochs"]):
        model.train()
        for xb, yb in tqdm(train_dl, desc=f"epoch {epoch}", leave=False):
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()

        model.eval()
        preds, targs = [], []
        with torch.no_grad():
            for xb, yb in val_dl:
                preds.append(model(xb.to(device)).cpu())
                targs.append(yb)
        p, g = torch.cat(preds).numpy(), torch.cat(targs).numpy()
        print(f"epoch {epoch}: val RMSE {rmse(p, g):.3f}  R2 {r2(p, g):.3f}")

        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch}, ckpt_path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    main(ap.parse_args().config)