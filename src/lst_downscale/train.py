"""Training entrypoint (device-agnostic, resumable).

Usage:
    python -m lst_downscale.train --config configs/unet_long.yaml
"""
import argparse
import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data.dataset import PatchDataset, load_patches
from .data.splits import make_masks
from .eval.metrics import r2, rmse
from .models import UNet
from .utils import get_device, load_config, set_seed


def augment(xb, yb):
    """Random flips and 90-degree rotations, applied identically to inputs and target."""
    if torch.rand(1).item() < 0.5:
        xb, yb = xb.flip(-1), yb.flip(-1)
    if torch.rand(1).item() < 0.5:
        xb, yb = xb.flip(-2), yb.flip(-2)
    k = int(torch.randint(0, 4, (1,)).item())
    if k:
        xb, yb = torch.rot90(xb, k, (-2, -1)), torch.rot90(yb, k, (-2, -1))
    return xb, yb


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    set_seed(cfg["seed"])
    device = get_device(cfg["device"])
    print(f"device: {device}")

    x, y, coords, dates = load_patches(cfg["data"]["processed_dir"], with_dates=True)
    if cfg["data"].get("channels"):
        x = x[:, cfg["data"]["channels"]]
    train_mask, val_mask = make_masks(coords, dates, cfg["split"], cfg["seed"])
    print(f"split mode: {cfg['split'].get('mode', 'spatial')}")
    train_ds = PatchDataset(x[train_mask], y[train_mask])
    val_ds = PatchDataset(x[val_mask], y[val_mask])
    print(f"train patches: {len(train_ds)} | val patches: {len(val_ds)}")

    t = cfg["train"]
    train_dl = DataLoader(train_ds, batch_size=t["batch_size"], shuffle=True, num_workers=t["num_workers"])
    val_dl = DataLoader(val_ds, batch_size=t["batch_size"], num_workers=t["num_workers"])

    m = cfg["model"]
    model = UNet(cfg["data"]["input_channels"], cfg["data"]["target_channels"], m["base_channels"], m["depth"]).to(device)
    print(f"model parameters: {sum(p.numel() for p in model.parameters()):,}")
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t["epochs"]) if t.get("cosine_lr") else None
    loss_fn = torch.nn.MSELoss()

    ckpt_dir = Path(t["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "last.pt"
    log_path = ckpt_dir / "log.csv"
    start_epoch = 0
    if t["resume"] and ckpt_path.exists():
        state = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        if sched is not None and "sched" in state:
            sched.load_state_dict(state["sched"])
        start_epoch = state["epoch"] + 1
        print(f"resumed from epoch {start_epoch}")

    if not log_path.exists():
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "val_rmse", "val_r2", "lr"])
            v_rmse = v_r2 = float("nan")

    for epoch in range(start_epoch, t["epochs"]):
        model.train()
        total, count = 0.0, 0
        for xb, yb in tqdm(train_dl, desc=f"epoch {epoch}", leave=False):
            xb, yb = xb.to(device), yb.to(device)
            if t.get("augment"):
                xb, yb = augment(xb, yb)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
            count += len(xb)
        if sched is not None:
            sched.step()

        model.eval()
        preds, targs = [], []
        with torch.no_grad():
            for xb, yb in val_dl:
                preds.append(model(xb.to(device)).cpu())
                targs.append(yb)
        p, g = torch.cat(preds).numpy(), torch.cat(targs).numpy()
        v_rmse, v_r2 = rmse(p, g), r2(p, g)
        lr_now = opt.param_groups[0]["lr"]
        print(f"epoch {epoch}: train loss {total / count:.3f} | val RMSE {v_rmse:.3f}  R2 {v_r2:.3f} | lr {lr_now:.1e}")

        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, round(total / count, 5), round(v_rmse, 5), round(v_r2, 5), lr_now])
        state = {"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch}
        if sched is not None:
            state["sched"] = sched.state_dict()
        torch.save(state, ckpt_path)

    print(f"\nFINAL (last epoch): val RMSE {v_rmse:.3f} K  R2 {v_r2:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    main(ap.parse_args().config)