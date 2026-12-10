"""Train the full U-Net on the remaining spatial folds (fold 0 is the run you already have).

Usage (from the project root, lst env active):
    caffeinate -i python scripts/cv_run.py --base configs/unet_spatial.yaml --folds 1 2 3 4

Each fold gets its own checkpoint folder, so it is safe to stop (Ctrl+C) and rerun:
finished folds are skipped and an unfinished one resumes where it stopped.
"""
import argparse
import time
from pathlib import Path

import yaml

from lst_downscale.train import main as train_main


def epochs_done(log_path: Path) -> int:
    if not log_path.exists():
        return 0
    with open(log_path) as f:
        return max(0, sum(1 for _ in f) - 1)          # minus the header row


def main(base: str, folds: list) -> None:
    total = yaml.safe_load(open(base))["train"]["epochs"]
    Path("outputs/cv").mkdir(parents=True, exist_ok=True)
    for f in folds:
        cfg = yaml.safe_load(open(base))
        cfg["split"]["val_fold"] = f
        cfg["train"]["checkpoint_dir"] = f"outputs/cv/fold{f}"
        done = epochs_done(Path(cfg["train"]["checkpoint_dir"]) / "log.csv")
        if done >= total:
            print(f"fold {f}: already finished ({done} epochs), skipping")
            continue
        path = f"outputs/cv/fold{f}.yaml"
        yaml.safe_dump(cfg, open(path, "w"))
        print(f"\n===== fold {f} ({done}/{total} epochs done) =====", flush=True)
        t0 = time.time()
        train_main(path)
        print(f"fold {f} finished in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="configs/unet_spatial.yaml")
    ap.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4])
    a = ap.parse_args()
    main(a.base, a.folds)