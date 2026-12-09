"""Spatially blocked splits, so neighbouring patches never straddle train/val."""
import numpy as np


def spatial_block_folds(coords: np.ndarray, block_size: int, n_folds: int, seed: int = 42) -> np.ndarray:
    """Assign each patch to a fold by the spatial block it falls in.

    coords: (N, 2) integer array of patch (row, col) grid indices.
    block_size: block edge length, in patch-grid units.
    Returns: (N,) array of fold ids in [0, n_folds).
    """
    coords = np.asarray(coords)
    block_ids = np.stack([coords[:, 0] // block_size, coords[:, 1] // block_size], axis=1)
    unique_blocks, inverse = np.unique(block_ids, axis=0, return_inverse=True)
    rng = np.random.default_rng(seed)
    block_fold = rng.permutation(len(unique_blocks)) % n_folds
    return block_fold[inverse.ravel()]



def make_masks(coords, dates, split_cfg, seed: int = 42):
    """Boolean (train_mask, val_mask) for the configured split mode.

    spatial:        val = patches in the held-out spatial fold, all dates
    season:         val = scenes on/after test_after (e.g. Apr-May), all locations
    season_spatial: val = held-out fold AND scenes on/after test_after;
                    train = other folds AND scenes before test_after (new place AND new season)
    """
    mode = split_cfg.get("mode", "spatial")
    folds = spatial_block_folds(coords, split_cfg["block_size"], split_cfg["n_folds"], seed)
    in_fold = folds == split_cfg["val_fold"]
    if mode == "spatial":
        return ~in_fold, in_fold
    late = np.asarray(dates) >= split_cfg["test_after"]
    if mode == "season":
        return ~late, late
    if mode == "season_spatial":
        return (~in_fold) & (~late), in_fold & late
    raise ValueError(f"unknown split mode: {mode}")