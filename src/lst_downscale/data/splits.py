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