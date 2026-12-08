import numpy as np

from lst_downscale.data.splits import spatial_block_folds


def test_patches_in_same_block_share_fold():
    coords = np.array([[0, 0], [1, 1], [7, 7], [8, 8], [9, 9], [16, 0]])
    folds = spatial_block_folds(coords, block_size=8, n_folds=3, seed=0)
    assert folds[0] == folds[1] == folds[2]   # same block
    assert folds[3] == folds[4]               # same block
    assert folds.min() >= 0 and folds.max() < 3