import numpy as np

from lst_downscale.data.splits import spatial_block_folds


def test_patches_in_same_block_share_fold():
    coords = np.array([[0, 0], [1, 1], [7, 7], [8, 8], [9, 9], [16, 0]])
    folds = spatial_block_folds(coords, block_size=8, n_folds=3, seed=0)
    assert folds[0] == folds[1] == folds[2]   # same block
    assert folds[3] == folds[4]               # same block
    assert folds.min() >= 0 and folds.max() < 3



def test_make_masks_modes():
    from lst_downscale.data.splits import make_masks

    coords = np.array([[r, c] for r in range(8) for c in range(8)] * 2)
    dates = np.array([20221105] * 64 + [20230420] * 64)
    cfg = {"block_size": 2, "n_folds": 3, "val_fold": 0, "test_after": 20230401}

    for mode in ("spatial", "season", "season_spatial"):
        tr, va = make_masks(coords, dates, {**cfg, "mode": mode}, seed=0)
        assert not (tr & va).any()                      # never overlap
        assert tr.any() and va.any()

    tr, va = make_masks(coords, dates, {**cfg, "mode": "season"}, seed=0)
    assert (dates[va] >= 20230401).all() and (dates[tr] < 20230401).all()

    tr, va = make_masks(coords, dates, {**cfg, "mode": "season_spatial"}, seed=0)
    assert (dates[va] >= 20230401).all() and (dates[tr] < 20230401).all()
    # no spatial block is shared between train and val
    blocks = lambda m: {tuple(b) for b in (coords[m] // 2)}
    assert blocks(tr).isdisjoint(blocks(va))