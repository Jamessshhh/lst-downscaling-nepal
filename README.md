# Deep Learning LST Downscaling for the Kathmandu Valley

A leakage-aware benchmark of deep learning models that downscale Landsat 8/9 land surface temperature (LST) to 10 m using Sentinel-2, over the Kathmandu Valley, Nepal. Follow-up to the multisensor UHI fusion work (IEEE ICIRCA 2026).

## Research question
Can a deep learning model downscale Landsat LST to 10 m using Sentinel-2 more accurately than TsHARP and a Random Forest baseline, when tested on areas and seasons it has never seen?

## Results (preliminary)
Setup: 12 Kathmandu scenes (Nov 2022 to May 2023), 30 m grid. Input: Sentinel-2 bands and indices,
DEM and a coarse (240 m) LST; target: fine LST minus coarse LST. Validation: one spatially blocked
fold (fold 0). U-Net numbers are from the final training epoch, not the best epoch.

### Season hold-out (train on 9 winter scenes, test on Apr-May scenes in a held-out area)

| Model | RMSE (K) | R² |
|---|---|---|
| Coarse LST as-is | 0.973 | 0.00 |
| Bilinear upsampling | 0.862 | 0.22 |
| Bicubic upsampling | 0.754 | 0.40 |
| Random Forest (pixel-only) | 1.435 | -1.17 |
| Random Forest (+ context) | 0.939 | 0.07 |
| **U-Net, all inputs** | **0.437** | **0.80** |
| U-Net, no elevation | 0.417 | 0.85 | ablation: Sentinel-2 bands and indices plus coarse LST, no DEM |

Validation is about 155 patches from one spatial fold (3 test scenes), so treat small differences as noise.

R² is computed on the residual (within-coarse-pixel detail), so it is not comparable with R² on raw LST.

All results use spatially blocked cross-validation plus season hold-out.

### 5-fold spatial cross-validation (final epoch of each run)

| Model | RMSE (K) mean ± std | R² mean ± std |
|---|---|---|
| Coarse LST as-is | 0.954 ± 0.076 | 0.00 |
| Bicubic upsampling | 0.737 ± 0.063 | 0.40 ± 0.02 |
| **U-Net, all inputs** | **0.398 ± 0.019** | **0.83 ± 0.02** |

The U-Net beats bicubic interpolation in 5 of 5 folds (43 to 49% lower RMSE per fold).

### Classical baseline: TsHARP

TsHARP (thermal sharpening with NDVI) is run per scene: coarse LST is regressed on fractional
vegetation cover, the fit is applied at the fine scale, and the coarse residual is added back.
Applied as published it is worse than doing nothing, because the 30 m Landsat LST target is
resampled from ~100 m thermal data and contains far less fine-scale variation than NDVI at 30 m.
Blurring NDVI to ~100 m (Gaussian, sigma = 1.5 px, not tuned) removes the mismatch.

| Method | 5-fold RMSE (K) | Season test RMSE (K) |
|---|---|---|
| TsHARP, textbook (NDVI at 30 m) | 1.538 ± 0.047 | 1.554 |
| TsHARP, NDVI blurred to ~100 m | 0.883 ± 0.036 | 0.818 |
| TsHARP, blurred NDVI + bicubic residual | 0.734 ± 0.032 | 0.689 |
| Bicubic upsampling | 0.737 ± 0.063 | 0.754 |
| **U-Net, all inputs** | **0.398 ± 0.019** | **0.437** |

![Held-out examples](docs/figures/downscaling_examples.png)

*Held-out 64x64 patches (30 m grid, about 1.9 km wide) from the 20 April 2023 scene, in areas never
used for training. Rows are chosen by a fixed rule (50th, 90th and 10th percentile of U-Net error),
not by eye. These patches are harder for bicubic interpolation than the validation fold on average,
so use the cross-validated table above, not these ratios, for performance claims.*

## Quickstart
```bash
conda env create -f environment.yml
conda activate lst-downscale
pip install -e .
pytest
python -m lst_downscale.train --config configs/default.yaml
```
Set `device` in `configs/default.yaml` (`auto` picks cuda on Colab/Kaggle, mps on Mac, else cpu).

## Status
Scaffold created. Next: GEE export, baselines, U-Net training.