# Deep Learning LST Downscaling for the Kathmandu Valley

A leakage-aware benchmark of deep learning models that downscale Landsat 8/9 land surface temperature (LST) to 10 m using Sentinel-2, over the Kathmandu Valley, Nepal. Follow-up to the multisensor UHI fusion work (IEEE ICIRCA 2026).

## Research question
Can a deep learning model downscale Landsat LST to 10 m using Sentinel-2 more accurately than TsHARP and a Random Forest baseline, when tested on areas and seasons it has never seen?

## Results (preliminary)
Setup: 12 Kathmandu scenes (Nov 2022 to May 2023), 30 m grid. Input: Sentinel-2 bands and indices,
DEM and a coarse (240 m) LST; target: fine LST minus coarse LST. Validation: one spatially blocked
fold (fold 0). U-Net numbers are from the final training epoch, not the best epoch.

| Model | RMSE (K) | R² | Notes |
|---|---|---|---|
| Coarse LST as-is (blocky) | 1.062 | 0.00 | do-nothing reference |
| Bilinear upsampling | 0.933 | 0.23 | no training |
| Bicubic upsampling | 0.815 | 0.41 | no training, the interpolation bar |
| Random Forest (pixel-only) | 0.936 | 0.22 | 300k training pixels |
| Random Forest (+ context) | 0.814 | 0.41 | local means at 90 m, 270 m, 630 m |
| U-Net, coarse LST only | 0.822 | 0.40 | ablation: no optical inputs |
| **U-Net, all inputs** | **0.414** | **0.85** | 60 epochs, cosine LR, flip/rotate augmentation |

R² is computed on the residual (within-coarse-pixel detail), so it is not comparable with R² on raw LST.

All results use spatially blocked cross-validation plus season hold-out.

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