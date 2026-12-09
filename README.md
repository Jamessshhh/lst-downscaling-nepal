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