# Deep Learning LST Downscaling for the Kathmandu Valley

A leakage-aware benchmark of deep learning models that downscale Landsat 8/9 land surface temperature (LST) to 10 m using Sentinel-2, over the Kathmandu Valley, Nepal. Follow-up to the multisensor UHI fusion work (IEEE ICIRCA 2026).

## Research question
Can a deep learning model downscale Landsat LST to 10 m using Sentinel-2 more accurately than TsHARP and a Random Forest baseline, when tested on areas and seasons it has never seen?

## Results (preliminary)
Validation: one spatially blocked fold (fold 0), 30 m scale, 6 winter scenes (Nov 2022, Mar 2023).
Reported numbers are from the final training epoch, not the best epoch.

| Model | RMSE (K) | R² | Notes |
|---|---|---|---|
| Mean predictor | 4.62 | 0.00 | reference |
| Random Forest (pixel-only) | 2.58 | 0.69 | 300k training pixels, untuned |
| Random Forest (+ context) | 2.07 | 0.80 | adds 3x3, 9x9, 21x21 local means (90 m to 630 m) |
| U-Net (5 epochs, base 16) | 1.86 | 0.84 | short CPU run, for reference |
| U-Net (100 epochs, base 32) | 1.47 | 0.90 | cosine LR, flip/rotate augmentation |
| TsHARP | - | - | to do |
| Foundation-model encoder | - | - | to do |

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