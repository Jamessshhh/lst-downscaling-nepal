# Deep Learning LST Downscaling for the Kathmandu Valley

A leakage-aware benchmark of deep learning models that downscale Landsat 8/9 land surface temperature (LST) to 10 m using Sentinel-2, over the Kathmandu Valley, Nepal. Follow-up to the multisensor UHI fusion work (IEEE ICIRCA 2026).

## Research question
Can a deep learning model downscale Landsat LST to 10 m using Sentinel-2 more accurately than TsHARP and a Random Forest baseline, when tested on areas and seasons it has never seen?

## Results (to be filled in)
| Model | RMSE (K) | R² | Notes |
|---|---|---|---|
| TsHARP | - | - | classical baseline |
| Random Forest | - | - | pixel-wise baseline |
| U-Net | - | - | |
| Foundation-model encoder | - | - | Prithvi / Clay |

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