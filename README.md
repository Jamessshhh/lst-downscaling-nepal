# Deep Learning LST Downscaling for the Kathmandu Valley

Sharpening Landsat land surface temperature (LST) from a coarse 240 m field to a 30 m grid with a U-Net
that uses Sentinel-2 spectral bands. Benchmarked against interpolation, Random Forests and the classic
TsHARP method with spatially blocked 5-fold cross-validation and a season hold-out test.

Follow-up to my IEEE ICIRCA 2026 paper on satellite data fusion for Urban Heat Island analysis.

![Held-out examples](docs/figures/downscaling_examples.png)

*Held-out 64x64 patches (30 m grid, about 1.9 km wide) from the 20 April 2023 scene, in areas never
used for training. Rows are chosen by a fixed rule (50th, 90th and 10th percentile of U-Net error),
not by eye. These patches are harder for bicubic interpolation than the validation folds on average,
so use the cross-validated tables below, not these ratios, for performance claims.*

## Headline result

| 5-fold spatial CV | RMSE (K), mean ± std | R², mean ± std |
|---|---|---|
| Coarse LST as-is (blocky) | 0.954 ± 0.076 | 0.00 |
| Bicubic upsampling | 0.737 ± 0.063 | 0.40 ± 0.02 |
| **U-Net (Sentinel-2 + DEM + coarse LST)** | **0.398 ± 0.019** | **0.83 ± 0.02** |

The U-Net has about 46% lower error than bicubic interpolation and beats it in **5 of 5 folds**
(43 to 49% lower per fold). It also holds up on a **new season in new areas** (0.437 K vs 0.754 K for
bicubic, see below). R² is computed on the residual (detail within each coarse pixel), so it is not
comparable with R² on raw LST.

## The problem

Thermal satellites measure temperature coarsely (Landsat about 100 m native, MODIS 1 km), but urban
heat decisions (cool roofs, trees) need street-block detail. Optical sensors see detail (Sentinel-2,
10 m) but not heat. Downscaling uses the fine optical data to redistribute the coarse temperature.

## Setup

- **Study area:** Kathmandu Valley, Nepal (bbox 85.20, 27.55, 85.55, 27.85).
- **Scenes:** 12 date-matched Landsat 8/9 + Sentinel-2 pairs, Nov 2022 to May 2023
  (3 Nov, 11 Nov, 19 Nov, 5 Dec, 14 Jan, 23 Feb, 3 Mar, 11 Mar, 27 Mar, 4 Apr, 20 Apr, 30 May).
  Exported from Google Earth Engine at 10 m, then averaged to a 30 m grid.
- **Inputs (11 channels):** Sentinel-2 B2, B3, B4, B8, B11, B12; NDVI, NDBI, MNDWI; SRTM elevation;
  and a **coarse LST** (the 30 m LST averaged over 8x8 blocks, i.e. 240 m, repeated back onto the grid).
- **Target:** residual = fine LST minus coarse LST (K). Predicting zero means "use the coarse LST".
- **Data:** 3,123 non-overlapping 64x64 patches (about 1.9 km), kept only if every pixel is valid.
- **Model:** U-Net, 3 levels, 32 base channels, 1.93M parameters. AdamW, cosine learning rate,
  60 epochs, batch 16, MSE loss, flip/rotate augmentation. Reported numbers are from the **final
  epoch**, not the best one. One run takes about 13 minutes on a MacBook Air M4 (PyTorch `mps`).
- **Validation:** spatially blocked folds (blocks of 4x4 patches, about 7.7 km). A patch's location
  is the same in every scene, so a place never appears in both training and validation, on any date.

## Results

### 5-fold spatial cross-validation (RMSE in K)

| Fold | Val patches | Coarse as-is | Bicubic | U-Net | U-Net R² |
|---|---|---|---|---|---|
| 0 | 715 | 1.062 | 0.815 | 0.414 | 0.85 |
| 1 | 730 | 0.865 | 0.660 | 0.377 | 0.81 |
| 2 | 561 | 0.909 | 0.700 | 0.393 | 0.81 |
| 3 | 537 | 0.988 | 0.785 | 0.422 | 0.82 |
| 4 | 580 | 0.946 | 0.724 | 0.382 | 0.84 |
| **Mean ± std** | | 0.954 ± 0.076 | 0.737 ± 0.063 | **0.398 ± 0.019** | 0.83 ± 0.02 |

### Baselines and ablations (fold 0)

| Model | RMSE (K) | R² | Notes |
|---|---|---|---|
| Coarse LST as-is | 1.062 | 0.00 | do-nothing reference |
| Bilinear upsampling | 0.933 | 0.23 | no training |
| Bicubic upsampling | 0.815 | 0.41 | no training, the interpolation bar |
| Random Forest, pixel-only | 0.936 | 0.22 | 300k training pixels, untuned |
| Random Forest, + context | 0.814 | 0.41 | local means at 90 m, 270 m, 630 m |
| U-Net, coarse LST only | 0.822 | 0.40 | no optical inputs: it only learns interpolation |
| U-Net, no elevation | 0.417 | 0.85 | Sentinel-2 bands and indices + coarse LST |
| **U-Net, all inputs** | **0.414** | **0.85** | |

Reading: a U-Net given only the coarse LST ends up where bicubic interpolation does, so the gain is
not a learned interpolation trick. **The Sentinel-2 bands and indices carry the whole gain**, roughly
halving the error. Elevation adds nothing measurable.

### Season hold-out

Train on the 9 scenes before 1 April 2023, in areas outside fold 0. Test on the 3 Apr to May scenes
(4 Apr, 20 Apr, 30 May) in the fold-0 areas (155 patches). New season and new places.

| Model | RMSE (K) | R² |
|---|---|---|
| Coarse LST as-is | 0.973 | 0.00 |
| Bilinear upsampling | 0.862 | 0.22 |
| Bicubic upsampling | 0.754 | 0.40 |
| Random Forest, pixel-only | 1.435 | -1.17 |
| Random Forest, + context | 0.939 | 0.07 |
| TsHARP + bicubic residual (blurred NDVI) | 0.689 | 0.50 |
| **U-Net, all inputs** | **0.437** | **0.80** |

The test set is small (155 patches, one fold, 3 scenes), so treat small differences as noise.

### Classical baseline: TsHARP

TsHARP (thermal sharpening with NDVI) is run per scene: coarse LST is regressed on fractional
vegetation cover, the fit is applied at the fine scale, and the coarse residual is added back.
Applied as published it is **worse than doing nothing**, because the 30 m Landsat LST target is
resampled from about 100 m thermal data and contains far less fine-scale variation than NDVI at
30 m. Blurring NDVI to about 100 m (Gaussian, sigma = 1.5 px, chosen from this argument, not tuned)
removes the mismatch.

| Method | 5-fold RMSE (K) | Season test RMSE (K) |
|---|---|---|
| TsHARP, textbook (NDVI at 30 m) | 1.538 ± 0.047 | 1.554 |
| TsHARP, NDVI blurred to ~100 m | 0.883 ± 0.036 | 0.818 |
| TsHARP, blurred NDVI + bicubic residual | 0.734 ± 0.032 | 0.689 |
| Bicubic upsampling | 0.737 ± 0.063 | 0.754 |
| **U-Net** | **0.398 ± 0.019** | **0.437** |

NDVI alone barely improves on plain interpolation, so the U-Net's gain must come from the other
spectral inputs (SWIR bands, built-up index and so on).

## What went wrong first (and why the coarse LST is an input)

My first version predicted LST from the optical inputs alone. On 6 winter scenes it looked good
(U-Net 1.47 K, R² 0.90 vs 2.07 K for the best Random Forest). After adding scenes from January to May
it fell apart on the season test (Random Forest R² of -3.6). The cause: **about two thirds of the
temperature variance is the scene-level offset** (scene means range from 289 K in January to 306 K in
April, while the typical within-scene std is 3.6 K), and optical inputs carry no information about how
warm a scene is. Real downscaling methods take the coarse thermal image as an input, which supplies
the offset. Adding it fixed the season failure. The earlier optical-only setup is not part of the
headline results.

## Limitations (please read)

1. **The target has about 100 m of real detail.** The 30 m Landsat LST product is resampled from about
   100 m thermal data. The model learns to recover detail down to roughly that scale, on a 30 m grid.
   **Nothing here is validated at 10 m.** Applying the model to 10 m inputs is untested, and checking it
   would need finer thermal reference data (for example ECOSTRESS or airborne).
2. **The coarse LST is synthetic.** It is a block average of the target, not an independent coarse
   sensor (MODIS 1 km, or Landsat's native 100 m), so the training ratio (8x) only approximates a
   real deployment.
3. **Small and narrow data.** One city, 12 scenes from one dry-season to pre-monsoon window, no
   monsoon scenes, a single training seed per fold. The season test is 155 patches from one fold.
4. **Normalisation statistics** were computed over all 12 scenes, including the test-season scenes
   (a small leak of means and spreads, not of pixel values).
5. **Clear-sky bias.** Only fully cloud-free patches are used.
6. **Baselines are not heavily tuned** (Random Forests use 300k pixels; one TsHARP blur value).
7. This is **surface** temperature, not air temperature.

## Reproduce

```bash
conda env create -f environment.yml && conda activate lst-downscale && pip install -e .

# 1. Export scenes from Google Earth Engine (needs `earthengine authenticate`)
python scripts/gee_export.py --start 2022-12-01 --end 2023-02-28 --max-scenes 3 --export

# 2. Patches: optical-only first, then add the coarse-LST channel
python scripts/make_patches.py --raw <folder with tifs> --out data/processed/patches_12scenes_optical.npz
python scripts/add_coarse_lst.py --inp data/processed/patches_12scenes_optical.npz \
    --out data/processed/patches.npz --k 8

# 3. Train (fold 0), then the other folds, then summarise
python -m lst_downscale.train --config configs/unet_spatial.yaml
python scripts/cv_run.py --base configs/unet_spatial.yaml --folds 1 2 3 4
python scripts/cv_summary.py --config configs/unet_spatial.yaml

# 4. Season hold-out and ablations
python -m lst_downscale.train --config configs/unet_season.yaml
python -m lst_downscale.train --config configs/unet_coarse_only.yaml
python -m lst_downscale.train --config configs/unet_no_dem.yaml

# 5. Baselines and figure
python scripts/rf_baseline.py --config configs/unet_spatial.yaml
python scripts/interp_baseline.py --config configs/unet_spatial.yaml
python scripts/tsharp_baseline.py --config configs/unet_spatial.yaml --ndvi-sigma 1.5
python scripts/make_figure.py
```
Training logs for each run are in `docs/results/`. Data and checkpoints are not committed.

## Repository layout

```
configs/        run configs (spatial, season, ablations)
docs/           decision log, model card, results logs, figures
notebooks/      Colab launcher
scripts/        GEE export, patch building, baselines, cross-validation, figure
src/lst_downscale/   data, models, training, evaluation
tests/          unit tests
```

## Future work

- Validate against a finer thermal reference (ECOSTRESS) and test the model on 10 m inputs.
- Use real coarse sensors (Landsat native 100 m, MODIS 1 km) as the coarse input.
- Add monsoon and post-monsoon scenes and a second city (for example Birgunj or Biratnagar).
- Compare a geospatial foundation-model encoder (Prithvi, Clay) and add uncertainty estimates.
- Multiple seeds per fold, and an NDVI-only ablation to identify which Sentinel-2 inputs matter.

Author: Ritesh Mahara.