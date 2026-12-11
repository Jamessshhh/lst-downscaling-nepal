# Model card: LST downscaling U-Net (Kathmandu Valley)

## Model
U-Net (3 levels, 32 base channels, 1.93M parameters) for pixel-wise regression. Input: 11 channels on a
30 m grid (Sentinel-2 B2, B3, B4, B8, B11, B12, NDVI, NDBI, MNDWI, elevation, and a 240 m coarse LST).
Output: the difference between the fine (30 m) LST and the coarse LST, in Kelvin.

## Intended use
Research and education on thermal downscaling and urban heat analysis. It sharpens an existing coarse
LST field using co-registered Sentinel-2 imagery. It is a benchmark and prototype, not an operational
product.

## Not intended for
- Producing validated 10 m temperature maps (not validated at that scale).
- Use outside the Kathmandu Valley, or in the monsoon season, without re-evaluation.
- Safety-critical or regulatory decisions, or any use that treats surface temperature as air
  temperature or human heat exposure.

## Training data
12 date-matched Landsat 8/9 Collection 2 Level 2 and Sentinel-2 surface-reflectance scenes (Google Earth
Engine) between November 2022 and May 2023, plus SRTM elevation, averaged to a 30 m grid. 3,123
non-overlapping 64x64 patches, cloud-free only.

## Evaluation
Spatially blocked 5-fold cross-validation (4x4-patch blocks, about 7.7 km) and a season hold-out (train
on scenes before 1 April 2023, test on 4 Apr, 20 Apr and 30 May in held-out areas). Metrics: RMSE in K
and R² on the residual target. Final-epoch results, no best-epoch selection.

| | RMSE (K) |
|---|---|
| 5-fold CV, U-Net | 0.398 ± 0.019 |
| 5-fold CV, bicubic interpolation | 0.737 ± 0.063 |
| Season hold-out, U-Net | 0.437 |
| Season hold-out, bicubic interpolation | 0.754 |

## Limitations
The training target has about 100 m of real detail (it is resampled from Landsat's native thermal
resolution), the coarse input is a block average of the target rather than an independent sensor,
and the data cover one city, 12 scenes and one dry-season to pre-monsoon window with one training seed.
The season test uses 155 patches from one fold. See the README for details.

## Ethical considerations
The model uses only public satellite data and contains no personal information. Heat maps can influence
where cooling investment goes, so published results should carry the limitations above.

## Contact
Ritesh Mahara (GitHub: Jamessshhh)