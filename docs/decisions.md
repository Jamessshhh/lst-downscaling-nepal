# Decision log

## 2026-12-08
- Study area: Kathmandu Valley, Nepal.
- Core method: deep learning (U-Net first, then a geospatial foundation-model encoder).
- Baselines kept for comparison: TsHARP and Random Forest.
- Validation: spatially blocked cross-validation plus season hold-out (no random pixel splits).
- Compute: develop on MacBook Air M4 (mps), heavy training on Colab/Kaggle GPU (cuda).

## Open decisions
- Season window(s) for the first dataset: TBD
- Patch size and overlap: 128 x 128, overlap TBD
- Target construction (coarse-scale training vs. direct): TBD