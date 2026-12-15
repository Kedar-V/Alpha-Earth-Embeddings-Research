# Target-transfer protocol v1 (source → target domain, tile / 2-way)

Status: introduced 2026-12-02. This is a **new named protocol**. It does not replace the locked US Sections 3–5
(`docs/eval_protocol_apples_to_apples.md`). Those keep their own IDs and boards.

## Question

How well does a model trained only on **source** regions (default: the 10 US metros) predict residential and
non-residential shares in an unseen **target** domain (India first, any country later)? A small labelled target
validation split may be used **for model selection only** (early stopping). Target labels never enter gradients.

## Cohort (frozen IDs)

| Item | Rule |
|---|---|
| Source of labels | `pipeline_data/preprocessed/expanded_boxes/tiles/<region>.parquet` (`tc`, `tr`, `tn`, `bal`, GHSL SMOD) |
| Eligible tiles | `bal == True`, `tc ∈ {res, nres}`, tile ≥ 250 m inside the region's AE raster (200 m rings + 80 m patch) |
| Split unit | 2 km × 2 km UTM blocks per region. A block is entirely val or entirely test |
| Assignment | Blocks ordered by `blake2b(salt, region, block_x, block_y)`. Blocks go to val until the region's val share is closest to `val_frac = 0.2` |
| Stratification | Per region: every region is in both splits at ~20 / 80 |
| Region selection | Country-agnostic: region names, ISO3 prefixes (`IND`, `NGA`, …) or boxes.json groups (`INDIA`, `AFRICA`) |
| Storage | `pipeline_data/eval_cohorts/<name>_<version>/{cohort,val_ids,test_ids}.parquet` + `meta.json` (spec + sha256 digest) |
| Immutability | Rebuilding must reproduce the digest, otherwise the build refuses. A changed rule needs a new `--version` |

`target_IND_v1`: 1,488,814 tiles. Val has 298,093 tiles (486 blocks); test has 1,190,721 tiles (2,050 blocks).
Digest prefix `387395551a72`.

The 4 partial-box cities (Chennai, Jaipur, Kolkata, Lucknow) contribute only the tiles inside our 60 × 60 km rasters.

## Metrics (both headline)

- **Soft MAE** = 0.5·(MAE_res + MAE_nres), predictions clipped to [0, 1]. Lower is better.
- **Macro F1** over {res, nres}, class = res if pr ≥ pn. Higher is better.

Report both together, pooled and by region, plus by GHSL SMOD L1 (urban / semi-urban / rural).
Accuracy and per-class recall are secondary.

## Model selection / early stopping

- Selection metric: `selection_score = macro_F1 − soft_MAE` on the **val** split. Higher is better, and it moves
  one for one with either headline metric.
- Patience 3 epochs, `min_delta` 1e-3, at least 2 epochs, at most 30 epochs. The best-val epoch is saved as
  `best_model.pt` and becomes `model.pt`.
- Validation sums (n, absolute errors, 2×2 confusion) are additive and all-reduced across DDP ranks, so the
  stopping decision is identical on every rank.

## Reporting rules

- **Headline = test split only.** Val numbers are shown for diagnosis and are optimistically biased by selection.
- Label results "target-validated" (selection used target val labels), **not** "zero-shot". A pure zero-shot
  number needs a fixed epoch budget chosen without target labels.
- Baselines are re-scored on the same frozen IDs. GHSL 2-way shares are frozen at
  `<cohort>/baseline_ghsl_2way.parquet`. Coverage (share of IDs with finite predictions) is reported per method and is never used to shrink n.

## Pipeline (clean, modular)

```
ae-landuse target-cohort   --regions IND                      # ae_landuse.eval.target_cohort
ae-landuse target-features --cohort target_IND_v1             # ae_landuse.eval.target_features (cached in pipeline_data)
ae-landuse train-full      --target-cohort target_IND_v1 ...  # ae_landuse.training.full_train (DDP + early stopping)
ae-landuse target-eval     --model <run>/model.pt --cohort target_IND_v1   # ae_landuse.eval.target_eval
scripts/run_target_transfer.sh <run_dir> <cohort> [train-full args]        # all of the above, resumable
```

Another country follows the same path, e.g. `--regions NGA` → `target_NGA_v1`. It needs AE rasters and S2 mosaics
fetched for those regions.

### Sparse, huge boxes: chips (eval-only)

Some target boxes are very large and sparse. NGA_ABUJA, for example, is 300 × 300 km and holds 28k labelled tiles.
Those regions are fetched as **chips** (`scripts/fetch_africa_chips.py`, `ae_landuse.fetch.chips`) instead of one raster:

- One chip per occupied 2 km UTM cell (region CRS from boxes.json), plus a 300 m margin: 260 × 260 px.
- AE chips are int8 (64, 260, 260). They are nearest-sampled from AEF COGs in any UTM zone (pixel centres are reprojected).
- S2 chips are uint16 BGRN, 2018. Each chip uses scenes whose data footprint covers it, lowest cloud first, as a
  first-valid composite warped onto the chip grid.
- Every tile sits ≥ 300 m inside its chip. Rings (200 m) and the ViT patch (80 m) therefore never reach a chip
  border. Features and patches match the full-raster path: max abs diff 2e-9 for features, 0 for patches,
  checked on IND_JAIPUR.
- Cohort eligibility for chipped regions: all chips fetched, and the tile's own AE pixel is valid (not -128).
  The same AE-validity rule applies to raster regions; it excludes 0 tiles in `target_IND_v1`, so its digest is unchanged.
- The S2 composite differs from the per-region mosaic used for India (chip-level scene choice vs a
  region-level merge). Disclose this when comparing countries.
