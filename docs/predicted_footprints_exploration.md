# Predicted building footprints instead of Overture: exploration notes (parked)

Status: **parked** (2026-12-03). Nothing below is implemented; no code or data was changed for it.

## Goal

The building-S2 (footprint-level) model beats the polygon-free (tile-level) model by a wide margin, but it needs
Overture building polygons at inference time. The idea: train a separate, plug-and-play surrogate model that predicts
building geometry from the inputs the polygon-free model already sees, then feed the predicted geometry through the
existing feature code. Requirements from the discussion:

- modular and easy to discard: its own package, switched on by one flag, default off (Overture / current behaviour);
- in the worst case it should do at least as well as polygon-free; the hope is to close most of the gap to the
  polygon-based model without Overture at inference;
- trained separately on Overture, then plugged into the clean pipeline.

## Why it is worth trying: current results (17-city Africa LORO, test split, n = 1,290,274)

| Model (stage-2 fine-tune with L1 loss) | soft MAE | macro F1 |
|---|---|---|
| Building-S2 (Overture polygons) | 0.122 | 0.838 |
| Polygon-free | 0.206 | 0.738 |
| GHSL | 0.226 | 0.672 |

Within-USA LORO (test split, n = 929,141): building-S2 0.171 / 0.861, polygon-free 0.199 / 0.835, GHSL 0.215 / 0.821.
The gap is much larger in Africa than in the US.

## What the polygon is actually used for (from the code)

The footprint level differs from the tile level in two inputs (`src/ae_landuse/eval/target_footprint.py` docstring):

1. **ViT patch mask**: the 16x16 AE patch keeps only the tile's building pixels (building-ID raster == tile `bidx`).
2. **16 per-building features** (`S2_FOOTPRINT_COLS` in `src/ae_landuse/config.py`): 10 S2 colour/texture stats,
   `fp_area_m2`, `fp_equiv_diam_m`, `fp_compactness`, `s2_nres_score`, `s2_n_pix`, `s2_ok`.

How those features are computed (`building_features` / `features_from_chip` in `src/ae_landuse/s2/footprint.py`):

- S2 stats are averaged over the **bounding-box window** of the polygon; the polygon itself is never rasterised.
- If the box is under 8 S2 pixels (80 m at 10 m) on either side, the window becomes a 160 m square centred on the box.
  In a 44,751-building sample from the 17 Africa cities, **96%** have boxes under 80 m on both sides, so for almost all
  buildings the 10 S2 features depend only on the building's centre point.
- The true polygon only enters through `area` (-> area and equivalent diameter), `compactness`, the nres score
  (built from those), and the ViT mask.

Zero-shot (US-trained, no fine-tuning) ablation already in hand, test split:

| Model | India MAE / F1 | Africa MAE / F1 |
|---|---|---|
| Polygon-free | 0.344 / 0.584 | 0.311 / 0.630 |
| True Overture mask only, tile S2 features | 0.341 / 0.573 | 0.301 / 0.663 |
| Mask + per-building features (building-S2) | 0.313 / 0.664 | 0.281 / 0.713 |

So the mask alone adds little; most of the gain comes with the per-building features. Caveat: zero-shot only; the
fine-tuned mask-only run was stopped after 2 of 10 India folds.

## Design discussed

**2-way (res / nres): predict a bounding box, then reuse the existing heuristics.**
The surrogate predicts the box of the building at the centre cell within the 160 m window (plus a "no building"
score). The box goes through the unchanged S2 feature code; area = box width x height, compactness = that of the
rectangle (true compactness is lost; it could be predicted as one extra scalar if it turns out to matter), and the
ViT mask = the rasterised box. Box centre and size are what matter, given how the S2 features are computed.

**3-way (res / nres / empty): predict a segmentation (cover) map.**
A tile is empty when building cover < 0.15 (`src/ae_landuse/preprocessing/labels.py`). A box over-states cover at
building edges, so a soft per-pixel cover map (share of each 10 m pixel covered by any building) fits better. One
predictor can serve both tasks: the cover map feeds 3-way directly; the connected component under the centre pixel
gives the box for 2-way. Caveat: the main model already predicts the centre tile's res + nres shares (= cover), so
the value has to come from dense supervision over every window pixel, counting buildings of unknown class as cover,
and the neighbourhood context.

**Plug-in point.** The predictor writes building files in the same format as the Overture-derived ones (geometry +
building-ID rasters), and one option on feature building selects Overture (default) or predicted geometry. Nothing
downstream changes (same model, fine-tune, LORO, reports). Discarding = delete the package and the option.

**Leakage rules.** Train the predictor on US Overture only, or on target-country areas that never appear in any
test block. For within-USA LORO, use one predictor per held-out city or one that excludes it.

**Honest limits.** The predictor sees the same 10 m inputs as polygon-free, so it adds no new information at
inference; gains come from the extra training signal (Overture geometry). Buildings that 10 m data cannot resolve
(small houses in dense areas) will come out blurred towards typical values. Train with L1 to limit hedging. Swapping
in predicted geometry does not guarantee "at least polygon-free"; options are a fallback to polygon-free inputs where
the predictor reports no building / low confidence, or (if needed) a model variant that keeps all polygon-free inputs
and adds the predicted features on top.

## Planned tests before building anything (not run)

1. **2-way box ceiling.** New option on footprint feature building: geometry = polygon (default) or bounding box.
   Rebuild the Africa footprint features with true Overture boxes and run the 17-city Africa LORO fine-tune from the
   US building-S2 base with the same L1 settings (~1.5 h). Compare with building-S2 (0.122 / 0.838) and polygon-free
   (0.206 / 0.738): the share of the gap kept is the best a perfect box predictor can do. Shortcut: fine-tune the
   polygon-trained base on box features rather than retraining the US base on boxes; retrain only if borderline.
2. **3-way cover ceiling (US only for now).** Give the 3-way model the true Overture cover map as an extra patch input
   layer (behind a flag) and measure empty-vs-built and res/nres gains. Needs a small model change and a US 3-way
   training run (a few hours). The India and Africa cohorts contain building tiles only, so no target-country 3-way
   test exists yet.
3. **Cheap check:** for the US 3-way tiles, compare tile cover from true polygons vs their boxes and count how often
   the 15% empty threshold flips (CPU, minutes).

## Off-the-shelf baseline idea: SAM 3

Run SAM 3 out of the box, text prompt "building", to predict Overture building masks before training our own;
fine-tune it later if promising. SAM 3 segments objects in images from short noun-phrase prompts and returns masks,
boxes and scores ([Meta](https://ai.meta.com/sam3/), [paper](https://arxiv.org/html/2511.16719v1),
[code](https://github.com/facebookresearch/sam3)).

- Expected limit: the only RGB imagery in the pipeline is Sentinel-2 at 10 m; a 160 m window is 16x16 pixels and a
  house is 1-2 pixels, so expect built-up-area masks rather than separate buildings. Use larger windows for context.
- Evaluation sketch: small sample of US / India / Africa val blocks; compare with Overture rasterised to the 10 m grid
  (per-pixel overlap, tile cover error, empty-vs-built at 15%, centre-building box quality).
- Isolation: separate environment and folder; the pipeline environment is untouched.
- Blockers (2026-12-03): the weights are under Meta's custom licence, accepted on the download page; this machine
  has no Hugging Face login, so it needs a token from an account that accepted the licence, or pre-downloaded weights.
  The pipeline environment does not have the Hugging Face model library installed.

## Next decision when resumed

Run test 1 (2-way box ceiling) first: no new model, about 1.5 h, and it tells whether boxes are enough for 2-way.
