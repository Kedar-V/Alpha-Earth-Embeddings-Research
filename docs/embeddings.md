# Switching the embedding source (AlphaEarth / OlmoEarth)

One option selects the per-pixel embedding for the whole pipeline: `--embedding {alphaearth,olmoearth}`. It can go
anywhere on any CLI command line, or be set as `AE_LANDUSE_EMBEDDING=olmoearth` for shell scripts. The default is
`alphaearth`, and every existing path, cache and model is unchanged under it.

## What changes and what stays the same

Everything except the embedding is shared, so a comparison differs in the embedding alone:
- the same tiles, labels, splits, cohorts, fine-tune sets, S2 features, building ids and model code;
- the same 64 bands, read into the same columns (A00..A63) and the same 384 ring statistics.

OlmoEarth uses the first 64 of its 128 dims; OlmoEarth trains them to work on their own. It uses the 2024 annual
layer, as AlphaEarth does. Both sources use the same int8 scheme: (|q| / 127.5)^2 * sign(q), with -128 as nodata.

What is kept apart per embedding:

| | AlphaEarth (default) | OlmoEarth |
|---|---|---|
| region rasters | `pipeline_data/raw/alphaearth/rasters/` | `pipeline_data/raw/olmoearth/rasters/` |
| chips (Africa) | `raw/chips/<region>/ae/` | `raw/chips/<region>/olmoearth/` |
| raw npy cache | `raw/alphaearth/npy_cache/` | `raw/olmoearth/npy_cache/` |
| target features | `target_features/<cohort>[__footprint]` | `target_features/<cohort>[__footprint]__olmoearth` |
| outputs | `outputs/clean_pipeline/` | `outputs/clean_pipeline_olmoearth/` |
| preprocessing runs | unmarked | marked by an `embedding.json` file |
| models | no `embedding` key | `embedding` key in model.pt |

Mixing sources fails loudly. Train-full checks the preprocessing run's marker. Target-eval and fine-tuning check the
model's key. Target-features refuses to copy features from another embedding's table. A preprocessing run of one
embedding cannot be resumed under the other.

## Downloader (modular)

- **Location:** the OlmoEarth downloader is `ae_landuse.embeddings.olmoearth.OlmoEarthFetcher`. It is registered in
  `ae_landuse.embeddings.fetch.FETCHERS`.
- **Source:** it reads Ai2's per-UTM-zone Zarr store on Source Cooperative directly, with HTTP range requests (shard
  index, then the zstd chunk holding dims 0..63). It needs no zarr library, only `zstandard`.
- **Methods:**
  - `raster_like(ref_tif, dst)`: a GeoTIFF on exactly the grid of a reference raster.
  - `chips(meta, out_dir)`: chip arrays.
  - `bbox(bbox, dst)`: standalone, any lon/lat box on the AlphaEarth fetcher's grid rule.
- **Writes:** atomic and resumable.
- **Grid alignment:** each target pixel takes the source pixel holding its centre. Our grids are 10 m multiples in the
  same zone, so this is an exact copy. Pixels with no data in the zone are taken from the neighbouring zones.
- **Alignment check:** a linear fit of AlphaEarth from OlmoEarth peaks at zero pixel shift (San Francisco, Delhi).
- **Adding another source:** one fetcher class, one `EMBEDDINGS` entry and one `FETCHERS` entry.

```
python -m ae_landuse.cli fetch-embedding --embedding olmoearth --regions all     # US + India rasters, Africa chips
```

## Re-embedding existing tables (no recomputation of anything else)

`reembed` copies a preprocessing run or a target-feature directory and recomputes only A00..A63 and the rings,
from the selected embedding, using the same code as preprocessing. Building-id rasters and polygons are hard-linked.
Running it with AlphaEarth reproduces the stored tables exactly (tested).

```
E="--embedding olmoearth"
python -m ae_landuse.cli reembed $E --src pipeline_data/preprocessed/preprocess_tile_3way_tile_balance/20261202_s2fix \
    --dst pipeline_data/preprocessed/preprocess_tile_3way_tile_balance/20261202_s2fix__olmoearth
python -m ae_landuse.cli reembed $E --src pipeline_data/preprocessed/target_features/target_IND_v1 \
    --dst pipeline_data/preprocessed/target_features/target_IND_v1__olmoearth
# then the usual commands with the same flag, e.g.
AE_LANDUSE_EMBEDDING=olmoearth scripts/run_source_loro.sh ...
```


## Patch input options: preprocessing and augmentation

These options change only what the ViT patch sees, plus the side vector. Every default is the original behaviour, so
existing models and AlphaEarth runs are unchanged.

**Preprocessing** (`train-full` flags). These are saved in model.pt (`input`, `use_s2`). Fine-tuning and target-eval
reuse them automatically.

| flag | effect |
|---|---|
| `--pixel-norm l2` | scale every patch pixel vector to unit length; this removes country-level shifts in vector length |
| `--mask-nodata` | nodata pixels (-128) become 0 and leave the patch mask; by default they are read as about -1 |
| `--bands 128` | patch channels = both OlmoEarth Matryoshka blocks (needs the dims 64..127 layer) |
| `--no-s2` | drop the S2 columns from the side vector (rings stay unless `--no-rings`) |

**Augmentation** (`train-full` and `finetune` flags; training only). These are label-preserving: targets are whole-tile
fractions.

| flag | effect |
|---|---|
| `--aug-dihedral` | one of 8 flips / quarter turns of the patch and its mask, per sample |
| `--aug-shift-px N` | the patch window moves by up to ±N px per axis (N ≤ 4); the 10 × 10 px tile stays inside |
| `--aug-side-dropout P` | with probability P per sample, the standardised side vector (S2 + rings) is set to its mean |
| `--aug-years 2022,2023,2025` | each sample's patch comes from a random year (these years or the base year); centre bands and rings stay base-year |

**Test-time year averaging:** `target-eval --tta-years 2022,2023,2025` averages the predictions over the base year and
those years. In the scripts, pass it as `EVAL_ARGS="--tta-years ..."`.

**Extra stored layers (128 dims, other years).** Each extra layer is one (year, 64-dim block) slice on the same grids,
in its own directory. The base layer paths do not change.

| layer | rasters | chips |
|---|---|---|
| base (2024, dims 0..63) | `raw/olmoearth/rasters/` | `raw/chips/<region>/olmoearth/` |
| year Y, block B | `raw/olmoearth/rasters__y<Y>_b<B>/` | `raw/chips/<region>/olmoearth__y<Y>_b<B>/` |

```
E="--embedding olmoearth"
python -m ae_landuse.cli fetch-embedding $E --regions all --band-block 1 --near-cohorts target_IND_v1   # dims 64..127, 2024 (India: same partial blocks as the base layer)
python -m ae_landuse.cli fetch-embedding $E --regions <US regions> --year 2023           # training years: US only
python -m ae_landuse.cli fetch-embedding $E --regions <US regions> --year 2023 --band-block 1   # if also --bands 128
```

- **Which regions need a layer:** a model with `--bands 128` needs block 1 for every region it trains on or is scored
  on. `--aug-years` needs those years for the training regions only. `--tta-years`, or `--aug-years` in fine-tuning,
  needs them for the target regions.
- **GPU memory:** the patch cache holds years × blocks × the base layer size per GPU. That is about 1.9 GB for the 10
  US regions and about 2.4 GB per Indian city held for validation. 4 years × 128 dims comes to about 15.6 GB of US
  layers alone, so use one of the two at a time on 24 GB GPUs.
