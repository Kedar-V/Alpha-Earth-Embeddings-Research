# AlphaEarth / OlmoEarth + Sentinel-2 land-use pipeline

This repo predicts the residential and non-residential building share of each map tile from satellite embeddings. The model is a vision transformer on AlphaEarth or OlmoEarth embedding patches, with Sentinel-2 features and surrounding-ring statistics as side inputs. Every result is compared against the GHS-BUILT-S (GHSL) residential and non-residential split on the same tiles.

The code covers 37 cities: 10 US metros, 10 Indian cities and 17 African cities.

## Interactive pipeline diagram

[kedar-v.github.io/Alpha-Earth-Embeddings-Research](https://kedar-v.github.io/Alpha-Earth-Embeddings-Research/) shows each stage of the pipeline, from data collection to metrics. Click a block to see its details.

[![Pipeline diagram, opening view](https://raw.githubusercontent.com/Kedar-V/Alpha-Earth-Embeddings-Research/master/docs/img/site_overview.png)](https://kedar-v.github.io/Alpha-Earth-Embeddings-Research/)

<details>
<summary>Full diagram</summary>

[![Pipeline diagram, all ten stages](https://raw.githubusercontent.com/Kedar-V/Alpha-Earth-Embeddings-Research/master/docs/img/site_pipeline.png)](https://kedar-v.github.io/Alpha-Earth-Embeddings-Research/)

</details>

## Current results

These results come from the joint 10-fold model: OlmoEarth embeddings, L1 loss, with cities held out by fold. Every score is on held-out test tiles, reported as soft MAE / macro F1.

| Region | Test tiles | Joint model | Comparison model | GHSL |
| --- | --- | --- | --- | --- |
| India | 1,190,721 | 0.167 / 0.837 | 0.179 / 0.814 (fine-tuned) | 0.254 / 0.613 |
| Africa | 1,290,274 | 0.141 / 0.854 | 0.153 / 0.833 (fine-tuned) | 0.226 / 0.672 |
| US | 929,141 | 0.160 / 0.871 | 0.158 / 0.877 (US-only) | 0.215 / 0.821 |
| All 37 cities | 3,410,136 | 0.155 / 0.853 | | 0.233 / 0.699 |

GHSL macro F1 rises with city GDP per capita (Spearman ρ = 0.60). Joint model macro F1 does not (ρ = 0.25, p = 0.14). The full write-up, including the economic indicator analysis, is in [docs/reports/joint_training_economic_indicators.md](docs/reports/joint_training_economic_indicators.md).

## Layout

```text
src/ae_landuse/
├── config.py          # regions, class maps, PathsConfig, PipelineConfig, TrainConfig
├── run_context.py     # observable runs: progress.json, job.log, DONE/FAILED
├── cli.py             # the ae-landuse command
├── fetch/             # Overture footprints, AlphaEarth rasters, Sentinel-2 mosaics, Africa chips
├── embeddings/        # embedding sources (alphaearth, olmoearth), fetch on the AlphaEarth grid, re-embed
├── s2/                # Sentinel-2 feature extraction per tile and per building
├── preprocessing/     # labels, ring features, empty-tile sampling, shared preprocessing pipeline
├── ghsl/              # GHSL baseline (2-way and 3-way) and GHSL SMOD settlement classes
├── training/          # ViT model, datasets, DDP training, fine-tuning, joint k-fold training, early stopping
└── eval/              # frozen target cohorts, target features, scoring, LORO and k-fold reports, economic indicators
scripts/               # job launchers (run_*.sh) and one-off fetch and analysis scripts
docs/                  # protocols, embedding notes, reports
tests/                 # unit tests
```

## Setup

```bash
pip install -e ".[dev]"
PYTHONPATH=src pytest -q
```

Two environment variables control where data goes and which embedding is used:

| Variable | Default | Effect |
| --- | --- | --- |
| `AE_LANDUSE_DATA_ROOT` | `<repo>/pipeline_data` | Moves the whole data tree, for example to a `/scratch` working copy |
| `AE_LANDUSE_EMBEDDING` | `alphaearth` | `alphaearth` or `olmoearth`. Same as `--embedding` on any command |

The two embeddings share tiles, labels, splits and model code. Only the rasters, caches and outputs are kept apart. See [docs/embeddings.md](docs/embeddings.md).

## Workflows

Run `ae-landuse <command> --help` for all options. Long jobs go through the `scripts/run_*.sh` launchers. They write `job.log`, `progress.json` and a `RUNNING`/`DONE`/`FAILED` marker, and they resume from where they stopped when you rerun them with the same run directory.

### 1. US source pipeline (leave-one-region-out)

```bash
ae-landuse fetch --sources overture,ae,s2
ae-landuse preprocess --level tile --task 2way
ae-landuse ghsl --task 2way --preprocess-dir <preprocess run>
ae-landuse train --level tile --task 2way --preprocess-dir <preprocess run>
```

`--level footprint` with `--task 3way` is rejected. Empty tiles have no building mask, so masking would leak the `empty` label. Use `--level tile` for 3-way.

### 2. Transfer to a new country

The protocol is in [docs/eval_protocol_target_transfer_v1.md](docs/eval_protocol_target_transfer_v1.md). A target cohort is a frozen val/test split of 2 km blocks. Rebuilding it must reproduce its digest.

```bash
ae-landuse target-cohort --regions IND           # frozen val/test tile IDs -> target_IND_v1
ae-landuse target-features --cohort target_IND_v1 # cached model inputs
scripts/run_target_transfer.sh <run_dir> target_IND_v1   # train on US, early-stop on target val, score target test
scripts/run_finetune_loro.sh ...                  # optional: fine-tune, holding out one city at a time (see script header)
```

### 3. Joint k-fold training (current main result)

One model per fold is trained from scratch on all cities of all cohorts outside the fold. Each fold is then scored on its held-out cities.

```bash
ae-landuse joint-folds --root <root> --cohorts target_USA_v1,target_IND_v1,target_AFRICA_v1 --k 10
scripts/run_joint_kfold.sh <root>                 # train-joint + target-eval per fold, then joint-report
```

The economic indicator analysis runs on a finished k-fold root:

```bash
python scripts/fetch_econ_gee.py <out_dir> target_USA_v1 target_IND_v1 target_AFRICA_v1   # GDP per capita, HDI
ae-landuse joint-econ --root <root> --rwi-dir <Meta RWI CSVs> --gdppc <raster> --hdi <raster> --acs-tracts <parquet>
scripts/run_acs_econ.sh <root>                   # US tract income download + joint-econ
```

`run_acs_econ.sh` sets its data paths at the top of the file. Change them before you run it on another machine.

`scripts/make_report_figures.py` redraws the report charts in `docs/reports/figures/` from the k-fold outputs. The input paths are set by environment variables listed in the script header.

## Docs

- [docs/reports/joint_training_economic_indicators.md](docs/reports/joint_training_economic_indicators.md): joint k-fold results and economic indicators
- [docs/eval_protocol_target_transfer_v1.md](docs/eval_protocol_target_transfer_v1.md): target cohort and scoring rules
- [docs/embeddings.md](docs/embeddings.md): switching between AlphaEarth and OlmoEarth
- [docs/predicted_footprints_exploration.md](docs/predicted_footprints_exploration.md): notes on predicted building footprints (parked, not implemented)
