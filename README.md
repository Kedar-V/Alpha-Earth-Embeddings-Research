# AlphaEarth + Sentinel-2 Land-Use Pipeline

Clean, modular OOP implementation of the AlphaEarth + Sentinel-2 ViT and GHSL land-use pipeline (2-way and 3-way, footprint-level and tile-level, multi-GPU LORO).

## Layout

```text
src/ae_landuse/
├── config.py          # Region boxes (SF wide_c), class maps, PipelineConfig, TrainConfig
├── run_context.py     # Observable runs: progress.json, job.log, DONE/FAILED
├── fetch/             # BaseFetcher -> OvertureFetcher, AlphaEarthFetcher, Sentinel2Fetcher
├── s2/                # BaseS2Extractor -> TileS2Extractor (10d), FootprintS2Extractor (16d)
├── preprocessing/     # LabelBuilder, RingFeatureExtractor, EmptyTileSampler, PreprocessingPipeline
├── ghsl/              # DualGHSLMosaic, GHSLPipeline (2-way & 3-way)
├── training/          # FootprintViTFusion, RasterPatchCache, Evaluator, ViTTrainer (multi-GPU LORO)
└── cli.py             # CLI: ae-landuse fetch | preprocess | ghsl | train
notebooks/
└── end_to_end_pipeline.ipynb   # End-to-end runner notebook
tests/
└── test_pipeline.py            # Unit tests
```

## Quickstart

```bash
pip install -e ".[dev]"
pytest

# 1. Fetch (resumable; skips files already on disk)
ae-landuse fetch --sources overture,ae,s2

# 2. Shared preprocessing (footprint or tile; 2way or 3way)
ae-landuse preprocess --level tile --task 3way
ae-landuse preprocess --level footprint --task 2way

# 3. GHSL baseline
ae-landuse ghsl --task 2way --preprocess-dir outputs/clean_pipeline/preprocess_footprint_2way/latest

# 4. ViT + S2 multi-GPU LORO training
ae-landuse train --level footprint --task 2way --preprocess-dir outputs/clean_pipeline/preprocess_footprint_2way/latest
```

> **Note:** `level="footprint"` with `task="3way"` is rejected by `PipelineConfig` because empty tiles have no building polygon mask (which would leak the `empty` label). Use `level="tile"` for 3-way.
