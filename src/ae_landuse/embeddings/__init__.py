"""Pluggable per-pixel embedding sources (AlphaEarth, OlmoEarth).

The rest of the pipeline only sees "64 int8 bands on the region's 10 m grid": a GeoTIFF per raster region at
`<data_root>/raw/<source>/rasters/<region>.tif` and an int8 (64, S, S) array per chip at
`<data_root>/raw/chips/<region>/<chip_kind>/<chip_id>.npy`. A new source only has to write those files on exactly
the AlphaEarth grids (same CRS, transform and shape), so tiles, labels, S2 features, splits and models stay identical.

Select the source with `--embedding` on the CLI or AE_LANDUSE_EMBEDDING in the environment (default alphaearth).
Everything derived from the embedding is kept apart per source: rasters/chips, npy caches, target feature tables
(`<cohort>__<source>`), outputs (`outputs/clean_pipeline_<source>`), re-embedded preprocessing runs (marker file
`embedding.json`) and models (`embedding` key in model.pt); mixing sources raises.
"""
from ae_landuse.embeddings.base import (DEFAULT_EMBEDDING, EMBEDDINGS, ENV_VAR, EmbeddingSpec, check_same, current,
                                        dequantize, get, marker_embedding, write_marker)

__all__ = ["DEFAULT_EMBEDDING", "EMBEDDINGS", "ENV_VAR", "EmbeddingSpec", "check_same", "current", "dequantize", "get",
           "marker_embedding", "write_marker"]
