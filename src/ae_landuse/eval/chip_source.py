"""Read-side helpers for regions stored as chips (see ae_landuse.fetch.chips) instead of one raster.

A region is "chipped" when pipeline_data/raw/chips/<region>/chips.parquet exists and there is no
pipeline_data/raw/alphaearth/rasters/<region>.tif. Tiles map to chips by their 2 km cell; pixel (row, col)
inside a chip is measured from the chip's top-left corner (x0, y1) at 10 m. Embedding chips live in the sub-directory
`paths.chip_kind` (ae = AlphaEarth, olmoearth = OlmoEarth); the raster path is `paths.ae_rasters_dir` of the embedding.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from ae_landuse.config import PathsConfig
from ae_landuse.fetch import chips as C


def is_chipped(paths: PathsConfig, region: str) -> bool:
    return (C.chips_dir(paths.data_root, region) / "chips.parquet").exists() and not (paths.ae_rasters_dir / f"{region}.tif").exists()


def has_inputs(paths: PathsConfig, region: str) -> bool:
    return (paths.ae_rasters_dir / f"{region}.tif").exists() or (C.chips_dir(paths.data_root, region) / "chips.parquet").exists()


def region_crs(paths: PathsConfig, region: str) -> str:
    tif = paths.ae_rasters_dir / f"{region}.tif"
    if tif.exists():
        with rasterio.open(tif) as src:
            return str(src.crs)
    return str(chip_meta(paths, region)["crs"].iloc[0])


def chip_meta(paths: PathsConfig, region: str) -> pd.DataFrame:
    return pd.read_parquet(C.chips_dir(paths.data_root, region) / "chips.parquet")


def missing_chips(paths: PathsConfig, region: str, kinds: tuple[str, ...] | None = None) -> dict[str, int]:
    """Missing chip files per kind; default kinds = this run's embedding chips + s2."""
    kinds = kinds or (paths.chip_kind, "s2")
    d = C.chips_dir(paths.data_root, region)
    meta = chip_meta(paths, region)
    return {k: int(sum(not (d / k / f"{c}.npy").exists() for c in meta.chip_id)) for k in kinds}


def load_chip(paths: PathsConfig, region: str, chip_id: str, kind: str) -> np.ndarray:
    return np.load(C.chips_dir(paths.data_root, region) / kind / f"{chip_id}.npy")


def locate(meta: pd.DataFrame, tiles: pd.DataFrame, region: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(chip index into `meta`, row, col) for each tile; raises if a tile has no chip."""
    cid = C.chip_of_tiles(tiles, region).to_numpy()
    pos = pd.Series(np.arange(len(meta)), index=meta["chip_id"].to_numpy())
    idx = pos.reindex(cid).to_numpy()
    if np.isnan(idx).any():
        raise RuntimeError(f"{region}: {int(np.isnan(idx).sum())} tiles fall in no planned chip")
    idx = idx.astype(np.int64)
    rows = ((meta["y1"].to_numpy()[idx] - tiles["utm_y"].to_numpy()) // C.PIX_M).astype(np.int64)
    cols = ((tiles["utm_x"].to_numpy() - meta["x0"].to_numpy()[idx]) // C.PIX_M).astype(np.int64)
    return idx, rows, cols


def centre_ae_valid(paths: PathsConfig, region: str, tiles: pd.DataFrame) -> np.ndarray:
    """True where the tile's own AE pixel is not nodata (-128). Works for rasters and chips."""
    if not is_chipped(paths, region):
        with rasterio.open(paths.ae_rasters_dir / f"{region}.tif") as src:
            tr = src.transform
            rows = ((tr.f - tiles["utm_y"].to_numpy()) // 10).astype(int)
            cols = ((tiles["utm_x"].to_numpy() - tr.c) // 10).astype(int)
            band = src.read(1)
        return band[rows, cols] != -128
    meta = chip_meta(paths, region)
    idx, rows, cols = locate(meta, tiles, region)
    ok = np.zeros(len(tiles), dtype=bool)
    for j in np.unique(idx):
        m = idx == j
        b0 = np.load(C.chips_dir(paths.data_root, region) / paths.chip_kind / f"{meta.chip_id.iloc[j]}.npy", mmap_mode="r")[0]
        ok[m] = b0[rows[m], cols[m]] != -128
    return ok
