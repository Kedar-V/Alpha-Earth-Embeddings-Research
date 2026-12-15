"""Footprint-centric Sentinel-2 extractor (16 features: building chip spectral + texture + shape)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyproj
import rasterio
from rasterio.windows import from_bounds
import shapely

from ae_landuse.config import S2_FOOTPRINT_COLS
from ae_landuse.s2.base import BaseS2Extractor

CONTRAST_RATIO_LO = 0.7649924497421877
CONTRAST_RATIO_HI = 0.8948352902414409


def _nan_std(arr: np.ndarray, min_valid: int = 4) -> float:
    a = np.asarray(arr, dtype=np.float32)
    a = a[np.isfinite(a)]
    return float(np.std(a)) if a.size >= min_valid else float("nan")


def _block_mean_std(lum: np.ndarray, min_valid_per_block: int = 2, min_blocks: int = 4) -> float:
    a = np.asarray(lum, dtype=np.float32)
    if a.ndim != 2:
        return float("nan")
    h2, w2 = a.shape[0] - (a.shape[0] % 2), a.shape[1] - (a.shape[1] % 2)
    if h2 < 2 or w2 < 2:
        return float("nan")
    blocks = a[:h2, :w2].reshape(h2 // 2, 2, w2 // 2, 2)
    valid_count = np.sum(np.isfinite(blocks), axis=(1, 3))
    with np.errstate(all="ignore"):
        block_means = np.nanmean(blocks, axis=(1, 3))
    block_means = np.where(valid_count >= min_valid_per_block, block_means, np.nan)
    finite = block_means[np.isfinite(block_means)]
    return float(np.std(finite)) if finite.size >= min_blocks else float("nan")


def _fuzzy_nres(
    brightness: float,
    blue_dom: float,
    contrast_ratio: float,
    contrast_small: float,
    equiv_diam: float,
    compactness: float,
) -> float:
    def clamp01(x: float) -> float:
        return float(np.clip(x, 0.0, 1.0)) if np.isfinite(x) else 0.0

    b_hi = clamp01((brightness - 800.0) / 2500.0)
    blue = clamp01((blue_dom - 0.30) / 0.25)
    large = clamp01((contrast_ratio - CONTRAST_RATIO_LO) / (CONTRAST_RATIO_HI - CONTRAST_RATIO_LO))
    smooth = clamp01(1.0 - (contrast_small / 400.0))
    size = clamp01((equiv_diam - 20.0) / 60.0)
    compact = clamp01((compactness - 0.4) / 0.5)
    return float(np.mean([b_hi, blue, large, smooth, size, compact]))


def features_from_chip(
    blue: np.ndarray,
    green: np.ndarray,
    red: np.ndarray,
    nir: np.ndarray,
    area_m2: float,
    compactness: float,
) -> dict[str, float]:
    """Compute the 16 building-chip S2 + shape features."""
    b, g, r, n = (arr.astype(np.float32).copy() for arr in (blue, green, red, nir))
    nodata = (b <= 0) & (g <= 0) & (r <= 0)
    n_pix = int((~nodata).sum())
    for arr in (b, g, r, n):
        arr[nodata] = np.nan

    def mean_valid(a: np.ndarray) -> float:
        m = np.isfinite(a)
        return float(np.mean(a[m])) if m.any() else float("nan")

    mb, mg, mr, mn = mean_valid(b), mean_valid(g), mean_valid(r), mean_valid(n)
    brightness = float(np.nanmean([mb, mg, mr])) if np.isfinite(mb) else float("nan")
    blue_dom = mb / (mb + mg + mr + 1e-6) if np.isfinite(mb) else float("nan")
    ndvi = (mn - mr) / (mn + mr + 1e-6) if np.isfinite(mn) and np.isfinite(mr) else float("nan")

    lum = 0.3 * r + 0.59 * g + 0.11 * b
    c_small = _nan_std(lum)
    c_large = _block_mean_std(lum)
    c_ratio = (c_large / (c_small + 1e-6)) if np.isfinite(c_small) and np.isfinite(c_large) else float("nan")
    equiv = float(2.0 * np.sqrt(max(area_m2, 0.0) / np.pi)) if np.isfinite(area_m2) else float("nan")
    nres = _fuzzy_nres(brightness, blue_dom, c_ratio, c_small, equiv, compactness)

    return {
        "s2_blue": mb,
        "s2_green": mg,
        "s2_red": mr,
        "s2_nir": mn,
        "s2_brightness": brightness,
        "s2_blue_dom": blue_dom,
        "s2_ndvi": ndvi,
        "s2_contrast_small": c_small,
        "s2_contrast_large": c_large,
        "s2_contrast_ratio": c_ratio,
        "fp_area_m2": float(area_m2),
        "fp_equiv_diam_m": equiv,
        "fp_compactness": float(compactness),
        "s2_nres_score": nres,
        "s2_n_pix": float(n_pix),
        "s2_ok": 1.0 if np.isfinite(mb) and n_pix >= 4 else 0.0,
    }


class FootprintS2Extractor(BaseS2Extractor):
    """Extracts 16 building-chip S2 + shape features per building and maps them onto tiles via `bidx`."""

    @property
    def feature_columns(self) -> tuple[str, ...]:
        return S2_FOOTPRINT_COLS

    def extract_region(
        self,
        region: str,
        tiles: pd.DataFrame,
        buildings: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        if buildings is None:
            raise ValueError("FootprintS2Extractor requires `buildings` DataFrame with wkt, area, compactness")
        if "bidx" not in tiles.columns:
            raise ValueError("FootprintS2Extractor requires `bidx` column on `tiles`")

        need = sorted(set(tiles["bidx"].astype(int)))
        with rasterio.open(self.mosaic_path(region)) as ds:
            rows = building_features(ds, buildings, need, label=region)

        per_bldg = pd.DataFrame.from_dict(rows, orient="index")[list(S2_FOOTPRINT_COLS)].astype(np.float32)
        joined = tiles[["bidx"]].join(per_bldg, on="bidx")[list(S2_FOOTPRINT_COLS)]
        joined.index = tiles.index
        return joined


def building_features(ds, buildings: pd.DataFrame, bidxs, label: str = "") -> dict[int, dict[str, float]]:
    """16 S2 + shape features for buildings `bidxs` (index labels of `buildings`: wkt in EPSG:4326, area, compactness),
    read from any open BGRN dataset `ds` (a region mosaic, or an in-memory chip with its geotransform)."""
    import sys
    import time

    trm = pyproj.Transformer.from_crs("EPSG:4326", ds.crs, always_xy=True)
    rows: dict[int, dict[str, float]] = {}
    t0, n_need = time.time(), len(bidxs)
    for i, bidx in enumerate(bidxs):
        if i and i % 20000 == 0:  # per-building loop can run for many minutes; keep it observable
            rate = i / (time.time() - t0)
            print(f"[footprint_s2] {label}: {i:,}/{n_need:,} buildings, {rate:.0f}/s, "
                  f"eta {(n_need - i) / rate / 60:.1f} min", file=sys.stderr, flush=True)
        row = buildings.loc[bidx]
        geom = shapely.from_wkt(row["wkt"])
        minx, miny, maxx, maxy = geom.bounds
        xs, ys = trm.transform([minx, maxx, minx, maxx], [miny, miny, maxy, maxy])
        rb = (min(xs), min(ys), max(xs), max(ys))
        win = from_bounds(*rb, transform=ds.transform)
        if win.width < 8 or win.height < 8:
            cx, cy = 0.5 * (rb[0] + rb[2]), 0.5 * (rb[1] + rb[3])
            pad = max(ds.res[0] * 8.0, 0.5 * (rb[2] - rb[0]), 0.5 * (rb[3] - rb[1]))
            win = from_bounds(cx - pad, cy - pad, cx + pad, cy + pad, transform=ds.transform)
        chip = ds.read(window=win, boundless=True, fill_value=0).astype(np.float32)
        area_m2 = float(row["area"])
        compact = float(row["compactness"])
        if (chip[2] > 0).sum() >= 4:
            rows[int(bidx)] = features_from_chip(chip[0], chip[1], chip[2], chip[3], area_m2, compact)
        else:
            equiv = float(2.0 * np.sqrt(max(area_m2, 0.0) / np.pi))
            empty = {k: float("nan") for k in S2_FOOTPRINT_COLS}
            empty.update(fp_area_m2=area_m2, fp_equiv_diam_m=equiv, fp_compactness=compact, s2_ok=0.0, s2_n_pix=0.0)
            rows[int(bidx)] = empty
    return rows
