"""Windowed ("chip") fetch of AlphaEarth + Sentinel-2 around sparse labelled tiles (eval-only domains).

Some target boxes are huge and sparse (e.g. NGA_ABUJA: 300 x 300 km holding 28k labelled tiles), so instead
of one raster per region we fetch fixed-size chips:

  * A chip is one occupied `cell_m` x `cell_m` UTM cell (in the region's CRS from boxes.json) plus a
    `margin_m` border (>= 200 m rings + 80 m ViT patch), i.e. (cell_m + 2*margin_m) / 10 pixels square.
    Every labelled tile belongs to exactly one chip (the cell containing it) and sits >= margin_m inside it.
  * AE chips: int8 (64, S, S), nearest-sampled at the chip's 10 m pixel centres from whichever AEF COG
    tiles cover them (any UTM zone; centres are reprojected, so chips across zone boundaries are exact).
  * S2 chips: uint16 (4, S, S) BGRN, the per-pixel first valid value over scenes ranked by cloud + nodata %
    (2018, lowest cloud first), each scene warped into the region CRS on the chip grid.

Layout (all atomic, resumable; existing chips are skipped):
  pipeline_data/raw/chips/<region>/chips.parquet        chip_id, cx, cy, x0, y1 (UTM top-left), size_px, crs, n_tiles
  pipeline_data/raw/chips/<region>/ae/<chip_id>.npy     int8  (64, S, S)
  pipeline_data/raw/chips/<region>/s2/<chip_id>.npy     uint16 (4, S, S)
"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyproj
import rasterio
import requests
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window

from ae_landuse.fetch.alphaearth import GDAL_ENV, gs_to_https
from ae_landuse.fetch.sentinel2 import s2_rasterio_env

CELL_M = 2000.0
MARGIN_M = 300.0
PIX_M = 10.0
S2_BANDS = ("blue", "green", "red", "nir")


def chip_size_px(cell_m: float = CELL_M, margin_m: float = MARGIN_M) -> int:
    return int(round((cell_m + 2 * margin_m) / PIX_M))


def chips_dir(data_root: Path, region: str) -> Path:
    return Path(data_root) / "raw" / "chips" / region


def plan_chips(region: str, tiles: pd.DataFrame, crs: str, cell_m: float = CELL_M, margin_m: float = MARGIN_M) -> pd.DataFrame:
    """One chip per occupied cell. `tiles` has utm_x/utm_y (tile centres) in `crs`."""
    cx = np.floor(tiles["utm_x"].to_numpy() / cell_m).astype(np.int64)
    cy = np.floor(tiles["utm_y"].to_numpy() / cell_m).astype(np.int64)
    cells = pd.DataFrame({"cx": cx, "cy": cy}).value_counts().rename("n_tiles").reset_index().sort_values(["cy", "cx"])
    cells["chip_id"] = [f"{region}__{a}_{b}" for a, b in zip(cells["cx"], cells["cy"])]
    cells["x0"] = cells["cx"] * cell_m - margin_m
    cells["y1"] = (cells["cy"] + 1) * cell_m + margin_m
    cells["size_px"] = chip_size_px(cell_m, margin_m)
    cells["crs"] = crs
    cells["region"] = region
    return cells[["chip_id", "region", "cx", "cy", "x0", "y1", "size_px", "crs", "n_tiles"]].reset_index(drop=True)


def chip_of_tiles(tiles: pd.DataFrame, region: str, cell_m: float = CELL_M) -> pd.Series:
    cx = np.floor(tiles["utm_x"].to_numpy() / cell_m).astype(np.int64)
    cy = np.floor(tiles["utm_y"].to_numpy() / cell_m).astype(np.int64)
    return pd.Series([f"{region}__{a}_{b}" for a, b in zip(cx, cy)], index=tiles.index)


def chip_wgs84_bounds(chip: Any) -> tuple[float, float, float, float]:
    s = chip.size_px * PIX_M
    tr = pyproj.Transformer.from_crs(chip.crs, "EPSG:4326", always_xy=True)
    xs = [chip.x0, chip.x0 + s, chip.x0, chip.x0 + s]
    ys = [chip.y1, chip.y1, chip.y1 - s, chip.y1 - s]
    lon, lat = tr.transform(xs, ys)
    return min(lon), min(lat), max(lon), max(lat)


def _atomic_npy(arr: np.ndarray, dst: Path) -> None:
    tmp = dst.with_name(dst.stem + ".tmp.npy")
    np.save(tmp, arr)
    tmp.replace(dst)


# --------------------------------------------------------------------------- AlphaEarth
class AEChipFetcher:
    """Nearest-samples AEF COG tiles at chip pixel centres. One dataset cache per thread."""

    def __init__(self, index: pd.DataFrame, max_retries: int = 4) -> None:
        self.index = index
        self.max_retries = max_retries
        self._local = threading.local()

    def _open(self, path: str):
        cache = getattr(self._local, "ds", None)
        if cache is None:
            cache = self._local.ds = {}
        if path not in cache:
            if len(cache) > 8:
                for ds in cache.values():
                    ds.close()
                cache.clear()
            with rasterio.Env(**GDAL_ENV):
                cache[path] = rasterio.open(gs_to_https(path))
        return cache[path]

    def fetch(self, chip: Any) -> tuple[np.ndarray, dict[str, Any]]:
        S = int(chip.size_px)
        w, s, e, n = chip_wgs84_bounds(chip)
        cand = self.index[(self.index.wgs84_west < e) & (self.index.wgs84_east > w)
                          & (self.index.wgs84_south < n) & (self.index.wgs84_north > s)]
        out = np.full((64, S, S), -128, dtype=np.int8)
        filled = np.zeros((S, S), dtype=bool)
        gx = chip.x0 + (np.arange(S) + 0.5) * PIX_M
        gy = chip.y1 - (np.arange(S) + 0.5) * PIX_M
        X, Y = np.meshgrid(gx, gy)
        # Prefer tiles in the chip's own CRS (no reprojection), then the rest.
        cand = cand.assign(same=(cand.crs == chip.crs)).sort_values("same", ascending=False)
        for row in cand.itertuples():
            if filled.all():
                break
            if row.crs == chip.crs:
                tx, ty = X, Y
            else:
                tx, ty = pyproj.Transformer.from_crs(chip.crs, row.crs, always_xy=True).transform(X, Y)
            inside = (~filled) & (tx >= row.utm_west) & (tx < row.utm_east) & (ty > row.utm_south) & (ty <= row.utm_north)
            if not inside.any():
                continue
            for attempt in range(self.max_retries):
                try:
                    src = self._open(row.path)
                    inv = ~src.transform
                    sc, sr = inv * (tx[inside], ty[inside])
                    sc, sr = np.floor(sc).astype(np.int64), np.floor(sr).astype(np.int64)
                    ok = (sc >= 0) & (sc < src.width) & (sr >= 0) & (sr < src.height)
                    if not ok.any():
                        break
                    c0, r0 = int(sc[ok].min()), int(sr[ok].min())
                    win = Window(c0, r0, int(sc[ok].max()) - c0 + 1, int(sr[ok].max()) - r0 + 1)
                    with rasterio.Env(**GDAL_ENV):
                        raw = src.read(window=win)
                    ii, jj = np.nonzero(inside)
                    ii, jj = ii[ok], jj[ok]
                    out[:, ii, jj] = raw[:, sr[ok] - r0, sc[ok] - c0]
                    filled[ii, jj] = True
                    break
                except Exception:  # noqa: BLE001 - transient HTTP / GDAL errors
                    cache = getattr(self._local, "ds", {})
                    if row.path in cache:
                        cache.pop(row.path).close()
                    if attempt == self.max_retries - 1:
                        raise
                    time.sleep(2 ** attempt + np.random.rand())
        valid = float((out[0] != -128).mean())
        return out, {"n_src_tiles": int(len(cand)), "valid_frac": round(valid, 4)}


# --------------------------------------------------------------------------- Sentinel-2
def search_s2(bbox: tuple[float, float, float, float], stac_url: str, datetime_range: str, max_cloud: float = 20.0,
              limit: int = 200) -> list[dict[str, Any]]:
    """COG scenes intersecting bbox (lowest cloud first), each with its data-footprint polygon.

    Per-chip scene choice happens in S2ChipFetcher.fetch from the footprints. Ranking by tile-level nodata %
    is wrong near swath edges: the orbit that covers a chip can be the one that is mostly nodata tile-wide.
    """
    body = {"collections": ["sentinel-2-l2a"], "bbox": list(bbox), "datetime": datetime_range, "limit": limit,
            "query": {"eo:cloud_cover": {"lt": max_cloud}}, "sortby": [{"field": "properties.eo:cloud_cover", "direction": "asc"}]}
    for attempt in range(5):
        try:
            resp = requests.post(stac_url, json=body, timeout=120)
            resp.raise_for_status()
            break
        except Exception:  # noqa: BLE001
            if attempt == 4:
                raise
            time.sleep(2 ** attempt + np.random.rand())
    from shapely.geometry import shape

    picked: list[dict[str, Any]] = []
    for feat in resp.json().get("features", []):
        props, assets = feat.get("properties", {}), feat.get("assets", {})
        hrefs = {}
        for b, keys in {"blue": ("blue", "B02"), "green": ("green", "B03"), "red": ("red", "B04"), "nir": ("nir", "B08", "nir08")}.items():
            hrefs[b] = next((assets[k]["href"] for k in keys if k in assets and "href" in assets[k]), None)
        if not all(hrefs.values()) or not all(str(h).lower().endswith((".tif", ".tiff")) for h in hrefs.values()):
            continue
        picked.append({"id": feat["id"], "cloud": float(props.get("eo:cloud_cover") or 0.0), "bbox": feat.get("bbox"),
                       "geom": shape(feat["geometry"]) if feat.get("geometry") else None, "hrefs": hrefs,
                       "date": props.get("datetime")})
    return sorted(picked, key=lambda s: s["cloud"])


class S2ChipFetcher:
    """First-valid composite of ranked scenes, each warped into the chip grid (region CRS, 10 m, nearest)."""

    def __init__(self, max_retries: int = 4) -> None:
        self.max_retries = max_retries
        self._local = threading.local()

    def _open(self, href: str):
        cache = getattr(self._local, "ds", None)
        if cache is None:
            cache = self._local.ds = {}
        if href not in cache:
            if len(cache) > 32:
                for ds in cache.values():
                    ds.close()
                cache.clear()
            cache[href] = rasterio.open(href)
        return cache[href]

    def fetch(self, chip: Any, scenes: list[dict[str, Any]]) -> tuple[np.ndarray, dict[str, Any]]:
        S = int(chip.size_px)
        w, s, e, n = chip_wgs84_bounds(chip)
        out = np.zeros((4, S, S), dtype=np.uint16)
        filled = np.zeros((S, S), dtype=bool)
        dst_tr = rasterio.transform.from_origin(chip.x0, chip.y1, PIX_M, PIX_M)
        used = 0
        from shapely.geometry import box

        cbox = box(w, s, e, n)
        cand = [sc for sc in scenes if sc.get("geom") is None or sc["geom"].intersects(cbox)]
        # Scenes whose data footprint fully covers the chip first, then partial ones; lowest cloud first in each.
        cand.sort(key=lambda sc: (not (sc.get("geom") is not None and sc["geom"].contains(cbox)), sc["cloud"]))
        with s2_rasterio_env():
            for sc in cand[:12]:
                if filled.all():
                    break
                for attempt in range(self.max_retries):
                    try:
                        bands = []
                        for b in S2_BANDS:
                            src = self._open(sc["hrefs"][b])
                            with WarpedVRT(src, crs=chip.crs, transform=dst_tr, width=S, height=S,
                                           resampling=Resampling.nearest, nodata=0) as vrt:
                                bands.append(vrt.read(1))
                        arr = np.stack(bands)
                        new = (~filled) & (arr != 0).all(axis=0)
                        if new.any():
                            out[:, new] = arr[:, new]
                            filled |= new
                            used += 1
                        break
                    except Exception:  # noqa: BLE001
                        cache = getattr(self._local, "ds", {})
                        for b in S2_BANDS:
                            if sc["hrefs"][b] in cache:
                                cache.pop(sc["hrefs"][b]).close()
                        if attempt == self.max_retries - 1:
                            raise
                        time.sleep(2 ** attempt + np.random.rand())
        return out, {"scenes_used": used, "valid_frac": round(float(filled.mean()), 4)}


def save_chip(arr: np.ndarray, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    _atomic_npy(arr, dst)
