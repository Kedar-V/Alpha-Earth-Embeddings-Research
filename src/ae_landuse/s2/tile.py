"""Tile-centric Sentinel-2 extractor (10 features: centre pixel + 50m window, no footprint)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from ae_landuse.config import S2_TILE_COLS
from ae_landuse.s2.base import BaseS2Extractor


class TileS2Extractor(BaseS2Extractor):
    """Extracts 7 centre-pixel and 3 50m-window features per 10m tile (leak-free for 2-way & 3-way)."""

    def __init__(self, mosaics_dir: Path, window_radius_px: int = 2) -> None:
        super().__init__(mosaics_dir=mosaics_dir)
        self.window_radius_px = window_radius_px

    @property
    def feature_columns(self) -> tuple[str, ...]:
        return S2_TILE_COLS

    def extract_from_array(
        self,
        raw_bgrn: np.ndarray,
        rows: np.ndarray,
        cols: np.ndarray,
    ) -> pd.DataFrame:
        """Vectorized extraction from a (4, H, W) BGRN array at integer (rows, cols)."""
        _, height, width = raw_bgrn.shape
        b, g, r, n = (raw_bgrn[i].astype(np.float64) for i in range(4))
        nodata = (b <= 0) & (g <= 0) & (r <= 0)
        for band in (b, g, r, n):
            band[nodata] = np.nan
        lum = 0.3 * r + 0.59 * g + 0.11 * b

        inb = (cols >= 0) & (cols < width) & (rows >= 0) & (rows < height)
        cc = np.clip(cols, 0, width - 1)
        rr = np.clip(rows, 0, height - 1)

        cb = np.where(inb, b[rr, cc], np.nan)
        cg = np.where(inb, g[rr, cc], np.nan)
        cr = np.where(inb, r[rr, cc], np.nan)
        cn = np.where(inb, n[rr, cc], np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            c_bright = np.nanmean(np.vstack([cb, cg, cr]), axis=0)
            c_blue = cb / (cb + cg + cr + 1e-6)
            c_ndvi = (cn - cr) / (cn + cr + 1e-6)

        rad = self.window_radius_px
        bp = np.pad(b, rad, constant_values=np.nan)
        gp = np.pad(g, rad, constant_values=np.nan)
        rp = np.pad(r, rad, constant_values=np.nan)
        np_ = np.pad(n, rad, constant_values=np.nan)
        lp = np.pad(lum, rad, constant_values=np.nan)

        n_tiles = len(rows)
        sb = np.zeros(n_tiles)
        sg = np.zeros(n_tiles)
        sr = np.zeros(n_tiles)
        sn = np.zeros(n_tiles)
        sl = np.zeros(n_tiles)
        sl2 = np.zeros(n_tiles)
        cnt = np.zeros(n_tiles)

        for dr in range(-rad, rad + 1):
            for dc in range(-rad, rad + 1):
                ir, ic = rr + rad + dr, cc + rad + dc
                vl = lp[ir, ic]
                ok = np.isfinite(vl)
                cnt += ok
                sb += np.where(ok, bp[ir, ic], 0.0)
                sg += np.where(ok, gp[ir, ic], 0.0)
                sr += np.where(ok, rp[ir, ic], 0.0)
                sn += np.where(np.isfinite(np_[ir, ic]), np_[ir, ic], 0.0)
                sl += np.where(ok, vl, 0.0)
                sl2 += np.where(ok, vl * vl, 0.0)

        with np.errstate(invalid="ignore", divide="ignore"):
            denom = np.where((cnt >= 4) & inb, cnt, np.nan)
            wb, wg, wr, wn = sb / denom, sg / denom, sr / denom, sn / denom
            w_bright = (wb + wg + wr) / 3.0
            w_ndvi = (wn - wr) / (wn + wr + 1e-6)
            w_mean = sl / denom
            w_contrast = np.sqrt(np.maximum(sl2 / denom - w_mean * w_mean, 0.0))

        return pd.DataFrame(
            {
                "s2t_c_blue": cb.astype(np.float32),
                "s2t_c_green": cg.astype(np.float32),
                "s2t_c_red": cr.astype(np.float32),
                "s2t_c_nir": cn.astype(np.float32),
                "s2t_c_brightness": c_bright.astype(np.float32),
                "s2t_c_blue_dom": c_blue.astype(np.float32),
                "s2t_c_ndvi": c_ndvi.astype(np.float32),
                "s2t_w_brightness": w_bright.astype(np.float32),
                "s2t_w_ndvi": w_ndvi.astype(np.float32),
                "s2t_w_contrast_small": w_contrast.astype(np.float32),
            }
        )

    def extract_region(
        self,
        region: str,
        tiles: pd.DataFrame,
        buildings: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        with rasterio.open(self.mosaic_path(region)) as ds:
            raw = ds.read().astype(np.float32)
            tr = ds.transform
        ux = tiles["utm_x"].to_numpy(np.float64)
        uy = tiles["utm_y"].to_numpy(np.float64)
        cols = np.floor((ux - tr.c) / 10.0).astype(int)
        rows = np.floor((tr.f - uy) / 10.0).astype(int)
        feats = self.extract_from_array(raw, rows=rows, cols=cols)
        feats.index = tiles.index
        return feats
