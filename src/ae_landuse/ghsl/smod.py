"""GHSL SMOD (Degree of Urbanisation) tagger for footprints and 10m tiles."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pyproj
import rasterio

from ae_landuse.config import MOLLWEIDE_CRS

DEFAULT_SMOD_PATH = Path("pipeline_data/raw/ghsl/smod/GHS_SMOD_E2025_GLOBE_R2023A_54009_1000_V2_0.tif")

SMOD_L2_NAMES: dict[int, str] = {
    30: "urban_centre",
    23: "dense_urban_cluster",
    22: "semi_dense_urban_cluster",
    21: "suburban_peri_urban",
    13: "rural_cluster",
    12: "low_density_rural",
    11: "very_low_density_rural",
    10: "water",
}

SMOD_L1_NAMES: dict[int, str] = {
    30: "urban",
    23: "semi_urban",
    22: "semi_urban",
    21: "semi_urban",
    13: "rural",
    12: "rural",
    11: "rural",
    10: "water",
}


class SMODTagger:
    """Fast vectorized GHSL SMOD sampler mapping coordinates to L2 codes and L1 urban/semi-urban/rural tags."""

    def __init__(self, smod_tif: Path = DEFAULT_SMOD_PATH) -> None:
        self.smod_tif = Path(smod_tif)
        if not self.smod_tif.exists():
            raise FileNotFoundError(f"GHSL SMOD raster not found: {self.smod_tif}")
        with rasterio.open(self.smod_tif) as src:
            self._arr = src.read(1)
            self._transform = src.transform
            self._height, self._width = src.height, src.width
            self._nodata = src.nodata

    def tag_points(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        src_crs: str = "EPSG:4326",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(smod_code, smod_l1, smod_l2)` arrays for input coordinates in `src_crs`."""
        tr = pyproj.Transformer.from_crs(src_crs, MOLLWEIDE_CRS, always_xy=True)
        mx, my = tr.transform(np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64))

        inv = ~self._transform
        cols_f, rows_f = inv * (mx, my)
        cols = np.floor(cols_f).astype(np.int64)
        rows = np.floor(rows_f).astype(np.int64)
        valid = (rows >= 0) & (rows < self._height) & (cols >= 0) & (cols < self._width)

        codes = np.zeros(len(xs), dtype=np.int16)
        codes[valid] = self._arr[rows[valid], cols[valid]].astype(np.int16)
        if self._nodata is not None:
            codes[codes == int(self._nodata)] = 0

        l1 = np.array([SMOD_L1_NAMES.get(int(c), "unknown") for c in codes], dtype=object)
        l2 = np.array([SMOD_L2_NAMES.get(int(c), "unknown") for c in codes], dtype=object)
        return codes, l1, l2
