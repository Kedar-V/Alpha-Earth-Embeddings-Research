"""AlphaEarth Foundations (AEF) 64-band 10m COG raster fetcher and dequantizer."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyproj
import rasterio
import rasterio.windows
from rasterio.transform import from_origin

from ae_landuse.config import AE_BANDS
from ae_landuse.fetch.base import BaseFetcher

GDAL_ENV = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.TIF,.tiff",
    "GDAL_HTTP_MAX_RETRY": "3",
    "GDAL_HTTP_RETRY_DELAY": "2",
}


def dequantize_aef(values: np.ndarray) -> np.ndarray:
    """Convert int8 AEF COG values to float32 embeddings in [-1, 1]."""
    v = values.astype(np.float32)
    return ((v / 127.5) ** 2) * np.sign(v)


def gs_to_https(uri: str) -> str:
    if uri.startswith("gs://"):
        return uri.replace("gs://", "https://storage.googleapis.com/", 1)
    if uri.startswith("s3://us-west-2.opendata.source.coop/"):
        return uri.replace("s3://us-west-2.opendata.source.coop/", "https://data.source.coop/", 1)
    return uri


def utm_crs_for_bbox(bbox: tuple[float, float, float, float]) -> str:
    lon = 0.5 * (bbox[0] + bbox[2])
    lat = 0.5 * (bbox[1] + bbox[3])
    zone = int((lon + 180.0) // 6.0) + 1
    epsg = (32600 if lat >= 0 else 32700) + zone
    return f"EPSG:{epsg}"


class AlphaEarthFetcher(BaseFetcher):
    """Builds north-up int8 64-band GeoTIFF mosaics for each study region."""

    def __init__(
        self,
        out_dir: Path,
        index_path: Path,
        margin_m: float = 300.0,
        max_retries: int = 4,
    ) -> None:
        super().__init__(out_dir=out_dir, max_retries=max_retries)
        self.index_path = Path(index_path)
        self.margin_m = margin_m
        self._index: pd.DataFrame | None = None

    def _load_index(self) -> pd.DataFrame:
        if self._index is None:
            if not self.index_path.exists():
                raise FileNotFoundError(f"Missing AEF tile index parquet: {self.index_path}")
            self._index = pd.read_parquet(self.index_path)
        return self._index

    def target_path(self, region: str) -> Path:
        return self.out_dir / f"{region}.tif"

    def fetch_region(self, region: str, bbox: tuple[float, float, float, float]) -> Path:
        idx = self._load_index()
        crs = utm_crs_for_bbox(bbox)
        x0, y0, x1, y1 = bbox
        tr = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        xs, ys = tr.transform([x0, x0, x1, x1], [y0, y1, y0, y1])

        ux0 = float(np.floor((min(xs) - self.margin_m) / 10.0) * 10.0)
        ux1 = float(np.ceil((max(xs) + self.margin_m) / 10.0) * 10.0)
        uy0 = float(np.floor((min(ys) - self.margin_m) / 10.0) * 10.0)
        uy1 = float(np.ceil((max(ys) + self.margin_m) / 10.0) * 10.0)

        width, height = int((ux1 - ux0) / 10.0), int((uy1 - uy0) / 10.0)
        arr = np.full((64, height, width), -128, dtype=np.int8)
        transform = from_origin(ux0, uy1, 10.0, 10.0)

        tiles = idx[
            (idx.crs == crs)
            & (idx.utm_west < ux1)
            & (idx.utm_east > ux0)
            & (idx.utm_south < uy1)
            & (idx.utm_north > uy0)
        ]
        if tiles.empty:
            raise RuntimeError(f"No AEF index tiles overlap {region} ({crs})")

        for row in tiles.itertuples():
            with rasterio.Env(**GDAL_ENV), rasterio.open(gs_to_https(row.path)) as src:
                ox0, ox1 = max(ux0, row.utm_west), min(ux1, row.utm_east)
                oy0, oy1 = max(uy0, row.utm_south), min(uy1, row.utm_north)
                c0, c1 = int((ox0 - ux0) / 10.0), int((ox1 - ux0) / 10.0)
                r0, r1 = int((uy1 - oy1) / 10.0), int((uy1 - oy0) / 10.0)
                cx = ux0 + (np.arange(c0, c1) + 0.5) * 10.0
                cy = uy1 - (np.arange(r0, r1) + 0.5) * 10.0
                inv = ~src.transform
                sc, _ = inv * (cx, np.full_like(cx, cy[0]))
                _, sr = inv * (np.full_like(cy, cx[0]), cy)
                sc = np.floor(sc).astype(int)
                sr = np.floor(sr).astype(int)
                okc = (sc >= 0) & (sc < src.width)
                okr = (sr >= 0) & (sr < src.height)
                if not (okc.any() and okr.any()):
                    continue
                win = rasterio.windows.Window(
                    int(sc[okc].min()),
                    int(sr[okr].min()),
                    int(sc[okc].max() - sc[okc].min() + 1),
                    int(sr[okr].max() - sr[okr].min() + 1),
                )
                raw = src.read(window=win)
                sub = raw[:, (sr[okr] - win.row_off)[:, None], (sc[okc] - win.col_off)[None, :]]
                arr[:, (np.arange(r0, r1)[okr])[:, None], (np.arange(c0, c1)[okc])[None, :]] = sub

        dst = self.target_path(region)
        tmp = dst.with_suffix(".tmp.tif")
        with rasterio.open(
            tmp,
            "w",
            driver="GTiff",
            width=width,
            height=height,
            count=64,
            dtype="int8",
            crs=crs,
            transform=transform,
            nodata=-128,
            tiled=True,
            blockxsize=256,
            blockysize=256,
            compress="deflate",
        ) as out:
            out.write(arr)
            out.descriptions = AE_BANDS
        tmp.replace(dst)
        return dst
