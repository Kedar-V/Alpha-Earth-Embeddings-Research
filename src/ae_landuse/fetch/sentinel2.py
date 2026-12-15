"""Sentinel-2 L2A 10m BGRN mosaic fetcher via Element84 STAC."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.merge import merge
from rasterio.warp import transform_bounds
import requests

from ae_landuse.config import S2_DATETIME, STAC_URL
from ae_landuse.fetch.base import BaseFetcher


def s2_rasterio_env() -> rasterio.Env:
    return rasterio.Env(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        AWS_NO_SIGN_REQUEST="YES",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.TIF,.tiff",
        GDAL_HTTP_MAX_RETRY="3",
        GDAL_HTTP_RETRY_DELAY="2",
    )


class Sentinel2Fetcher(BaseFetcher):
    """Queries Element84 STAC and writes 4-band (B, G, R, NIR) 10m GeoTIFF mosaics."""

    def __init__(
        self,
        out_dir: Path,
        stac_url: str = STAC_URL,
        datetime_range: str = S2_DATETIME,
        max_cloud_pct: float = 20.0,
        max_scenes: int = 12,
        margin_deg: float = 0.005,
        max_retries: int = 4,
    ) -> None:
        super().__init__(out_dir=out_dir, max_retries=max_retries)
        self.stac_url = stac_url
        self.datetime_range = datetime_range
        self.max_cloud_pct = max_cloud_pct
        self.max_scenes = max_scenes
        self.margin_deg = margin_deg

    def target_path(self, region: str) -> Path:
        return self.out_dir / f"{region}_bgrn.tif"

    def select_scenes(self, bbox: list[float]) -> list[dict[str, Any]]:
        body = {
            "collections": ["sentinel-2-l2a"],
            "bbox": bbox,
            "datetime": self.datetime_range,
            "limit": 200,
            "query": {"eo:cloud_cover": {"lt": self.max_cloud_pct}},
            "sortby": [{"field": "properties.eo:cloud_cover", "direction": "asc"}],
        }
        resp = requests.post(self.stac_url, json=body, timeout=120)
        resp.raise_for_status()
        # Rank by cloud% + nodata%: 0%-cloud scenes are often orbit-edge slivers that are mostly
        # nodata, which left whole MGRS tiles empty (Jaipur came out 80% blank). Keep the best
        # `per_tile` scenes per MGRS tile so the runner-up fills any edge gaps in the merge.
        per_tile = 2
        by_tile: dict[str, list[dict[str, Any]]] = {}
        for feat in resp.json().get("features", []):
            props = feat.get("properties", {})
            assets = feat.get("assets", {})
            hrefs = {
                "blue": self._href(assets, ("blue", "B02")),
                "green": self._href(assets, ("green", "B03")),
                "red": self._href(assets, ("red", "B04")),
                "nir": self._href(assets, ("nir", "B08", "nir08")),
            }
            if not all(hrefs.values()):
                continue
            # Skip scenes exposing only requester-pays JPEG2000 bands; anonymous reads need COGs.
            if not all(str(h).lower().endswith((".tif", ".tiff")) for h in hrefs.values()):
                continue
            mgrs = str(props.get("grid:code") or props.get("mgrs:utm_zone"))
            cloud = float(props.get("eo:cloud_cover") or 0.0)
            nodata = float(props.get("s2:nodata_pixel_percentage") or 0.0)
            by_tile.setdefault(mgrs, []).append(
                {"id": feat["id"], "cloud": cloud, "nodata": nodata, "score": cloud + nodata, "hrefs": hrefs}
            )
        picked: list[dict[str, Any]] = []
        for scenes in by_tile.values():
            picked.extend(sorted(scenes, key=lambda s: s["score"])[:per_tile])
        # Best scenes first: rasterio.merge keeps the first valid pixel, later scenes only fill gaps.
        picked.sort(key=lambda s: s["score"])
        return picked[: max(self.max_scenes, per_tile * len(by_tile))]

    @staticmethod
    def _href(assets: dict[str, Any], keys: tuple[str, ...]) -> str | None:
        for k in keys:
            if k in assets and "href" in assets[k]:
                return assets[k]["href"]
        return None

    def fetch_region(self, region: str, bbox: tuple[float, float, float, float]) -> Path:
        x0, y0, x1, y1 = bbox
        padded = [x0 - self.margin_deg, y0 - self.margin_deg, x1 + self.margin_deg, y1 + self.margin_deg]
        scenes = self.select_scenes(padded)
        if not scenes:
            raise RuntimeError(f"No Sentinel-2 scenes found for {region} in {self.datetime_range}")

        band_names = ("blue", "green", "red", "nir")
        opened: dict[str, list[Any]] = {b: [] for b in band_names}
        crs = None
        dst = self.target_path(region)
        tmp = dst.with_suffix(".tmp.tif")

        with s2_rasterio_env():
            try:
                for sc in scenes:
                    ds_b = rasterio.open(sc["hrefs"]["blue"])
                    if crs is None:
                        crs = ds_b.crs
                    elif ds_b.crs != crs:
                        ds_b.close()
                        continue
                    opened["blue"].append(ds_b)
                    for b in ("green", "red", "nir"):
                        opened[b].append(rasterio.open(sc["hrefs"][b]))

                bounds = transform_bounds("EPSG:4326", crs, *padded)
                arrays = []
                out_transform = None
                for b in band_names:
                    mosaic, tr = merge(opened[b], bounds=bounds, res=10.0, nodata=0)
                    arrays.append(mosaic[0])
                    out_transform = tr
                stack = np.stack(arrays, axis=0)
                with rasterio.open(
                    tmp,
                    "w",
                    driver="GTiff",
                    height=stack.shape[1],
                    width=stack.shape[2],
                    count=4,
                    dtype=stack.dtype,
                    crs=crs,
                    transform=out_transform,
                    nodata=0,
                    tiled=True,
                    compress="deflate",
                ) as out:
                    out.write(stack)
                    out.descriptions = band_names
            finally:
                for lst in opened.values():
                    for ds in lst:
                        ds.close()

        tmp.replace(dst)
        return dst
