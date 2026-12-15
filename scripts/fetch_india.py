"""Fetch Overture / AlphaEarth / Sentinel-2 for the 10 India cities (60x60 km boxes) into pipeline_data/raw (cache)."""
from __future__ import annotations

import argparse
import math
import urllib.request
from pathlib import Path

import pandas as pd

from ae_landuse.config import PathsConfig
from ae_landuse.fetch import AlphaEarthFetcher, OvertureFetcher, Sentinel2Fetcher
from ae_landuse.run_context import RunContext

# India S2 window: full 2018 (same year as US + GHSL 2018). The US Jun-Sep window is India's
# monsoon, where <20%-cloud scenes are too rare to cover the box (Bengaluru came out 80% empty).
INDIA_S2_DATETIME = "2018-01-01T00:00:00Z/2018-12-31T23:59:59Z"
AEF_GLOBAL_INDEX = "https://data.source.coop/tge-labs/aef/v1/annual/aef_index.parquet"
CITIES = {
    "IND_AHMEDABAD": (23.0225, 72.5714), "IND_BENGALURU": (12.9716, 77.5946),
    "IND_CHENNAI": (13.0827, 80.2707), "IND_DELHI": (28.6139, 77.2090),
    "IND_HYDERABAD": (17.3850, 78.4867), "IND_JAIPUR": (26.9124, 75.7873),
    "IND_KOLKATA": (22.5726, 88.3639), "IND_LUCKNOW": (26.8467, 80.9462),
    "IND_MUMBAI": (19.0760, 72.8777), "IND_PUNE": (18.5204, 73.8567),
}


def box(lat: float, lon: float, r_km: float = 30.0) -> tuple[float, float, float, float]:
    dlat = r_km / 111.32
    dlon = r_km / (111.32 * math.cos(math.radians(lat)))
    return (lon - dlon, lat - dlat, lon + dlon, lat + dlat)


def build_india_index(dst: Path, boxes: dict) -> Path:
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    raw = dst.with_name("aef_index_global_2024.parquet")
    if not raw.exists():
        tmp = raw.with_suffix(".part")
        urllib.request.urlretrieve(AEF_GLOBAL_INDEX, tmp)
        tmp.replace(raw)
    idx = pd.read_parquet(raw)
    idx = idx[idx.year == 2024]
    keep = pd.Series(False, index=idx.index)
    for x0, y0, x1, y1 in boxes.values():
        keep |= (idx.wgs84_west < x1 + 0.1) & (idx.wgs84_east > x0 - 0.1) & (idx.wgs84_south < y1 + 0.1) & (idx.wgs84_north > y0 - 0.1)
    idx = idx[keep]
    tmp = dst.with_suffix(".tmp")
    idx.to_parquet(tmp)
    tmp.replace(dst)
    return dst


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default="overture,ae,s2")
    ap.add_argument("--regions", default=",".join(CITIES))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--s2-datetime", default=INDIA_S2_DATETIME)
    a = ap.parse_args()
    paths = PathsConfig().resolved()
    boxes = {r: box(*CITIES[r]) for r in a.regions.split(",")}
    src = {s.strip() for s in a.sources.split(",")}
    ctx = RunContext(base_dir=paths.outputs_dir / "fetch_india", launch_meta={"sources": sorted(src), "regions": list(boxes)})
    with ctx:
        if "overture" in src:
            OvertureFetcher(paths.overture_dir).fetch_all(boxes, ctx=ctx, force=a.force)
        if "ae" in src:
            idx = build_india_index(paths.ae_index_path.with_name("aef_index_2024_india.parquet"), boxes)
            AlphaEarthFetcher(paths.ae_rasters_dir, idx).fetch_all(boxes, ctx=ctx, force=a.force)
        if "s2" in src:
            Sentinel2Fetcher(paths.s2_mosaics_dir, datetime_range=a.s2_datetime).fetch_all(boxes, ctx=ctx, force=a.force)
        ctx.mark_done({"sources": sorted(src), "regions": list(boxes)})


if __name__ == "__main__":
    main()
