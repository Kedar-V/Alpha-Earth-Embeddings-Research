"""Download Kummu et al. gridded GDP per capita (admin-2, 2022) and HDI (2015) around every cohort city from the
public Earth Engine community-catalog assets, at native 5 arc-min resolution, then merge per indicator into one
GeoTIFF for eval.econ_report.sample_raster.

Usage: AE_LANDUSE_DATA_ROOT=... AE_LANDUSE_EMBEDDING=olmoearth PYTHONPATH=src \
       .venv/bin/python scripts/fetch_econ_gee.py <out_dir> target_USA_v1 target_IND_v1 target_AFRICA_v1
Resumable: per-city files already present are skipped. Writes <out_dir>/manifest.csv, progress.json, job.log.
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from pathlib import Path

import ee
import numpy as np
import pandas as pd

from ae_landuse.config import PathsConfig
from ae_landuse.eval import target_cohort
from ae_landuse.eval.econ_report import tile_lonlat

ASSETS = {
    "gdppc": ("projects/sat-io/open-datasets/GRIDDED_HDI_GDP/adm2_gdp_perCapita_1990_2022", "PPP_2022"),
    "hdi": ("projects/sat-io/open-datasets/GRIDDED_HDI_GDP/HDI_1990_2015_v2", "b26"),  # b1 = 1990 -> b26 = 2015
}
NATIVE = [1 / 12, 0, -180, 0, -1 / 12, 90]
BUFFER_DEG = 0.25


def main(out: Path, cohorts: list[str]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "job.log", "a")

    def say(m: str) -> None:
        line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {m}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    cred = json.load(open(os.path.expanduser("~/.config/earthengine/credentials")))
    ee.Initialize(project=cred["project"])
    paths = PathsConfig().resolved()
    root = target_cohort.cohorts_root(paths)
    boxes = {}
    for c in cohorts:
        t = target_cohort.load(root / c)[["region", "utm_x", "utm_y"]]
        lon, lat = tile_lonlat(t, paths)
        for r, idx in t.groupby("region").indices.items():
            boxes[r] = (float(lon[idx].min()) - BUFFER_DEG, float(lat[idx].min()) - BUFFER_DEG,
                        float(lon[idx].max()) + BUFFER_DEG, float(lat[idx].max()) + BUFFER_DEG)
    jobs = [(k, r) for k in ASSETS for r in sorted(boxes)]
    say(f"start: {len(boxes)} cities x {len(ASSETS)} indicators = {len(jobs)} downloads -> {out}")
    rows, done, failed = [], 0, 0
    for i, (k, r) in enumerate(jobs):
        dst = out / k / f"{r}.tif"
        dst.parent.mkdir(exist_ok=True)
        status, err = "exists", ""
        if not (dst.exists() and dst.stat().st_size > 0):
            asset, band = ASSETS[k]
            for attempt in range(4):
                try:
                    url = ee.Image(asset).select(band).getDownloadURL({
                        "region": ee.Geometry.Rectangle(list(boxes[r]), proj="EPSG:4326", geodesic=False),
                        "crs": "EPSG:4326", "crs_transform": NATIVE, "format": "GEO_TIFF"})
                    tmp = dst.with_suffix(".tmp")
                    with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as fh:
                        fh.write(resp.read())
                    tmp.replace(dst)
                    status, err = "done", ""
                    break
                except Exception as e:  # transient EE / network errors: back off and retry
                    status, err = "failed", f"{type(e).__name__}: {str(e)[:200]}"
                    time.sleep(2 ** attempt)
        done += status != "failed"
        failed += status == "failed"
        rows.append({"indicator": k, "region": r, "status": status, "bytes": dst.stat().st_size if dst.exists() else 0,
                     "error": err})
        pd.DataFrame(rows).to_csv(out / "manifest.csv", index=False)
        (out / "progress.tmp").write_text(json.dumps({"stage": "download", "completed": i + 1, "total": len(jobs),
                                                      "ok": done, "failed": failed,
                                                      "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S")}))
        (out / "progress.tmp").replace(out / "progress.json")
        if status == "failed":
            say(f"FAILED {k} {r}: {err}")
    say(f"downloads: ok={done} failed={failed}")
    if failed:
        raise SystemExit(1)

    import rasterio
    from rasterio.merge import merge

    for k in ASSETS:
        srcs = [rasterio.open(p) for p in sorted((out / k).glob("*.tif"))]
        arr, tr = merge(srcs, nodata=np.nan)
        prof = srcs[0].profile | {"height": arr.shape[1], "width": arr.shape[2], "transform": tr, "nodata": np.nan,
                                  "count": 1, "dtype": "float32", "compress": "deflate"}
        for s in srcs:
            s.close()
        dst = out / f"{k}_merged.tif"
        with rasterio.open(dst.with_suffix(".tmp.tif"), "w", **prof) as d:
            d.write(arr[:1].astype("float32"))
        dst.with_suffix(".tmp.tif").replace(dst)
        v = arr[0][np.isfinite(arr[0])]
        say(f"merged {k}: {dst} shape={arr.shape[1:]} finite={v.size} range=[{v.min():.3f}, {v.max():.3f}]")
    (out / "DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S"))
    say("done")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:])
