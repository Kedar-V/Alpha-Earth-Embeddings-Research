"""Download US Census ACS 2014-2018 5-year census-tract median household income (table B19013) with tract
boundaries for every US cohort city, from the keyless Census TIGER/ACS geodatabases, and write one GeoParquet of
tracts (GEOID, income_usd, geometry in EPSG:4326) for eval.econ_report.sample_tracts.

Usage: AE_LANDUSE_DATA_ROOT=... AE_LANDUSE_EMBEDDING=olmoearth PYTHONPATH=src \
       .venv/bin/python scripts/fetch_acs_income.py <out_dir> target_USA_v1
Resumable: state archives already present are skipped. Writes <out_dir>/manifest.csv, progress.json, job.log.
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pyogrio
from shapely.geometry import box

from ae_landuse.config import PathsConfig
from ae_landuse.eval import target_cohort
from ae_landuse.eval.econ_report import tile_lonlat

STATES_URL = "https://www2.census.gov/geo/tiger/GENZ2018/shp/cb_2018_us_state_20m.zip"
GDB_URL = "https://www2.census.gov/geo/tiger/TIGER_DP/2018ACS/ACS_2018_5YR_TRACT_{fips}.gdb.zip"
BUFFER_DEG = 0.05


def _get(url: str, dst: Path, say) -> None:
    for attempt in range(4):
        try:
            tmp = dst.with_suffix(dst.suffix + ".tmp")
            with urllib.request.urlopen(url, timeout=600) as resp, open(tmp, "wb") as fh:
                while chunk := resp.read(1 << 22):
                    fh.write(chunk)
            tmp.replace(dst)
            return
        except Exception as e:  # transient network errors: back off and retry
            say(f"retry {attempt + 1}/4 {url}: {type(e).__name__}: {str(e)[:200]}")
            time.sleep(2 ** attempt * 5)
    raise RuntimeError(f"download failed: {url}")


def main(out: Path, cohorts: list[str]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "job.log", "a")

    def say(m: str) -> None:
        line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {m}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    def progress(**kw) -> None:
        tmp = out / "progress.tmp"
        tmp.write_text(json.dumps({"updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), **kw}, indent=2) + "\n")
        tmp.replace(out / "progress.json")

    t0 = time.time()
    paths = PathsConfig().resolved()
    root = target_cohort.cohorts_root(paths)
    boxes = {}
    for c in cohorts:
        t = target_cohort.load(root / c)[["region", "utm_x", "utm_y"]]
        lon, lat = tile_lonlat(t, paths)
        for r, idx in t.groupby("region").indices.items():
            boxes[r] = box(float(lon[idx].min()) - BUFFER_DEG, float(lat[idx].min()) - BUFFER_DEG,
                           float(lon[idx].max()) + BUFFER_DEG, float(lat[idx].max()) + BUFFER_DEG)
    states_zip = out / "cb_2018_us_state_20m.zip"
    if not states_zip.exists():
        _get(STATES_URL, states_zip, say)
    states = gpd.read_file(f"zip://{states_zip}").to_crs("EPSG:4326")
    need = sorted({s for _, b in boxes.items() for s in states.loc[states.intersects(b), "STATEFP"]})
    say(f"start: {len(boxes)} cities -> states {need}")
    rows, parts = [], []
    for i, fips in enumerate(need):
        z = out / f"ACS_2018_5YR_TRACT_{fips}.gdb.zip"
        status = "exists" if z.exists() and z.stat().st_size > 0 else "done"
        progress(status="running", stage="download+extract", completed=i, total=len(need), current_state=fips,
                 elapsed_s=round(time.time() - t0))
        if status == "done":
            _get(GDB_URL.format(fips=fips), z, say)
        gdb_dir = out / "gdb"
        with zipfile.ZipFile(z) as zf:
            gdb_name = zf.namelist()[0].split("/")[0]
            if not (gdb_dir / gdb_name).exists():
                zf.extractall(gdb_dir)
        gdb = gdb_dir / gdb_name
        geo_layer = next(n for n, g in pyogrio.list_layers(gdb) if g is not None)
        geo = gpd.read_file(gdb, layer=geo_layer, columns=["GEOID", "GEOID_Data"]).to_crs("EPSG:4326")
        inc = pyogrio.read_dataframe(gdb, layer="X19_INCOME", columns=["GEOID", "B19013e1", "B19013m1"],
                                     read_geometry=False)
        g = geo.merge(inc.rename(columns={"GEOID": "GEOID_Data"}), on="GEOID_Data", how="left")
        g = g[g.intersects(gpd.GeoSeries(list(boxes.values()), crs="EPSG:4326").union_all())]
        g = g.rename(columns={"B19013e1": "income_usd", "B19013m1": "income_moe"})[
            ["GEOID", "income_usd", "income_moe", "geometry"]]
        parts.append(g)
        rows.append({"state": fips, "status": status, "bytes": z.stat().st_size, "tracts_kept": len(g),
                     "tracts_with_income": int(g["income_usd"].notna().sum())})
        say(f"state {fips}: {status}, {len(g)} tracts kept ({rows[-1]['tracts_with_income']} with income)")
        pd.DataFrame(rows).to_csv(out / "manifest.csv", index=False)
    tracts = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs="EPSG:4326")
    tracts.to_parquet(out / "tracts_income.parquet")
    progress(status="completed", stage="done", completed=len(need), total=len(need), tracts=len(tracts),
             tracts_with_income=int(tracts["income_usd"].notna().sum()), elapsed_s=round(time.time() - t0))
    (out / "DONE").write_text("ok\n")
    say(f"done: {len(tracts)} tracts -> {out / 'tracts_income.parquet'}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:])
