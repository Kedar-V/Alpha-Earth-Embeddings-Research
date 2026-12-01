#!/usr/bin/env python3
"""Full-coverage 2024 AlphaEarth rasters for each study box (+300 m margin), from the public AEF COGs.

Same index, CRS and int8 quantisation as build_building_bbox_grid_dataset.py; values stay int8 (dequantise on read with
bg.dequantize). One north-up GeoTIFF per box, 64 bands, nodata -128, 10 m pixels on the AEF grid (edges at multiples of 10 m).

Exactness check per box: 2,000 cells from datasets/building_bbox_grid/building_cells.parquet are read back from the
mosaic and dequantised; all 64 values must equal the stored float32 values exactly, otherwise the box is marked failed.

Output: datasets/aef_box_rasters/<box>.tif + manifest.csv
Run dir: outputs/fetch_aef_box_rasters/<ts>/ {job.log, job.pid, progress.json, failures.jsonl, summary.json, DONE|FAILED}
Resumable: boxes with a 'done' manifest row and an existing file are skipped.
"""
from __future__ import annotations

import json, os, sys, time, traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "datasets/aef_box_rasters"; OUT.mkdir(parents=True, exist_ok=True)
INDEX = ROOT / "datasets/building_bbox_grid/_cache/aef_index_2024_us.parquet"
CELLS = ROOT / "datasets/building_bbox_grid/building_cells.parquet"
A = [f"A{i:02d}" for i in range(64)]
MARGIN_M = 300.0
N_CHECK = 2000

run = ROOT / "outputs/fetch_aef_box_rasters" / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
run.mkdir(parents=True, exist_ok=True)
(run / "job.pid").write_text(str(os.getpid()))
T0 = time.time(); STARTED = datetime.now(timezone.utc).isoformat()
P = dict(completed=0, total=None, failed=0, bytes=0, last=STARTED, current=None)


def now(): return datetime.now(timezone.utc).isoformat()


def log(m):
    line = f"[{now()}] [{time.time() - T0:7.1f}s] {m}"; print(line, flush=True)
    with open(run / "job.log", "a") as f: f.write(line + "\n")


def progress(status="running"):
    el = time.time() - T0; d, t = P["completed"], P["total"]; rate = d / el if d else None
    du = os.statvfs(OUT)
    obj = dict(status=status, stage="fetch", current=P["current"], started_at=STARTED, updated_at=now(), last_progress_at=P["last"], completed=d, total=t,
               failed=P["failed"], bytes_written=P["bytes"], percent_complete=round(100 * d / t, 1) if t else None,
               eta_seconds=round((t - d) / rate) if rate and t else None, disk_free_gb=round(du.f_bavail * du.f_frsize / 1e9, 1), output=str(OUT))
    tmp = run / "progress.tmp"; tmp.write_text(json.dumps(obj, indent=1)); tmp.replace(run / "progress.json")


def main():
    import pyproj, rasterio, rasterio.windows
    from rasterio.transform import from_origin
    import build_building_bbox_grid_dataset as bg
    import build_building_type_dataset as bt
    man_path = OUT / "manifest.csv"
    man = pd.read_csv(man_path) if man_path.exists() else pd.DataFrame(columns=["box", "status", "width", "height", "tiles", "nodata_px", "checked", "max_abs_diff"])
    idx = pd.read_parquet(INDEX)
    crs_of = pd.read_parquet(ROOT / "datasets/building_bbox_grid/buildings.parquet", columns=["region", "crs"]).drop_duplicates().set_index("region").crs.to_dict()
    cells = pd.read_parquet(CELLS, columns=["crs", "utm_x", "utm_y"] + A).drop_duplicates(["crs", "utm_x", "utm_y"])
    boxes = sorted(bt.US_REGIONS); P["total"] = len(boxes); progress()
    for reg in boxes:
        P["current"] = reg
        dst = OUT / f"{reg}.tif"
        if dst.exists() and ((man.box == reg) & (man.status == "done")).any():
            log(f"{reg}: reuse"); P["completed"] += 1; progress(); continue
        try:
            t1 = time.time(); crs = crs_of[reg]; x0, y0, x1, y1 = bt.US_REGIONS[reg]
            tr = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)
            xs, ys = tr.transform([x0, x0, x1, x1], [y0, y1, y0, y1])
            ux0 = np.floor((min(xs) - MARGIN_M) / 10) * 10; ux1 = np.ceil((max(xs) + MARGIN_M) / 10) * 10
            uy0 = np.floor((min(ys) - MARGIN_M) / 10) * 10; uy1 = np.ceil((max(ys) + MARGIN_M) / 10) * 10
            W, H = int((ux1 - ux0) / 10), int((uy1 - uy0) / 10)
            arr = np.full((64, H, W), -128, dtype=np.int8)
            T = from_origin(ux0, uy1, 10, 10)
            tiles = idx[(idx.crs == crs) & (idx.utm_west < ux1) & (idx.utm_east > ux0) & (idx.utm_south < uy1) & (idx.utm_north > uy0)]
            for row in tiles.itertuples():
                for attempt in range(1, 5):
                    try:
                        with rasterio.Env(**bg.GDAL_ENV), rasterio.open(bg.gs_to_https(row.path)) as src:
                            assert str(src.crs) == crs
                            # output pixel centres covered by this tile
                            ox0, ox1 = max(ux0, row.utm_west), min(ux1, row.utm_east); oy0, oy1 = max(uy0, row.utm_south), min(uy1, row.utm_north)
                            c0, c1 = int((ox0 - ux0) / 10), int((ox1 - ux0) / 10); r0, r1 = int((uy1 - oy1) / 10), int((uy1 - oy0) / 10)
                            cx = ux0 + (np.arange(c0, c1) + 0.5) * 10; cy = uy1 - (np.arange(r0, r1) + 0.5) * 10
                            inv = ~src.transform
                            sc, _ = inv * (cx, np.full_like(cx, cy[0])); _, sr = inv * (np.full_like(cy, cx[0]), cy)
                            sc = np.floor(sc).astype(int); sr = np.floor(sr).astype(int)
                            okc = (sc >= 0) & (sc < src.width); okr = (sr >= 0) & (sr < src.height)
                            win = rasterio.windows.Window(sc[okc].min(), sr[okr].min(), sc[okc].max() - sc[okc].min() + 1, sr[okr].max() - sr[okr].min() + 1)
                            raw = src.read(window=win)
                            sub = raw[:, (sr[okr] - win.row_off)[:, None], (sc[okc] - win.col_off)[None, :]]   # handles south-up tiles
                            arr[:, (np.arange(r0, r1)[okr])[:, None], (np.arange(c0, c1)[okc])[None, :]] = sub
                            P["bytes"] += raw.nbytes
                        break
                    except Exception as e:
                        log(f"{reg} tile {row.fid}: attempt {attempt} failed: {e!r}")
                        with open(run / "failures.jsonl", "a") as f: f.write(json.dumps(dict(box=reg, fid=int(row.fid), attempt=attempt, error=repr(e), at=now())) + "\n")
                        if attempt == 4: raise
                        time.sleep(5 * 2 ** (attempt - 1))
            # exactness check against stored building cells
            c = cells[cells.crs == crs]
            c = c[(c.utm_x > ux0) & (c.utm_x < ux1) & (c.utm_y > uy0) & (c.utm_y < uy1)].sample(min(N_CHECK, len(c)), random_state=0) if len(c) else c
            cc = ((c.utm_x - ux0) // 10).astype(int).to_numpy(); rr = ((uy1 - c.utm_y) // 10).astype(int).to_numpy()
            got = bg.dequantize(arr[:, rr, cc]).T
            diff = float(np.abs(got - c[A].to_numpy(np.float32)).max()) if len(c) else None
            if diff is None or diff > 0:
                raise RuntimeError(f"exactness check failed: max |diff| {diff} over {len(c)} cells")
            tmp = dst.with_suffix(".tmp.tif")
            with rasterio.open(tmp, "w", driver="GTiff", width=W, height=H, count=64, dtype="int8", crs=crs, transform=T, nodata=-128,
                               tiled=True, blockxsize=256, blockysize=256, compress="deflate") as o:
                o.write(arr); o.descriptions = tuple(A)
            tmp.replace(dst)
            nod = int((arr[0] == -128).sum())
            man = pd.concat([man[man.box != reg], pd.DataFrame([dict(box=reg, status="done", width=W, height=H, tiles=len(tiles), nodata_px=nod, checked=len(c), max_abs_diff=diff)])], ignore_index=True)
            man.to_csv(man_path.with_suffix(".tmp"), index=False); man_path.with_suffix(".tmp").replace(man_path)
            log(f"{reg}: {W}×{H} px from {len(tiles)} tile(s) · nodata {nod:,} px · check {len(c)} cells, max |diff| {diff} · {time.time() - t1:.0f}s")
        except Exception as e:
            P["failed"] += 1; log(f"{reg}: FAILED {e!r}")
            with open(run / "failures.jsonl", "a") as f: f.write(json.dumps(dict(box=reg, error=repr(e), tb=traceback.format_exc(), at=now())) + "\n")
        P["completed"] += 1; P["last"] = now(); progress()
    status = "completed" if P["failed"] == 0 else "failed"
    (run / "summary.json").write_text(json.dumps(dict(status=status, boxes=len(boxes), failed=P["failed"], bytes_read=P["bytes"],
        runtime_seconds=round(time.time() - T0, 1), output=str(OUT), manifest=str(man_path)), indent=1))
    progress(status); (run / ("DONE" if status == "completed" else "FAILED")).write_text(now()); log(status)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        (run / "FAILED").write_text(f"{now()}\n{e!r}\n"); log("FAILED: " + repr(e)); progress("failed"); raise
