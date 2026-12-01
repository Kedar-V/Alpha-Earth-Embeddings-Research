#!/usr/bin/env python3
"""Fetch 2024 AlphaEarth embeddings for every 10 m cell whose centre lies inside a labelled (week-18 tag list) building
and that is not already in datasets/building_bbox_grid/building_cells.parquet.

Source: the public AlphaEarth Foundations COGs (same index and dequantisation as build_building_bbox_grid_dataset.py),
read over HTTPS with windowed reads. No Earth Engine account needed.

Exactness check: in every tile, up to 300 cells that already exist in building_cells are re-read from the same windows
and must match the stored float32 values exactly; a tile that fails is recorded and its new cells are not written.

Output: datasets/aef_cells_extra/<box>/<tile_fid>.parquet (crs, utm_x, utm_y, A00..A63) + manifest.csv
Run dir: outputs/fetch_aef_missing_cells/<ts>/ {job.log, job.pid, progress.json, failures.jsonl, summary.json, DONE|FAILED}
Resumable: (box, tile) parquets listed as done in the manifest are skipped.
"""
from __future__ import annotations

import json, os, sys, time, traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "datasets/aef_cells_extra"; OUT.mkdir(parents=True, exist_ok=True)
W18 = ROOT / "outputs/week18_labels_v2_unknown/latest"
OVT = ROOT / "datasets/overture_all_buildings"
CELLS = ROOT / "datasets/building_bbox_grid/building_cells.parquet"
INDEX = ROOT / "datasets/building_bbox_grid/_cache/aef_index_2024_us.parquet"
A = [f"A{i:02d}" for i in range(64)]
BLOCK = 512                                     # window size in pixels for each read
N_CHECK = 300

run = ROOT / "outputs/fetch_aef_missing_cells" / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
run.mkdir(parents=True, exist_ok=True)
(run / "job.pid").write_text(str(os.getpid()))
T0 = time.time(); STARTED = datetime.now(timezone.utc).isoformat()
P = dict(stage="init", completed=0, total=None, failed=0, cells=0, last=STARTED)


def now(): return datetime.now(timezone.utc).isoformat()


def log(m):
    line = f"[{now()}] [{time.time() - T0:7.1f}s] {m}"; print(line, flush=True)
    with open(run / "job.log", "a") as f: f.write(line + "\n")


def progress(status="running"):
    el = time.time() - T0; d, t = P["completed"], P["total"]; rate = d / el if d else None
    obj = dict(status=status, stage=P["stage"], started_at=STARTED, updated_at=now(), last_progress_at=P["last"], completed=d, total=t, unit="box×tile",
               failed=P["failed"], cells_written=P["cells"], percent_complete=round(100 * d / t, 1) if t else None,
               rate_per_second=round(rate, 4) if rate else None, eta_seconds=round((t - d) / rate) if rate and t else None, output=str(OUT))
    tmp = run / "progress.tmp"; tmp.write_text(json.dumps(obj, indent=1)); tmp.replace(run / "progress.json")


def main():
    import rasterio, rasterio.features, rasterio.windows, shapely, pyproj
    from shapely import STRtree
    import build_building_bbox_grid_dataset as bg
    import build_building_type_dataset as bt
    man_path = OUT / "manifest.csv"
    man = pd.read_csv(man_path) if man_path.exists() else pd.DataFrame(columns=["box", "fid", "status", "cells", "checked", "max_abs_diff", "attempts"])

    # ---- 1 needed cells per box
    P["stage"] = "needed_cells"; progress()
    lab = pd.read_parquet(W18 / "artifacts/buildings.parquet", columns=["id", "region", "crs"])
    have = pd.read_parquet(CELLS, columns=["crs", "utm_x", "utm_y"] + A).drop_duplicates(["crs", "utm_x", "utm_y"])
    have_key = set(zip(have.crs, have.utm_x.astype(int), have.utm_y.astype(int)))
    need = {}
    for reg in sorted(bt.US_REGIONS):
        crs = lab.loc[lab.region == reg, "crs"].iloc[0]
        ids = set(lab.id[lab.region == reg])
        o = pd.read_parquet(OVT / f"{reg}.parquet", columns=["id", "wkt"]); o = o[o.id.isin(ids)]
        tr = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        g = shapely.transform(shapely.from_wkt(o.wkt.to_numpy()), lambda xy: np.column_stack(tr.transform(xy[:, 0], xy[:, 1])))
        x0, y0, x1, y1 = shapely.total_bounds(g); x0 = np.floor(x0 / 10) * 10; y1 = np.ceil(y1 / 10) * 10
        Wd, Ht = int(np.ceil((x1 - x0) / 10)) + 1, int(np.ceil((y1 - y0) / 10)) + 1
        burn = rasterio.features.rasterize(((gg, 1) for gg in g), out_shape=(Ht, Wd), transform=rasterio.transform.from_origin(x0, y1, 10, 10), fill=0, dtype="uint8")
        r, c = np.nonzero(burn); cx = (x0 + (c + 0.5) * 10).astype(int); cy = (y1 - (r + 0.5) * 10).astype(int)
        miss = np.array([(crs, x, y) not in have_key for x, y in zip(cx, cy)])
        need[reg] = (crs, cx[miss], cy[miss])
        log(f"{reg}: {len(cx):,} cell centres inside labelled buildings · missing embedding {int(miss.sum()):,}")
    idx = pd.read_parquet(INDEX)

    # ---- 2 plan box × tile
    jobs = []
    for reg, (crs, cx, cy) in need.items():
        t = idx[idx.crs == crs]
        assigned = np.zeros(len(cx), dtype=bool)
        for row in t.itertuples():
            m = ~assigned & (cx > row.utm_west) & (cx < row.utm_east) & (cy > row.utm_south) & (cy < row.utm_north)
            if m.any():
                jobs.append((reg, crs, int(row.fid), bg.gs_to_https(row.path), cx[m], cy[m])); assigned |= m
        if (~assigned).any():
            log(f"{reg}: {int((~assigned).sum())} cells not covered by any {crs} tile")
            with open(run / "failures.jsonl", "a") as f: f.write(json.dumps(dict(box=reg, error="no tile", cells=int((~assigned).sum()))) + "\n")
    P.update(stage="fetch", total=len(jobs)); progress()
    log(f"plan: {len(jobs)} box×tile reads · {sum(len(j[4]) for j in jobs):,} cells")

    hv = have.set_index(["crs", "utm_x", "utm_y"])
    for reg, crs, fid, url, cx, cy in jobs:
        dst = OUT / reg / f"{fid}.parquet"; dst.parent.mkdir(exist_ok=True)
        done = man[(man.box == reg) & (man.fid == fid) & (man.status == "done")]
        if len(done) and dst.exists():
            P["completed"] += 1; P["last"] = now(); progress(); continue
        for attempt in range(1, 5):
            try:
                t1 = time.time()
                with rasterio.Env(**bg.GDAL_ENV), rasterio.open(url) as src:
                    assert str(src.crs) == crs, (src.crs, crs)
                    inv = ~src.transform
                    cols, rows = inv * (cx.astype(float), cy.astype(float)); rows = np.floor(rows).astype(int); cols = np.floor(cols).astype(int)
                    ok = (rows >= 0) & (rows < src.height) & (cols >= 0) & (cols < src.width)
                    # existing cells inside this tile for the exactness check
                    hx = have[(have.crs == crs)]
                    hc, hr = inv * (hx.utm_x.to_numpy(float), hx.utm_y.to_numpy(float))
                    hin = (hr >= 0) & (hr < src.height) & (hc >= 0) & (hc < src.width)
                    vals = np.full((len(cx), 64), np.nan, dtype=np.float32)
                    br, bc = rows // BLOCK, cols // BLOCK
                    chk_rows, chk_vals = [], []
                    for (b_r, b_c) in sorted(set(zip(br[ok], bc[ok]))):
                        win = rasterio.windows.Window(b_c * BLOCK, b_r * BLOCK, BLOCK, BLOCK).intersection(rasterio.windows.Window(0, 0, src.width, src.height))
                        raw = src.read(window=win)                                  # (64, h, w) int8
                        m = ok & (br == b_r) & (bc == b_c)
                        vals[m] = bg.dequantize(raw[:, rows[m] - win.row_off, cols[m] - win.col_off]).T
                        hm = hin & (np.floor(hr).astype(int) // BLOCK == b_r) & (np.floor(hc).astype(int) // BLOCK == b_c)
                        if hm.any() and len(chk_rows) < N_CHECK:
                            sel = np.nonzero(hm)[0][: N_CHECK - len(chk_rows)]
                            rr_, cc_ = np.floor(hr[sel]).astype(int) - win.row_off, np.floor(hc[sel]).astype(int) - win.col_off
                            chk_vals.append(bg.dequantize(raw[:, rr_, cc_]).T); chk_rows.append(hx.iloc[sel][A].to_numpy(np.float32))
                    diff = float(np.abs(np.vstack(chk_vals) - np.vstack(chk_rows)).max()) if chk_vals else None
                    n_chk = int(sum(len(v) for v in chk_vals))
                if diff is not None and diff > 0:
                    raise RuntimeError(f"exactness check failed: max |diff| {diff} over {n_chk} existing cells")
                good = ok & np.isfinite(vals).all(1)
                df = pd.DataFrame(vals[good], columns=A); df.insert(0, "utm_y", cy[good]); df.insert(0, "utm_x", cx[good]); df.insert(0, "crs", crs)
                tmp = dst.with_suffix(".tmp.parquet"); df.to_parquet(tmp, index=False); tmp.replace(dst)
                man = pd.concat([man[~((man.box == reg) & (man.fid == fid))], pd.DataFrame([dict(box=reg, fid=fid, status="done", cells=len(df), checked=n_chk,
                                 max_abs_diff=diff, attempts=attempt)])], ignore_index=True)
                man.to_csv(man_path.with_suffix(".tmp"), index=False); man_path.with_suffix(".tmp").replace(man_path)
                P["cells"] += len(df)
                log(f"{reg} tile {fid}: {len(df):,} cells written · check {n_chk} existing cells, max |diff| {diff} · {time.time() - t1:.0f}s")
                break
            except Exception as e:
                log(f"{reg} tile {fid}: attempt {attempt} failed: {e!r}")
                with open(run / "failures.jsonl", "a") as f: f.write(json.dumps(dict(box=reg, fid=fid, attempt=attempt, error=repr(e), at=now())) + "\n")
                if "exactness" in repr(e): break
                time.sleep(5 * 2 ** (attempt - 1))
        if not ((man.box == reg) & (man.fid == fid) & (man.status == "done")).any():
            P["failed"] += 1
        P["completed"] += 1; P["last"] = now(); progress()
    nfail = int(((man.status != "done")).sum()) + sum(1 for j in jobs if not ((man.box == j[0]) & (man.fid == j[2]) & (man.status == "done")).any())
    status = "completed" if nfail == 0 else "failed"
    (run / "summary.json").write_text(json.dumps(dict(status=status, reads=len(jobs), failed_reads=nfail, cells_written=int(man[man.status == "done"].cells.sum()),
        checked_cells=int(man.checked.sum()), max_abs_diff=float(man.max_abs_diff.max()) if len(man) else None, runtime_seconds=round(time.time() - T0, 1),
        output=str(OUT), manifest=str(man_path)), indent=1))
    progress(status); (run / ("DONE" if status == "completed" else "FAILED")).write_text(now()); log(f"{status}: failed reads {nfail}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        (run / "failures.jsonl").open("a").write(json.dumps(dict(fatal=repr(e), tb=traceback.format_exc())) + "\n")
        (run / "FAILED").write_text(f"{now()}\n{e!r}\n"); log("FAILED: " + repr(e)); progress("failed"); raise
