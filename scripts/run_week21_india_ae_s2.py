#!/usr/bin/env python3
"""Week 21: the week-19 AE + S2 experiments on the 10 India cities, leave-one-city-out within India.

Ports the US week-18 ground truth + week-19 tile features to India, city by city, then runs the unchanged week-19 deck
trials (scripts/run_week19_deck_rerun.py --features <this run>/features) on them.

  1 overture   every Overture 2026-10-21.0 footprint touching the city AOI bbox (+0.003°); AOI = cities.aoi_center/aoi_radius_m
               from the aef_international DB (disk, ~30 km radius); centroid_in_box = centroid inside the AOI disk
  2 labels     week-18 rules: CLASS_TO_LABEL + EXTRA_RES/EXTRA_NRES labelled, AMBIGUOUS/no class = unknown; true UTM area;
               filter >= 1 AlphaEarth cell centre inside with a 2024 embedding; area 1:1 per city (seed 42)
  3 aef        full-coverage 2024 AlphaEarth raster over the kept buildings' extent (+300 m), from the public AEF COGs
               (same reader as fetch_aef_box_rasters.py); sample check against the DB's stored India cells
  4 tiles      week-18 tiles: cells whose centre is inside a kept building, truth = labelled area share, tile left out if any
               unknown footprint overlaps it or the cell has no embedding; 1:1 res / non-res tiles per city (seed 42)
  5 s2         week-9 mosaic (Element84 STAC, sentinel-2-l2a, cloud < 20 %, <= 8 scenes) over the city extent
  6 features   week-19 features: AE (64) + rings (384) + S2 (16, week-9 _features_from_chip, week-9 US calibration constants)
  7 deck       run_week19_deck_rerun.py --group classical --only <TRIALS>, 10 folds = 10 India cities
  8 summary    results.csv + summary.json from the deck trials

Deviations from the US run, all deliberate and recorded in environment.txt:
  - no GHSL-validity filter on buildings (US week 18 required a valid GHSL 10 m cell inside; GHSL is not scored here)
  - S2 window 2018-11-01..2019-03-31 (dry season; the US 2018-06..09 window is monsoon over India)
  - unknown footprints are only kept near labelled ones (centroid within ~0.01° grid neighbourhood) to bound memory
  - AE exactness is checked against a DB sample, not against datasets/building_bbox_grid (US only)

Run layout: outputs/week21_india_ae_s2/<ts>/ job.log · job.pid · launch.txt · environment.txt · progress.json · summary.json ·
results.csv · DONE|FAILED · checkpoints/<stage>/<city>.* · features/checkpoints/<city>.parquet (+DONE) · deck/ (week-19 layout) ·
failures.jsonl. Resume with --run-dir: finished city/stage checkpoints and deck folds are skipped.
"""
from __future__ import annotations

import argparse, importlib.util, json, os, platform, subprocess, sys, time, traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
PY = sys.executable
SEED, SHARE_MAX, CELL = 42, 0.15, 10.0
OV_MARGIN, RAST_MARGIN_M = 0.003, 300.0
A = [f"A{i:02d}" for i in range(64)]
RINGS = [(0, 50), (50, 100), (100, 200)]
S2_DATETIME = "2018-11-01T00:00:00Z/2019-03-31T23:59:59Z"
CITIES = ["IND_AHMEDABAD", "IND_BENGALURU", "IND_CHENNAI", "IND_DELHI", "IND_HYDERABAD", "IND_JAIPUR", "IND_KOLKATA", "IND_LUCKNOW",
          "IND_MUMBAI", "IND_PUNE"]
TRIALS = ["ab_ae", "r_xgb_ae", "r_xgb_ae_s2", "r_xgb_rings_s2", "c_xgbclf_ae_s2", "ab_img", "ab_shape", "ab_score", "ab_ae_img", "ab_ae_shape"]
STAGES = ["overture", "labels", "aef", "tiles", "s2", "s2feat", "features", "deck", "summary"]

ap = argparse.ArgumentParser()
ap.add_argument("--run-dir", type=Path, default=None)
ap.add_argument("--cities", default=",".join(CITIES))
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--skip-deck", action="store_true", help="stop after features (smoke)")
args = ap.parse_args()
CITY_LIST = [c for c in args.cities.split(",") if c]
base = ROOT / "outputs/week21_india_ae_s2"
run = args.run_dir or base / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
run = Path(run).resolve()
for d in ["checkpoints/overture", "checkpoints/labels", "checkpoints/aef", "checkpoints/tiles", "checkpoints/s2", "features/checkpoints", "deck"]:
    (run / d).mkdir(parents=True, exist_ok=True)
for m in ["DONE", "FAILED"]:
    (run / m).unlink(missing_ok=True)
if run.parent == base:
    lt = base / "latest"; lt.unlink(missing_ok=True); lt.symlink_to(run.name)
(run / "job.pid").write_text(str(os.getpid()))
with open(run / "launch.txt", "a") as f:
    f.write(f"started_at={datetime.now(timezone.utc).isoformat()}\nargv={sys.argv}\ncities={CITY_LIST}\ntrials={TRIALS}\n")
T0 = time.time(); STARTED = datetime.now(timezone.utc).isoformat()
ST = dict(stage="init", city=None, completed=0, total=None, unit="", t0=T0, last=STARTED, failed=0)
CITY_DONE = {}          # city -> list of finished stages


def now(): return datetime.now(timezone.utc).isoformat()
def atomic_json(p, o): t = Path(str(p) + ".tmp"); t.write_text(json.dumps(o, indent=1, default=float)); t.replace(p)


def gpus():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
        return [dict(zip(["gpu", "util_pct", "mem_used_mb"], map(int, l.split(", ")))) for l in out.strip().splitlines()]
    except Exception:
        return None


def progress(status="running"):
    el = time.time() - ST["t0"]; d, t = ST["completed"], ST["total"]; rate = d / el if d and el > 0 else None
    atomic_json(run / "progress.json", dict(
        status=status, stage=ST["stage"], stage_index=STAGES.index(ST["stage"]) + 1 if ST["stage"] in STAGES else 0, stages=STAGES,
        city=ST["city"], started_at=STARTED, updated_at=now(), last_progress_at=ST["last"], completed=d, total=t, unit=ST["unit"],
        percent_complete=round(100 * d / t, 1) if t else None, eta_seconds=round((t - d) / rate) if rate and t else None,
        failed=ST["failed"], elapsed_seconds=round(time.time() - T0, 1), city_stages_done=CITY_DONE,
        resources=dict(rss_gb=round(psutil.Process().memory_info().rss / 1e9, 2), ram_used_pct=psutil.virtual_memory().percent,
                       load=os.getloadavg(), disk_free_gb=round(psutil.disk_usage(str(run)).free / 1e9, 1), gpus=gpus()),
        output=str(run)))


def log(m):
    line = f"[{now()}] [{time.time() - T0:8.1f}s] {m}"; print(line, flush=True)
    with open(run / "job.log", "a") as f: f.write(line + "\n")


def stage(name, total=None, unit="cities"):
    ST.update(stage=name, completed=0, total=total, unit=unit, t0=time.time(), last=now(), city=None)
    log(f"== stage {STAGES.index(name) + 1}/{len(STAGES)}: {name}"); progress()


def tick(city, name):
    CITY_DONE.setdefault(city, []).append(name); ST["completed"] += 1; ST["last"] = now(); progress()


def fail(city, name, e):
    ST["failed"] += 1
    with open(run / "failures.jsonl", "a") as f:
        f.write(json.dumps(dict(city=city, stage=name, error=repr(e), tb=traceback.format_exc(), at=now())) + "\n")


def retry(fn, what, tries=4):
    for attempt in range(1, tries + 1):
        try:
            return fn()
        except Exception as e:
            log(f"{what}: attempt {attempt} failed: {e!r}")
            if attempt == tries: raise
            time.sleep(5 * 2 ** (attempt - 1) + np.random.rand())


S2_WORKERS = int(os.environ.get("S2_WORKERS", "24"))
_FORK = {}


def _run_city(c):
    t1 = time.time(); _FORK["fn"](c, _FORK["cities"][c]); return c, time.time() - t1
def db():
    import psycopg
    env = {}
    for line in (ROOT / "week4/international_geo_generalization/db/.env").read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1); env[k.strip()] = v.strip()
    return psycopg.connect(host=env["POSTGRES_HOST"], port=env["POSTGRES_PORT"], dbname=env["POSTGRES_DB"], user=env["POSTGRES_USER"],
                           password=env["POSTGRES_PASSWORD"], connect_timeout=10, options="-c statement_timeout=120000")


def main():
    import pyproj, rasterio, rasterio.features, rasterio.windows, shapely, xgboost
    from rasterio.transform import from_origin
    from rasterio.windows import from_bounds
    from scipy.signal import fftconvolve
    from shapely import STRtree
    import build_building_type_dataset as bt
    import build_building_bbox_grid_dataset as bg
    spec = importlib.util.spec_from_file_location("w9", ROOT / "scripts/run_week9_ae_s2_nres_loro.py")
    w9 = importlib.util.module_from_spec(spec); sys.modules["w9"] = w9; spec.loader.exec_module(w9)
    w9.S2_DATETIME = S2_DATETIME                                    # stac_search reads the module global
    # week-9 GDAL env has no HTTP timeout: one stalled S3 read hung the Pune mosaic for good. Same settings + timeouts, so the
    # read errors out and retry() backs off instead.
    w9.rasterio_env = lambda: rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", AWS_NO_SIGN_REQUEST="YES",
                                           CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.TIF,.tiff", GDAL_HTTP_MAX_RETRY="3",
                                           GDAL_HTTP_RETRY_DELAY="2", GDAL_HTTP_TIMEOUT="60", GDAL_HTTP_CONNECTTIMEOUT="20")
    src18 = (ROOT / "scripts/run_week18_labels_v2_unknown_tiles.py").read_text()
    # week-18 class lists (exec only the literal definitions, not the script)
    ns = {}
    blk = src18[src18.index("EXTRA_RES = {"):src18.index("STAGES = [")]
    exec(blk, ns)
    EXTRA_RES, EXTRA_NRES, AMBIGUOUS = ns["EXTRA_RES"], ns["EXTRA_NRES"], ns["AMBIGUOUS"]
    LABELS = {**bt.CLASS_TO_LABEL, **EXTRA_RES, **EXTRA_NRES}
    for a in AMBIGUOUS: LABELS.pop(a, None)
    RES_LABELS = {"single_family", "multi_family", "residential_generic"}

    (run / "environment.txt").write_text("\n".join(f"{k}={v}" for k, v in dict(
        python=PY, host=platform.node(), cpus=os.cpu_count(), gpus=json.dumps(gpus()), xgboost=xgboost.__version__, shapely=shapely.__version__,
        seed=SEED, share_max=SHARE_MAX, overture_release=bt.RELEASE, s2_datetime=S2_DATETIME, rings=RINGS,
        s2_ratio_lo=w9.CONTRAST_RATIO_LO, s2_ratio_hi=w9.CONTRAST_RATIO_HI, s2_ratio_flip=w9.CONTRAST_RATIO_FLIP, s2_use_ratio=w9.USE_CONTRAST_RATIO_IN_NRES,
        n_labels=len(LABELS), ambiguous=AMBIGUOUS, trials=TRIALS,
        deviations="no GHSL filter; S2 dry-season window; unknown footprints limited to labelled neighbourhood; AE checked vs DB sample").items()) + "\n")

    # ------------------------------------------------ city AOIs (DB)
    cj = run / "cities.json"
    if not cj.exists():
        with db() as c:
            rows = c.execute("select city_id, city_name, st_y(aoi_center), st_x(aoi_center), aoi_radius_m from cities where city_id = any(%s) order by 1",
                             (CITY_LIST,)).fetchall()
        atomic_json(cj, {r[0]: dict(name=r[1], lat=r[2], lon=r[3], radius_m=r[4]) for r in rows})
    cities = json.loads(cj.read_text())
    assert set(cities) == set(CITY_LIST), f"missing AOIs: {set(CITY_LIST) - set(cities)}"
    idx = pd.read_parquet(bg._ensure_year_index(), columns=["fid", "crs", "path", "utm_west", "utm_south", "utm_east", "utm_north",
                                                            "wgs84_west", "wgs84_south", "wgs84_east", "wgs84_north"])
    for c, a in cities.items():
        h = idx[(idx.wgs84_west <= a["lon"]) & (idx.wgs84_east >= a["lon"]) & (idx.wgs84_south <= a["lat"]) & (idx.wgs84_north >= a["lat"])]
        a["crs"] = h.crs.mode().iloc[0]
        dlat = a["radius_m"] / 111_320; dlon = dlat / np.cos(np.radians(a["lat"]))
        a["bbox"] = (a["lon"] - dlon, a["lat"] - dlat, a["lon"] + dlon, a["lat"] + dlat)
    atomic_json(cj, cities)
    log(f"cities: " + ", ".join(f"{c} {a['crs']} r={a['radius_m'] / 1000:.1f} km" for c, a in cities.items()))

    def per_city(name, fn, out_of):
        stage(name, total=len(CITY_LIST))
        for c in CITY_LIST:
            ST["city"] = c; progress()
            if out_of(c).exists():
                log(f"{name} {c}: reuse"); tick(c, name); continue
            t1 = time.time()
            try:
                fn(c, cities[c])
            except Exception as e:
                fail(c, name, e); log(f"{name} {c}: FAILED {e!r}"); raise
            log(f"{name} {c}: done in {time.time() - t1:.0f}s"); tick(c, name)

    def per_city_parallel(name, fn, out_of, workers):
        """Network-bound stages: several cities at once in forked workers (only used before any CUDA initialisation)."""
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor, as_completed
        if workers <= 1: return per_city(name, fn, out_of)
        stage(name, total=len(CITY_LIST))
        todo = []
        for c in CITY_LIST:
            if out_of(c).exists(): log(f"{name} {c}: reuse"); tick(c, name)
            else: todo.append(c)
        if not todo: return
        ST["city"] = ",".join(todo); progress()
        _FORK.update(fn=fn, cities=cities)                                 # inherited by the forked workers
        with ProcessPoolExecutor(max_workers=min(workers, len(todo)), mp_context=mp.get_context("fork")) as ex:
            futs = {ex.submit(_run_city, c): c for c in todo}
            errs = []
            for fu in as_completed(futs):
                c = futs[fu]
                try:
                    _, sec = fu.result(); log(f"{name} {c}: done in {sec:.0f}s"); tick(c, name)
                except Exception as e:
                    fail(c, name, e); log(f"{name} {c}: FAILED {e!r}"); errs.append(e)
            if errs: raise errs[0]

    # ------------------------------------------------ 1 overture
    con = bt.duck()

    def do_overture(c, a):
        x0, y0, x1, y1 = a["bbox"]; X0, Y0, X1, Y1 = x0 - OV_MARGIN, y0 - OV_MARGIN, x1 + OV_MARGIN, y1 + OV_MARGIN
        q = f"""SELECT id, class, subtype, ST_AsText(geometry) AS wkt, ST_X(ST_Centroid(geometry)) AS lon, ST_Y(ST_Centroid(geometry)) AS lat
                FROM read_parquet('{bt.BUILDINGS}', hive_partitioning=1)
                WHERE bbox.xmax >= {X0} AND bbox.xmin <= {X1} AND bbox.ymax >= {Y0} AND bbox.ymin <= {Y1} AND geometry IS NOT NULL"""
        df = retry(lambda: con.execute(q).df(), f"overture {c}")
        lat0 = np.radians(a["lat"]); dx = np.radians(df.lon - a["lon"]) * np.cos(lat0) * 6_371_000; dy = np.radians(df.lat - a["lat"]) * 6_371_000
        df["centroid_in_box"] = np.hypot(dx, dy) <= a["radius_m"]
        p = run / "checkpoints/overture" / f"{c}.parquet"; tmp = p.with_suffix(".tmp.parquet"); df.to_parquet(tmp, index=False); tmp.replace(p)
        lab = df["class"].map(LABELS).notna()
        log(f"overture {c}: {len(df):,} footprints · labelled {int(lab.sum()):,} ({int((lab & df.centroid_in_box).sum()):,} centroid in AOI) · "
            f"no class {int(df['class'].isna().sum()):,}")
    per_city("overture", do_overture, lambda c: run / "checkpoints/overture" / f"{c}.parquet")

    tf = lambda g, tr: shapely.transform(g, lambda xy: np.column_stack(tr.transform(xy[:, 0], xy[:, 1])))

    # ------------------------------------------------ 2 labels (candidates; AE filter + balance after the raster exists)
    def do_labels(c, a):
        o = pd.read_parquet(run / "checkpoints/overture" / f"{c}.parquet").drop_duplicates("id")
        o["label"] = o["class"].map(LABELS)
        lab = o[o.label.notna() & o.centroid_in_box].copy()
        lab["y_res"] = lab.label.isin(RES_LABELS).astype(int)
        unk = o[o.label.isna()]
        # unknown footprints only matter where they can overlap a labelled tile: keep those in a 0.01° neighbourhood of a labelled centroid
        key = lambda lon, lat: (np.floor(lon / 0.005).astype(np.int64) * 100_000 + np.floor(lat / 0.005).astype(np.int64))
        cells = set()
        kx, ky = np.floor(lab.lon / 0.005).astype(np.int64), np.floor(lab.lat / 0.005).astype(np.int64)
        for ddx in (-1, 0, 1):
            for ddy in (-1, 0, 1):
                cells |= set(((kx + ddx) * 100_000 + (ky + ddy)).tolist())
        unk = unk[np.isin(key(unk.lon.to_numpy(), unk.lat.to_numpy()), np.fromiter(cells, np.int64))].copy()
        tr = pyproj.Transformer.from_crs("EPSG:4326", a["crs"], always_xy=True)
        lab["area"] = shapely.area(tf(shapely.from_wkt(lab.wkt.to_numpy()), tr))
        lab = lab.reset_index(drop=True); unk = unk.reset_index(drop=True)
        d = run / "checkpoints/labels"
        unk[["id", "class", "wkt", "lon", "lat"]].to_parquet(d / f"{c}_unknown.parquet", index=False)
        tmp = d / f"{c}.tmp.parquet"; lab[["id", "class", "label", "y_res", "area", "wkt", "lon", "lat"]].to_parquet(tmp, index=False); tmp.replace(d / f"{c}.parquet")
        log(f"labels {c}: labelled {len(lab):,} (res {int((lab.y_res == 1).sum()):,} · non-res {int((lab.y_res == 0).sum()):,}) · unknown near them {len(unk):,}")
    per_city("labels", do_labels, lambda c: run / "checkpoints/labels" / f"{c}.parquet")

    # ------------------------------------------------ 3 aef raster over the labelled extent
    def do_aef(c, a):
        crs = a["crs"]; lab = pd.read_parquet(run / "checkpoints/labels" / f"{c}.parquet", columns=["lon", "lat"])
        tr = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        xs, ys = tr.transform(lab.lon.to_numpy(), lab.lat.to_numpy())
        ux0 = np.floor((xs.min() - RAST_MARGIN_M) / 10) * 10; ux1 = np.ceil((xs.max() + RAST_MARGIN_M) / 10) * 10
        uy0 = np.floor((ys.min() - RAST_MARGIN_M) / 10) * 10; uy1 = np.ceil((ys.max() + RAST_MARGIN_M) / 10) * 10
        W, H = int((ux1 - ux0) / 10), int((uy1 - uy0) / 10)
        arr = np.full((64, H, W), -128, dtype=np.int8); T = from_origin(ux0, uy1, 10, 10)
        tiles = idx[(idx.crs == crs) & (idx.utm_west < ux1) & (idx.utm_east > ux0) & (idx.utm_south < uy1) & (idx.utm_north > uy0)]
        log(f"aef {c}: {W}x{H} px ({W * H * 64 / 1e9:.2f} GB int8) from {len(tiles)} COG tile(s)")
        nbytes = 0
        for row in tiles.itertuples():
            def read():
                with rasterio.Env(**bg.GDAL_ENV), rasterio.open(bg.gs_to_https(row.path)) as src:
                    assert str(src.crs) == crs
                    ox0, ox1 = max(ux0, row.utm_west), min(ux1, row.utm_east); oy0, oy1 = max(uy0, row.utm_south), min(uy1, row.utm_north)
                    c0, c1 = int((ox0 - ux0) / 10), int((ox1 - ux0) / 10); r0, r1 = int((uy1 - oy1) / 10), int((uy1 - oy0) / 10)
                    cx = ux0 + (np.arange(c0, c1) + 0.5) * 10; cy = uy1 - (np.arange(r0, r1) + 0.5) * 10
                    inv = ~src.transform
                    sc, _ = inv * (cx, np.full_like(cx, cy[0])); _, sr = inv * (np.full_like(cy, cx[0]), cy)
                    sc = np.floor(sc).astype(int); sr = np.floor(sr).astype(int)
                    okc = (sc >= 0) & (sc < src.width); okr = (sr >= 0) & (sr < src.height)
                    win = rasterio.windows.Window(sc[okc].min(), sr[okr].min(), sc[okc].max() - sc[okc].min() + 1, sr[okr].max() - sr[okr].min() + 1)
                    raw = src.read(window=win)
                    sub = raw[:, (sr[okr] - win.row_off)[:, None], (sc[okc] - win.col_off)[None, :]]
                    rows_, cols_ = np.arange(r0, r1)[okr], np.arange(c0, c1)[okc]
                    cur = arr[:, rows_[:, None], cols_[None, :]]
                    arr[:, rows_[:, None], cols_[None, :]] = np.where(cur == -128, sub, cur)      # overlapping tiles: first valid wins
                    return raw.nbytes
            nbytes += retry(read, f"aef {c} tile {row.fid}")
            log(f"aef {c}: tile {row.fid} read ({nbytes / 1e9:.2f} GB so far)"); ST["last"] = now(); progress()
        # sample check against the DB's stored India cells (same COGs, ingested in weeks 4-5)
        diff, checked = None, 0
        try:
            with db() as cn:
                rs = cn.execute(f"select st_x(st_centroid(geom)), st_y(st_centroid(geom)), {', '.join(f'a{i:02d}' for i in range(64))} "
                                "from alphaearth_cells where city_id = %s and year = 2024 limit 2000", (c,)).fetchall()
            if rs:
                v = np.array(rs, dtype=np.float64); cx, cy = tr.transform(v[:, 0], v[:, 1])
                cc = np.floor((cx - ux0) / 10).astype(int); rr = np.floor((uy1 - cy) / 10).astype(int)
                ok = (cc >= 0) & (cc < W) & (rr >= 0) & (rr < H)
                got = bg.dequantize(arr[:, rr[ok], cc[ok]]).T; ok2 = (arr[0, rr[ok], cc[ok]] != -128)
                checked = int(ok2.sum()); diff = float(np.abs(got[ok2] - v[ok][ok2, 2:]).max()) if checked else None
        except Exception as e:
            log(f"aef {c}: DB check skipped ({e!r})")
        if diff is not None and diff > 1e-4:
            raise RuntimeError(f"AE raster vs DB cells differ: max |diff| {diff} over {checked} cells")
        p = run / "checkpoints/aef" / f"{c}.tif"; tmp = p.with_suffix(".tmp.tif")
        with rasterio.open(tmp, "w", driver="GTiff", width=W, height=H, count=64, dtype="int8", crs=crs, transform=T, nodata=-128,
                           tiled=True, blockxsize=256, blockysize=256, compress="deflate") as o:
            o.write(arr)
        tmp.replace(p)
        nod = int((arr[0] == -128).sum())
        atomic_json(run / "checkpoints/aef" / f"{c}.json", dict(width=W, height=H, tiles=len(tiles), nodata_px=nod, nodata_frac=nod / (W * H),
                                                               db_checked=checked, db_max_abs_diff=diff, bytes_read=nbytes))
        log(f"aef {c}: nodata {nod:,} px ({100 * nod / (W * H):.2f} %) · DB check {checked} cells, max |diff| {diff}")
    per_city("aef", do_aef, lambda c: run / "checkpoints/aef" / f"{c}.tif")

    # ------------------------------------------------ 4 tiles (week-18 stages 3-6 per city)
    def cls3(r, n):
        return np.where(r + n < SHARE_MAX, "empty", np.where(r >= n, "res", "nres"))

    def do_tiles(c, a):
        crs = a["crs"]; tr = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        lab = pd.read_parquet(run / "checkpoints/labels" / f"{c}.parquet"); unk = pd.read_parquet(run / "checkpoints/labels" / f"{c}_unknown.parquet")
        gu = tf(shapely.from_wkt(lab.wkt.to_numpy()), tr); uu = tf(shapely.from_wkt(unk.wkt.to_numpy()), tr)
        with rasterio.open(run / "checkpoints/aef" / f"{c}.tif") as src:
            b0 = src.read(1); RT = src.transform
        # 3 filter: >= 1 cell centre inside with an embedding
        x0, y0, x1, y1 = shapely.total_bounds(gu); x0 = np.floor(x0 / CELL) * CELL; y1 = np.ceil(y1 / CELL) * CELL
        W_, H_ = int(np.ceil((x1 - x0) / CELL)) + 1, int(np.ceil((y1 - y0) / CELL)) + 1
        T = rasterio.transform.from_origin(x0, y1, CELL, CELL)
        burn = rasterio.features.rasterize(((g, i + 1) for i, g in enumerate(gu)), out_shape=(H_, W_), transform=T, fill=0, dtype="int32")
        r_, c_ = np.nonzero(burn); cx, cy = x0 + (c_ + 0.5) * CELL, y1 - (r_ + 0.5) * CELL
        pi, gi = STRtree(gu).query(shapely.points(cx, cy), predicate="within")
        d = pd.DataFrame(dict(bidx=gi, utm_x=np.round(cx[pi]).astype(int), utm_y=np.round(cy[pi]).astype(int)))
        rc = ((RT.f - d.utm_y.to_numpy()) // 10).astype(int); cc = ((d.utm_x.to_numpy() - RT.c) // 10).astype(int)
        inr = (rc >= 0) & (rc < b0.shape[0]) & (cc >= 0) & (cc < b0.shape[1])
        d["has_emb"] = False; d.loc[inr, "has_emb"] = b0[rc[inr], cc[inr]] != -128
        lab["ok"] = False; lab.loc[d.bidx[d.has_emb].unique(), "ok"] = True
        # 4 area balance
        rng = np.random.default_rng(SEED); s = lab[lab.ok]; r, n = s[s.y_res == 1], s[s.y_res == 0]
        big, small = (r, n) if r.area.sum() > n.area.sum() else (n, r)
        perm = big.loc[rng.permutation(big.index)]
        k = int(np.searchsorted(perm.area.cumsum().to_numpy(), small.area.sum())) + 1
        lab["kept"] = False; lab.loc[list(small.index) + list(perm.index[:min(k, len(perm))]), "kept"] = True
        # 5 tiles on kept buildings: truth = labelled area share, unknown overlap flag
        d = d[d.bidx.isin(lab.index[lab.kept])].drop_duplicates(["utm_x", "utm_y"]).reset_index(drop=True)
        boxes = shapely.box(d.utm_x - 5, d.utm_y - 5, d.utm_x + 5, d.utm_y + 5)
        out = {}
        for key_, fp in [("tr", gu[(lab.y_res == 1).to_numpy()]), ("tn", gu[(lab.y_res == 0).to_numpy()])]:
            v = np.zeros(len(boxes))
            if len(fp):
                ci, fi = STRtree(fp).query(boxes, predicate="intersects")
                if len(ci):
                    o = np.argsort(ci, kind="stable"); ci, fi = ci[o], fi[o]
                    st = np.r_[0, np.nonzero(np.diff(ci))[0] + 1]; en = np.r_[st[1:], len(ci)]; one = (en - st) == 1
                    v[ci[st[one]]] = shapely.area(shapely.intersection(boxes[ci[st[one]]], fp[fi[st[one]]]))
                    for a0, a1 in zip(st[~one], en[~one]):
                        v[ci[a0]] = shapely.area(shapely.intersection(boxes[ci[a0]], shapely.union_all(fp[fi[a0:a1]])))
            out[key_] = v / (CELL * CELL)
        unkn = np.zeros(len(boxes), dtype=bool)
        if len(uu):
            ci, fi = STRtree(uu).query(boxes, predicate="intersects")
            if len(ci):
                ar = shapely.area(shapely.intersection(boxes[ci], uu[fi])); unkn[np.unique(ci[ar > 0])] = True
        d = d.assign(region=c, tr=out["tr"], tn=out["tn"], unknown=unkn)
        # 6 scope + 1:1 tiles
        d["tc"] = cls3(d.tr.to_numpy(), d.tn.to_numpy()); d["scope"] = ~d.unknown & d.has_emb
        r_ = np.random.default_rng(SEED); s = d[d.scope & (d.tc != "empty")]
        ia, ib = s.index[s.tc == "res"], s.index[s.tc == "nres"]; m = min(len(ia), len(ib))
        d["bal"] = False; d.loc[r_.choice(ia, m, replace=False), "bal"] = True; d.loc[r_.choice(ib, m, replace=False), "bal"] = True
        lab[["id", "y_res", "area", "ok", "kept"]].assign(crs=crs).to_parquet(run / "checkpoints/tiles" / f"{c}_buildings.parquet", index=False)
        p = run / "checkpoints/tiles" / f"{c}.parquet"; tmp = p.with_suffix(".tmp.parquet"); d.to_parquet(tmp, index=False); tmp.replace(p)
        K = lab[lab.kept]
        stats = dict(labelled=len(lab), pass_ae=int(lab.ok.sum()), kept=len(K), kept_res=int((K.y_res == 1).sum()), kept_nres=int((K.y_res == 0).sum()),
                     tiles=len(d), unknown_overlap=int(d.unknown.sum()), no_emb=int((~d.has_emb).sum()), in_scope=int(d.scope.sum()), balanced=int(d.bal.sum()))
        atomic_json(run / "checkpoints/tiles" / f"{c}.json", stats)
        log(f"tiles {c}: " + " · ".join(f"{k} {v:,}" for k, v in stats.items()))
    per_city("tiles", do_tiles, lambda c: run / "checkpoints/tiles" / f"{c}.parquet")

    # ------------------------------------------------ 5 s2 mosaic over the raster extent
    def select_scenes_cover(bbox, zone, per_tile=3):
        """Week-9 picks the lowest-cloud scenes and stops adding a seen MGRS tile after 3 picks, which can leave whole tiles of an India
        city uncovered. Here: every MGRS tile touching the bbox gets its `per_tile` lowest-cloud scenes (< 20 % cloud), ordered by cloud
        so rasterio.merge keeps the clearest valid pixel first; extra scenes per tile fill orbit-edge no-data."""
        import requests
        body = dict(collections=["sentinel-2-l2a"], bbox=bbox, datetime=S2_DATETIME, limit=100, query={"eo:cloud_cover": {"lt": 20}},
                    sortby=[{"field": "properties.eo:cloud_cover", "direction": "asc"}])
        feats, url, pages = [], w9.STAC_URL, 0
        while url and pages < 10:
            r = requests.post(url, json=body, timeout=120); r.raise_for_status(); j = r.json(); feats += j.get("features", []); pages += 1
            nxt = [l for l in j.get("links", []) if l.get("rel") == "next"]
            url, body = (nxt[0]["href"], nxt[0].get("body", body)) if nxt else (None, None)
        by_tile = {}
        for f in feats:
            p = f.get("properties", {}); tile = str(p.get("grid:code") or p.get("mgrs:utm_zone"))
            if int(p.get("mgrs:utm_zone", -1)) != zone: continue          # one CRS per mosaic (rasterio.merge); coverage is checked after
            hrefs = {k: w9._asset_href(f, keys) for k, keys in [("blue", ("blue", "B02")), ("green", ("green", "B03")), ("red", ("red", "B04")),
                                                                 ("nir", ("nir", "B08", "nir08"))]}
            if all(hrefs.values()):
                by_tile.setdefault(tile, []).append(dict(id=f["id"], tile=tile, cloud=p.get("eo:cloud_cover"), hrefs=hrefs, bbox=f.get("bbox")))
        picked = [s for v in by_tile.values() for s in sorted(v, key=lambda s: s["cloud"])[:per_tile]]
        return sorted(picked, key=lambda s: s["cloud"])

    def build_mosaic_seq(scenes, bbox, path, c):
        """Same output as w9._build_metro_mosaic (rasterio.merge, method 'first', nodata 0, float32, scenes in cloud order) but one
        remote scene open at a time: merging all of Pune's 6 scenes in one call stalled reproducibly (each alone takes 2-19 s)."""
        from rasterio.merge import merge
        from rasterio.warp import transform_bounds
        bands = ("blue", "green", "red", "nir"); out = None; crs = None; transform = None; used = 0
        with w9.rasterio_env():
            for k, sc in enumerate(scenes):
                arrs = []
                for b in bands:
                    with rasterio.open(sc["hrefs"][b]) as ds:
                        if crs is None:
                            crs = ds.crs; bounds = transform_bounds("EPSG:4326", crs, *bbox, densify_pts=21)
                        assert ds.crs == crs, f"{sc['id']}: CRS {ds.crs} != {crs}"
                        m, tr_m = merge([ds], bounds=bounds, nodata=0, dtype="float32")
                        assert transform is None or tr_m == transform; transform = tr_m; arrs.append(m[0])
                x = np.stack(arrs)
                if out is None: out = x
                else:
                    fill = (out == 0) & (x != 0); out[fill] = x[fill]          # 'first': earlier (clearer) scene wins
                used += 1
                log(f"s2 {c}: scene {k + 1}/{len(scenes)} {sc['id']} · mosaic valid {100 * float((out[2] > 0).mean()):.1f} %"); ST["last"] = now(); progress()
        profile = dict(driver="GTiff", height=out.shape[1], width=out.shape[2], count=4, dtype="float32", crs=crs, transform=transform,
                       compress="deflate", tiled=True, blockxsize=256, blockysize=256, nodata=0)
        tmp = path.with_suffix(".tmp.tif")
        with rasterio.open(tmp, "w", **profile) as dst:
            dst.write(out); dst.update_tags(bands="blue,green,red,nir")
        tmp.replace(path)
        return str(crs), used

    def do_s2(c, a):
        with rasterio.open(run / "checkpoints/aef" / f"{c}.tif") as src:
            bb = rasterio.warp.transform_bounds(src.crs, "EPSG:4326", *src.bounds, densify_pts=21)
        bbox = [bb[0], bb[1], bb[2], bb[3]]
        zone = int(a["crs"].split(":")[1]) % 100                           # EPSG:326zz -> zz (all India cities are northern hemisphere)
        scenes = retry(lambda: select_scenes_cover(bbox, zone), f"stac {c}")
        if not scenes: raise RuntimeError(f"no S2 scenes < 20 % cloud in {S2_DATETIME}")
        atomic_json(run / "checkpoints/s2" / f"{c}_scenes.json", scenes)
        log(f"s2 {c}: {len(scenes)} scenes over MGRS {sorted({s['tile'] for s in scenes})}, cloud {[round(s['cloud'], 2) for s in scenes]}")
        mp = run / "checkpoints/s2" / f"{c}_bgrn.tif"; stage_p = mp.with_name(f"{c}_bgrn.check.tif")
        crs_s, n = retry(lambda: build_mosaic_seq(scenes, bbox, stage_p, c), f"mosaic {c}")
        # coverage at labelled building centroids: fail rather than silently fill S2 features with NaN
        lab = pd.read_parquet(run / "checkpoints/labels" / f"{c}.parquet", columns=["lon", "lat"])
        with rasterio.open(stage_p) as ds:
            xs, ys = pyproj.Transformer.from_crs("EPSG:4326", ds.crs, always_xy=True).transform(lab.lon.to_numpy(), lab.lat.to_numpy())
            vals = np.array([v[0] for v in ds.sample(zip(xs, ys), indexes=3)])
        cov = float((vals > 0).mean())
        atomic_json(run / "checkpoints/s2" / f"{c}_coverage.json", dict(scenes=n, building_coverage=cov, n_buildings=len(lab)))
        log(f"s2 {c}: mosaic {crs_s} from {n} scenes · S2 valid at {100 * cov:.1f} % of labelled buildings")
        if cov < 0.95: raise RuntimeError(f"S2 mosaic covers only {100 * cov:.1f} % of labelled buildings")
        stage_p.replace(mp)
    import rasterio.warp
    per_city_parallel("s2", do_s2, lambda c: run / "checkpoints/s2" / f"{c}_bgrn.tif", workers=int(os.environ.get("S2_CITY_WORKERS", "1")))

    # ------------------------------------------------ 6a per-building S2 features (CPU pool; before any CUDA use so fork is safe)
    def do_s2feat(c, a):
        crs = a["crs"]
        t = pd.read_parquet(run / "checkpoints/tiles" / f"{c}.parquet", columns=["bidx", "scope"])
        bl = pd.read_parquet(run / "checkpoints/tiles" / f"{c}_buildings.parquet")
        lab = pd.read_parquet(run / "checkpoints/labels" / f"{c}.parquet", columns=["id", "wkt"])
        assert (lab.id.to_numpy() == bl.id.to_numpy()).all()
        tr_ = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        need = sorted(set(t.bidx[t.scope].astype(int)))
        gk = tf(shapely.from_wkt(lab.wkt.to_numpy()[need]), tr_)
        area = dict(zip(need, bl.area.to_numpy()[need])); compact = dict(zip(need, 4 * np.pi * shapely.area(gk) / (shapely.length(gk) ** 2 + 1e-12)))
        import pickle
        mpath = str(run / "checkpoints/s2" / f"{c}_bgrn.tif")
        jobs = [(i, lab.wkt.iloc[i], float(area[i]), float(compact[i])) for i in need]
        jp = run / "checkpoints/s2" / f"{c}_jobs.pkl"; op = run / "checkpoints/s2" / f"{c}_rows.pkl"
        pickle.dump(jobs, open(jp, "wb"))
        # clean process + spawn pool: forking this (threaded) pipeline process deadlocked S2 workers once
        proc = subprocess.Popen([PY, str(ROOT / "scripts/week21_s2_worker.py"), mpath, str(jp), str(op), str(S2_WORKERS)],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=ROOT)
        t_last = time.time()
        for line in proc.stdout:
            line = line.strip()
            if line: log(f"s2feat {c}: {line}"); ST["last"] = now(); progress()
        if proc.wait(timeout=60) != 0 or not op.exists(): raise RuntimeError(f"S2 worker failed (exit {proc.returncode})")
        rows = pickle.load(open(op, "rb")); jp.unlink(); op.unlink()
        s2 = pd.DataFrame.from_dict(rows, orient="index")[w9.S2_FEATS].astype(np.float32)
        p = run / "checkpoints/s2" / f"{c}_feats.parquet"; tmp = p.with_suffix(".tmp.parquet"); s2.to_parquet(tmp); tmp.replace(p)
        log(f"s2feat {c}: {len(s2):,} buildings · s2_ok {int(s2.s2_ok.sum()):,} · {S2_WORKERS} workers")
    per_city("s2feat", do_s2feat, lambda c: run / "checkpoints/s2" / f"{c}_feats.parquet")

    # ------------------------------------------------ 6 week-19 features
    def ring_kernel(lo, hi):                                          # same as build_week19_tile_features.ring_kernel
        r = int(np.ceil(hi / 10)); yy, xx = np.mgrid[-r:r + 1, -r:r + 1] * 10.0; d_ = np.hypot(xx, yy)
        return ((d_ > lo) & (d_ <= hi)).astype(np.float64)
    kernels = [(lo, hi, ring_kernel(lo, hi)) for lo, hi in RINGS]

    def ring_sums(raw, rr, cc, c):
        """Per ring: (count, sum x, sum x^2) at the tile cells, = fftconvolve(., K, mode='same') on the full raster, computed on GPU in float64."""
        import torch
        dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
        H, W = raw.shape[1:]; R = max(K.shape[0] for _, _, K in kernels) // 2
        Kp = np.zeros((len(kernels), 2 * R + 1, 2 * R + 1))
        for j, (_, _, K) in enumerate(kernels):
            o = R - K.shape[0] // 2; Kp[j, o:o + K.shape[0], o:o + K.shape[1]] = K       # centred: 'same' offset is R for every ring
        shape = (H + 2 * R, W + 2 * R)
        KF = torch.fft.rfft2(torch.from_numpy(Kp).to(dev), s=shape)
        ri = torch.from_numpy(rr + R).to(dev); ci = torch.from_numpy(cc + R).to(dev)
        conv = lambda XF, j: torch.fft.irfft2(XF * KF[j], s=shape)[ri, ci]
        OF = torch.fft.rfft2(torch.ones((H, W), dtype=torch.float64, device=dev), s=shape)
        cnt = [torch.round(conv(OF, j)).cpu().numpy() for j in range(len(kernels))]; del OF
        s1 = [np.empty((len(rr), 64)) for _ in kernels]; s2 = [np.empty((len(rr), 64)) for _ in kernels]
        for b in range(64):
            x = torch.from_numpy(bg.dequantize(raw[b]).astype(np.float64)).to(dev)
            XF = torch.fft.rfft2(x, s=shape); X2F = torch.fft.rfft2(x * x, s=shape); del x
            for j in range(len(kernels)):
                s1[j][:, b] = conv(XF, j).cpu().numpy(); s2[j][:, b] = conv(X2F, j).cpu().numpy()
            del XF, X2F
            if b % 16 == 15: log(f"features {c}: rings band {b + 1}/64 on {dev}"); ST["last"] = now(); progress()
        if dev.type == "cuda": torch.cuda.empty_cache()
        return [(cnt[j], s1[j], s2[j]) for j in range(len(kernels))]
    FD = run / "features"

    def do_features(c, a):
        crs = a["crs"]
        t = pd.read_parquet(run / "checkpoints/tiles" / f"{c}.parquet")
        t = t[t.scope].reset_index(drop=True)
        bl = pd.read_parquet(run / "checkpoints/tiles" / f"{c}_buildings.parquet")
        lab = pd.read_parquet(run / "checkpoints/labels" / f"{c}.parquet", columns=["id", "wkt"])
        assert (lab.id.to_numpy() == bl.id.to_numpy()).all()
        with rasterio.Env(GDAL_NUM_THREADS="ALL_CPUS"), rasterio.open(run / "checkpoints/aef" / f"{c}.tif") as src:   # multithreaded deflate decode
            raw = src.read(); T = src.transform
        H, W = raw.shape[1:]
        cc = ((t.utm_x.to_numpy() - T.c) // 10).astype(int); rr = ((T.f - t.utm_y.to_numpy()) // 10).astype(int)
        assert (cc >= 0).all() and (cc < W).all() and (rr >= 0).all() and (rr < H).all()
        ae = bg.dequantize(raw[:, rr, cc]).T.astype(np.float32)
        ring_cols, ring_vals = [], []
        rings = ring_sums(raw, rr, cc, c)                                   # GPU float64 FFT, same sums as fftconvolve(mode="same")
        m_, s_ = [], []
        for j in range(len(kernels)):
            cnt, s1, s2 = rings[j]
            mu = s1 / cnt[:, None]; m_.append(mu); s_.append(np.sqrt(np.maximum(s2 / cnt[:, None] - mu * mu, 0)))
        del raw, rings
        for j, (_, hi, _) in enumerate(kernels):
            ring_vals += [m_[j], s_[j]]; ring_cols += [f"r{hi}_mean_{x}" for x in A] + [f"r{hi}_std_{x}" for x in A]
        need = sorted(set(t.bidx.astype(int)))
        s2 = pd.read_parquet(run / "checkpoints/s2" / f"{c}_feats.parquet")[w9.S2_FEATS]
        assert set(s2.index) == set(need), "S2 features do not match the tile buildings"
        out = pd.concat([t[["region", "utm_x", "utm_y", "tr", "tn", "tc", "scope", "bal", "bidx"]].reset_index(drop=True), pd.DataFrame(ae, columns=A),
                         pd.DataFrame(np.hstack(ring_vals).astype(np.float32), columns=ring_cols)], axis=1)
        out = out.join(s2.astype(np.float32), on="bidx")
        out["building_id"] = bl.id.to_numpy()[out.bidx.astype(int)]
        p = FD / "checkpoints" / f"{c}.parquet"; tmp = p.with_suffix(".tmp.parquet"); out.to_parquet(tmp, index=False); tmp.replace(p)
        st = dict(tiles=len(out), balanced=int(out.bal.sum()), buildings=len(need), s2_ok=int(s2.s2_ok.sum()))
        atomic_json(FD / "checkpoints" / f"{c}.json", st)
        log(f"features {c}: " + " · ".join(f"{k} {v:,}" for k, v in st.items()))
    per_city("features", do_features, lambda c: FD / "checkpoints" / f"{c}.parquet")
    (FD / "DONE").write_text(now())
    if args.skip_deck:
        log("--skip-deck: stopping after features"); return

    # ------------------------------------------------ 7 deck trials (unchanged week-19 code, India features)
    stage("deck", total=len(TRIALS) * len(CITY_LIST), unit="trial folds")
    cmd = [PY, str(ROOT / "scripts/run_week19_deck_rerun.py"), "--group", "classical", "--device", args.device,
           "--run-dir", str(run / "deck"), "--features", str(FD), "--only", ",".join(TRIALS)]
    log("deck: " + " ".join(cmd))
    proc = subprocess.Popen(cmd, stdout=open(run / "deck" / "stdout.log", "a"), stderr=subprocess.STDOUT, cwd=ROOT)
    while proc.poll() is None:
        time.sleep(30)
        try:
            dp = json.loads((run / "deck" / "progress_classical.json").read_text())
            ST.update(completed=dp.get("completed") or 0, city=f"{dp.get('trial')}/{dp.get('fold')}", last=dp.get("last_progress_at") or ST["last"])
        except Exception:
            pass
        progress()
    if proc.returncode != 0:
        raise RuntimeError(f"deck trials failed (exit {proc.returncode}); see {run / 'deck/job_classical.log'}")

    # ------------------------------------------------ 8 summary
    stage("summary", total=1, unit="")
    rows = []
    for t_ in TRIALS:
        td = run / "deck/trials" / t_
        s = json.loads((td / "score.json").read_text()); cf = json.loads((td / "config.json").read_text())
        rows.append(dict(trial=t_, kind=cf["kind"], spec=cf["spec"], n=s["n"], right3=s["right3"] / s["n"], right2=s["right2"] / s["n"], macro_f1=s["macro_f1"],
                         res_right=s["res"]["right3"] / s["res"]["n"], nres_right=s["nres"]["right3"] / s["nres"]["n"],
                         **{f"city_{r}": v["macro_f1"] for r, v in s["by_region"].items()}))
    df = pd.DataFrame(rows); df.to_csv(run / "results.csv", index=False)
    city_stats = {c: dict(tiles=json.loads((run / "checkpoints/tiles" / f"{c}.json").read_text()), features=json.loads((FD / "checkpoints" / f"{c}.json").read_text()),
                          aef=json.loads((run / "checkpoints/aef" / f"{c}.json").read_text())) for c in CITY_LIST}
    atomic_json(run / "summary.json", dict(status="completed", eval="India leave-one-city-out, balanced in-scope tiles, week-19 trial code",
                                           results=rows, cities=city_stats, runtime_seconds=round(time.time() - T0, 1), finished_at=now()))
    tick("all", "summary")
    (run / "DONE").write_text(now()); progress("completed"); log("done")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        (run / "FAILED").write_text(f"{now()}\n{e!r}\n{traceback.format_exc()}"); log("FAILED: " + repr(e)); progress("failed"); raise
