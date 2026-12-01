#!/usr/bin/env python3
"""Week 19 features for every in-scope AlphaEarth tile of the week-18 ground truth (extended labels, unknown excluded,
area 1:1, extra embeddings), so every deck experiment can be rerun on it.

Per tile (one row per AlphaEarth 10 m cell whose centre lies inside a kept building and no unknown footprint overlaps):
  ae (64)      the tile's own 2024 embedding, read from datasets/aef_box_rasters; must equal the week-18 embedding exactly
  rings (384)  per band mean and std of all AlphaEarth cells whose centre is at distance (0,50], (50,100], (100,200] m
               from the tile centre (full raster; week 8 used only cells in labelled-building bboxes)
  s2 (16)      week-9 features of the tile's building: same mosaics, same chip window, same texture-fixed formulas and
               score calibration (run_week9_ae_s2_nres_loro._features_from_chip); area and compactness in the box UTM zone
Plus a per-box building-index raster (which kept building's footprint contains each cell centre) for CNN/ViT masks.

Output: outputs/week19_tile_features/<ts>/checkpoints/<box>.parquet, <box>_bid.npy · job.log · progress.json · summary.json · DONE|FAILED
Resumable with --run-dir (boxes with a checkpoint are skipped).
"""
from __future__ import annotations

import argparse, importlib.util, json, os, sys, time, traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
W18 = (ROOT / "outputs/week18_labels_v2_unknown/latest").resolve()
RAST = ROOT / "datasets/aef_box_rasters"
OVT = ROOT / "datasets/overture_all_buildings"
MOS = ROOT / "outputs/week9_ae_s2_nres_loro/20261113_055624/artifacts/s2_mosaics"
A = [f"A{i:02d}" for i in range(64)]
RINGS = [(0, 50), (50, 100), (100, 200)]

ap = argparse.ArgumentParser(); ap.add_argument("--run-dir", type=Path, default=None); args = ap.parse_args()
run = args.run_dir or ROOT / "outputs/week19_tile_features" / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
(run / "checkpoints").mkdir(parents=True, exist_ok=True)
for m in ["DONE", "FAILED"]: (run / m).unlink(missing_ok=True)
lt = run.parent / "latest"; lt.unlink(missing_ok=True); lt.symlink_to(run.name)
(run / "job.pid").write_text(str(os.getpid()))
(run / "launch.txt").write_text(f"started_at={datetime.now(timezone.utc).isoformat()}\nargv={sys.argv}\nweek18={W18}\n")
T0 = time.time(); STARTED = datetime.now(timezone.utc).isoformat()
P = dict(stage="init", completed=0, total=10, last=STARTED, current=None)


def now(): return datetime.now(timezone.utc).isoformat()


def log(m):
    line = f"[{now()}] [{time.time() - T0:8.1f}s] {m}"; print(line, flush=True)
    with open(run / "job.log", "a") as f: f.write(line + "\n")


def progress(status="running"):
    el = time.time() - T0; d = P["completed"]; rate = d / el if d else None
    obj = dict(status=status, stage=P["stage"], current=P["current"], started_at=STARTED, updated_at=now(), last_progress_at=P["last"], completed=d,
               total=P["total"], unit="boxes", percent_complete=round(100 * d / P["total"], 1), eta_seconds=round((P["total"] - d) / rate) if rate else None,
               resources=dict(rss_gb=round(psutil.Process().memory_info().rss / 1e9, 2), ram_used_pct=psutil.virtual_memory().percent, load=os.getloadavg()),
               output=str(run))
    t = run / "progress.tmp"; t.write_text(json.dumps(obj, indent=1)); t.replace(run / "progress.json")


def ring_kernel(lo, hi):
    r = int(np.ceil(hi / 10))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1] * 10.0
    d = np.hypot(xx, yy)
    return ((d > lo) & (d <= hi)).astype(np.float64)


def main():
    import rasterio, rasterio.features, rasterio.windows, shapely, pyproj
    from rasterio.windows import from_bounds
    from scipy.signal import fftconvolve
    import build_building_bbox_grid_dataset as bg
    spec = importlib.util.spec_from_file_location("w9", ROOT / "scripts/run_week9_ae_s2_nres_loro.py")
    w9 = importlib.util.module_from_spec(spec); sys.modules["w9"] = w9; spec.loader.exec_module(w9)
    assert (W18 / "DONE").exists() and "extra_emb=True" in (W18 / "launch.txt").read_text(), "week-18 run with extra embeddings required"
    (run / "environment.txt").write_text(f"python={sys.executable}\ncpus={os.cpu_count()}\nweek18={W18}\nrings={RINGS}\n"
                                         f"s2_ratio_lo={w9.CONTRAST_RATIO_LO}\ns2_ratio_hi={w9.CONTRAST_RATIO_HI}\ns2_ratio_flip={w9.CONTRAST_RATIO_FLIP}\n"
                                         f"s2_use_ratio={w9.USE_CONTRAST_RATIO_IN_NRES}\n")
    tiles_all = pd.read_parquet(W18 / "artifacts/ae_tiles.parquet", columns=["region", "utm_x", "utm_y", "tr", "tn", "tc", "scope", "bal"])
    lab = pd.read_parquet(W18 / "artifacts/buildings.parquet", columns=["id", "region", "crs", "y_res", "area", "kept"])
    kernels = [ring_kernel(lo, hi) for lo, hi in RINGS]
    summ = {}
    for reg in sorted(lab.region.unique()):
        P.update(current=reg, stage="box"); progress()
        ck = run / "checkpoints" / f"{reg}.parquet"
        if ck.exists():
            log(f"{reg}: reuse"); P["completed"] += 1; progress(); continue
        t1 = time.time()
        ckb = pd.read_parquet(W18 / "checkpoints/ae" / f"{reg}.parquet", columns=["bidx", "utm_x", "utm_y"])
        t = tiles_all[(tiles_all.region == reg) & tiles_all.scope].merge(ckb, on=["utm_x", "utm_y"], how="left")
        assert t.bidx.notna().all() and t[["utm_x", "utm_y"]].duplicated().sum() == 0
        crs = lab.crs[lab.region == reg].iloc[0]
        with rasterio.open(RAST / f"{reg}.tif") as src:
            raw = src.read(); T = src.transform; assert str(src.crs) == crs
        H, W = raw.shape[1:]
        cc = ((t.utm_x.to_numpy() - T.c) // 10).astype(int); rr = ((T.f - t.utm_y.to_numpy()) // 10).astype(int)
        assert (cc >= 0).all() and (cc < W).all() and (rr >= 0).all() and (rr < H).all()
        ae = bg.dequantize(raw[:, rr, cc]).T.astype(np.float32)
        # exactness vs week-18 embeddings (building_cells + extra)
        emb = pd.read_parquet(ROOT / "datasets/building_bbox_grid/building_cells.parquet", columns=["crs", "utm_x", "utm_y"] + A, filters=[("crs", "==", crs)])
        extra = [pd.read_parquet(p) for p in (ROOT / "datasets/aef_cells_extra" / reg).glob("*.parquet")]
        emb = pd.concat([emb] + extra, ignore_index=True).drop_duplicates(["crs", "utm_x", "utm_y"])
        chk = t[["utm_x", "utm_y"]].reset_index().merge(emb, on=["utm_x", "utm_y"], how="left")
        assert chk[A].notna().all().all(), "tile without stored embedding"
        diff = float(np.abs(chk.sort_values("index")[A].to_numpy(np.float32) - ae).max())
        assert diff == 0.0, f"{reg}: raster vs stored embedding differ (max {diff})"
        # rings over the full raster (exact sums by FFT convolution, float64)
        x = bg.dequantize(raw).astype(np.float64); del raw
        ring_cols, ring_vals = [], []
        for (lo, hi), K in zip(RINGS, kernels):
            cnt = np.rint(fftconvolve(np.ones((H, W)), K, mode="same"))[rr, cc]
            m_ = np.empty((len(t), 64)); s_ = np.empty((len(t), 64))
            for b in range(64):
                s1 = fftconvolve(x[b], K, mode="same")[rr, cc]; s2 = fftconvolve(x[b] * x[b], K, mode="same")[rr, cc]
                mu = s1 / cnt; m_[:, b] = mu; s_[:, b] = np.sqrt(np.maximum(s2 / cnt - mu * mu, 0))
            ring_vals += [m_, s_]; ring_cols += [f"r{hi}_mean_{a}" for a in A] + [f"r{hi}_std_{a}" for a in A]
        del x
        # building-index raster for CNN/ViT masks (kept buildings of this box; centre-inside rule)
        lb = lab[(lab.region == reg)]
        kept = lb[lb.kept]
        o = pd.read_parquet(OVT / f"{reg}.parquet", columns=["id", "wkt", "lon", "lat"]).drop_duplicates("id").set_index("id")
        tr_ = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        gk = shapely.transform(shapely.from_wkt(o.loc[kept.id, "wkt"].to_numpy()), lambda xy: np.column_stack(tr_.transform(xy[:, 0], xy[:, 1])))
        bid = rasterio.features.rasterize(((g, int(i)) for g, i in zip(gk, kept.index)), out_shape=(H, W), transform=T, fill=-1, dtype="int32")
        np.save(run / "checkpoints" / f"{reg}_bid.npy", bid)
        # S2 + footprint per kept building (week-9 code path, true UTM area / compactness)
        P["stage"] = "s2"; progress()
        area = dict(zip(kept.index, kept.area)); compact = dict(zip(kept.index, 4 * np.pi * shapely.area(gk) / (shapely.length(gk) ** 2 + 1e-12)))
        need = set(t.bidx.astype(int))
        rows = {}
        with w9.rasterio_env(), rasterio.open(MOS / f"{reg}_bgrn.tif") as ds:
            trm = pyproj.Transformer.from_crs("EPSG:4326", ds.crs, always_xy=True)
            for i in need:
                g = shapely.from_wkt(o.loc[lab.id[i], "wkt"]); minx, miny, maxx, maxy = g.bounds
                xs, ys = trm.transform([minx, maxx, minx, maxx], [miny, miny, maxy, maxy]); rb = (min(xs), min(ys), max(xs), max(ys))
                win = from_bounds(*rb, transform=ds.transform)
                if win.width < 8 or win.height < 8:
                    cx, cy = (rb[0] + rb[2]) / 2, (rb[1] + rb[3]) / 2
                    pad = max(ds.res[0] * 8, (rb[2] - rb[0]) / 2, (rb[3] - rb[1]) / 2)
                    win = from_bounds(cx - pad, cy - pad, cx + pad, cy + pad, transform=ds.transform)
                chip = ds.read(window=win, boundless=True, fill_value=0).astype(np.float32)
                if (chip[2] > 0).sum() >= 4:
                    f = w9._features_from_chip(chip[0], chip[1], chip[2], chip[3], area_m2=area[i], compactness=compact[i])
                else:
                    eq = float(2 * np.sqrt(area[i] / np.pi))
                    f = {k: np.nan for k in w9.S2_FEATS}; f.update(fp_area_m2=area[i], fp_equiv_diam_m=eq, fp_compactness=compact[i], s2_ok=0.0, s2_n_pix=0.0)
                rows[i] = f
        s2 = pd.DataFrame.from_dict(rows, orient="index")[w9.S2_FEATS]
        out = pd.concat([t.reset_index(drop=True), pd.DataFrame(ae, columns=A), pd.DataFrame(np.hstack(ring_vals).astype(np.float32), columns=ring_cols)], axis=1)
        out = out.join(s2.astype(np.float32), on="bidx")
        out["building_id"] = lab.id.to_numpy()[out.bidx.astype(int)]
        tmp = ck.with_suffix(".tmp.parquet"); out.to_parquet(tmp, index=False); tmp.replace(ck)
        summ[reg] = dict(tiles=len(out), balanced=int(out.bal.sum()), buildings=len(need), s2_ok=int(s2.s2_ok.sum()), raster=f"{W}x{H}", ae_check_max_diff=diff,
                         seconds=round(time.time() - t1, 1))
        log(f"{reg}: {len(out):,} tiles ({int(out.bal.sum()):,} balanced) · {len(need):,} buildings, S2 ok {int(s2.s2_ok.sum()):,} · AE exact (diff {diff}) · {time.time() - t1:.0f}s")
        P["completed"] += 1; P["last"] = now(); progress()
    (run / "summary.json").write_text(json.dumps(dict(status="completed", boxes=summ, runtime_seconds=round(time.time() - T0, 1), week18=str(W18)), indent=1))
    (run / "DONE").write_text(now()); progress("completed"); log("done")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        (run / "failures.txt").write_text(traceback.format_exc()); (run / "FAILED").write_text(f"{now()}\n{e!r}\n"); log("FAILED: " + repr(e)); progress("failed"); raise
