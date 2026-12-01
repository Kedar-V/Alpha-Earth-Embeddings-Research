#!/usr/bin/env python3
"""Week 20: the deck's AlphaEarth regression trials on 3-way balanced tiles (residential : non-residential : empty = 1 : 1 : 1 per box).

Ground truth = week 18 (extended labels, unknown footprints excluded, area 1:1 buildings) plus EMPTY tiles:
  res / non-res   the week-18 balanced tiles, unchanged (AlphaEarth grid: week-19 feature rows with bal = True)
  empty           10 m cells sampled uniformly at random from ANYWHERE in the box (cell centre inside the box's lon/lat bbox), kept when
                  labelled-footprint cover (tr + tn) < 0.15 AND no other Overture footprint overlaps the cell (unknown/ambiguous class,
                  or a labelled footprint whose centroid lies outside the box). Same count per box as each building class. Seed 42.
                  AlphaEarth: embedding must be valid in all 64 bands. GHSL: built and NRES both valid.
No S2, footprint-shape or footprint-mask input is used (an empty cell has no building, so those inputs would give the class away):
only the tile's own 64-d embedding and the 50/100/200 m ring statistics computed from the full box raster (same code as week 19).

Trials (regression on (tr, tn); leave-one-box-out; train on 3-way balanced tiles of nine boxes, test on the tenth):
  r_ridge_ae, r_pls12_ae, r_xgb_ae, ab_ae, r_ridge_rings, r_xgb_rings, r_xgb_rings_scaled   (week-19 model settings)
Score: 3-class rule (empty if pr + pn < 0.15, else larger share), per-class right, 3-class macro F1, MAE of the res and non-res fractions.
GHSL baseline: GHS-BUILT-S + NRES 2018 on its own grid, week-18 balanced res/non-res tiles + GHSL-grid empty tiles drawn the same way.

  python scripts/run_week20_three_way_reg.py [--device cuda:0] [--run-dir outputs/week20_three_way_reg/<ts>] [--only t1,t2] [--folds N]

Run dir: job.log · job.pid · launch.txt · environment.txt · progress.json · summary.json · results.csv · DONE|FAILED ·
checkpoints/{empty_ae,empty_ghsl}/<box>.parquet · trials/<trial>/folds/<nn>_<box>/{preds.parquet,metrics.json,DONE} · metrics.jsonl.
Resumable with --run-dir: finished boxes, folds and trials are skipped.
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
W18 = (ROOT / "outputs/week18_labels_v2_unknown/latest").resolve()
FEAT = (ROOT / "outputs/week19_tile_features/latest").resolve()
RAST = ROOT / "datasets/aef_box_rasters"
OVT = ROOT / "datasets/overture_all_buildings"
MOLL = "ESRI:54009"
SEED, SHARE_MAX, CELL = 42, 0.15, 10.0
A = [f"A{i:02d}" for i in range(64)]
RINGS = [(0, 50), (50, 100), (100, 200)]
RING = [f"r{hi}_{s}_{a}" for _, hi in RINGS for s in ("mean", "std") for a in A]
XGB_BASE = dict(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0, tree_method="hist")
TRIALS = {   # id -> (features, model, spec), settings as week 19
    "r_ridge_ae":         (A, "ridge:1", "StandardScaler + Ridge(alpha=1), AE 64"),
    "r_pls12_ae":         (A, "pls_reg:12", "z-score + PLS k=12 fraction head, AE 64"),
    "r_xgb_ae":           (A, "xgb_native", "native multi-output XGB (300 trees), AE 64"),
    "ab_ae":              (A, "xgb_multi", "MultiOutputRegressor(XGB 300 trees), AE 64"),
    "r_ridge_rings":      (A + RING, "ridge:10", "StandardScaler + Ridge(alpha=10), AE + rings 448"),
    "r_xgb_rings":        (A + RING, "xgb_multi", "MultiOutputRegressor(XGB 300 trees), AE + rings 448 (week 10 without S2)"),
    "r_xgb_rings_scaled": (A + RING, "xgb_multi_scaled", "XGB 1800 trees, lr 0.025, colsample 0.172, AE + rings 448 (week 15 without S2)"),
}

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cuda:0"); ap.add_argument("--run-dir", type=Path)
ap.add_argument("--only", default="", help="comma list of trials, run in this order"); ap.add_argument("--folds", type=int, default=0)
ap.add_argument("--worker", default="", help="tag for parallel workers sharing one run dir: job_<tag>.log, progress_<tag>.json, job_<tag>.pid")
ap.add_argument("--aggregate", action="store_true", help="only write results.csv / summary.json from finished trials")
args = ap.parse_args()
TAG = f"_{args.worker}" if args.worker else ""
base = ROOT / "outputs/week20_three_way_reg"
run = args.run_dir or base / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
for sub in ["checkpoints/empty_ae", "checkpoints/empty_ghsl", "trials", "failures"]:
    (run / sub).mkdir(parents=True, exist_ok=True)
for m in ["DONE", f"FAILED{TAG}"]:
    (run / m).unlink(missing_ok=True)
if not args.run_dir:
    lt = base / "latest"; lt.unlink(missing_ok=True); lt.symlink_to(run.name)
T0 = time.time(); STARTED = datetime.now(timezone.utc).isoformat()
P = dict(stage="init", completed=0, total=None, unit="", trial=None, fold=None, done_folds=0, total_folds=0, failed=0, last=STARTED)


def now(): return datetime.now(timezone.utc).isoformat()
def atomic_json(p, o): t = Path(f"{p}.{os.getpid()}.tmp"); t.write_text(json.dumps(o, indent=1, default=float)); t.replace(p)


def log(m):
    line = f"[{now()}] [{time.time() - T0:8.1f}s] {m}"; print(line, flush=True)
    with open(run / f"job{TAG}.log", "a") as f: f.write(line + "\n")


def gpus():
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,temperature.gpu", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=5).stdout
        return [dict(zip(["gpu", "util_pct", "mem_used_mb", "temp_c"], map(int, l.split(", ")))) for l in o.strip().splitlines()]
    except Exception:
        return None


def progress(status="running"):
    el = time.time() - T0; d, t = P["completed"], P["total"]
    rate = d / max(1e-9, time.time() - P.get("stage_t0", T0)) if d else None
    df, tf = P["done_folds"], P["total_folds"]
    obj = dict(status=status, stage=P["stage"], started_at=STARTED, updated_at=now(), last_progress_at=P["last"], elapsed_seconds=round(el),
               stage_completed=d, stage_total=t, stage_unit=P["unit"], stage_eta_seconds=round((t - d) / rate) if rate and t else None,
               trial=P["trial"], fold=P["fold"], folds_completed=df, folds_total=tf, folds_failed=P["failed"],
               percent_folds=round(100 * df / tf, 1) if tf else None,
               resources=dict(rss_gb=round(psutil.Process().memory_info().rss / 1e9, 2), ram_used_pct=psutil.virtual_memory().percent,
                              load=os.getloadavg(), gpus=gpus(), disk_free_gb=round(psutil.disk_usage(str(run)).free / 1e9, 1)),
               worker=args.worker or None, device=args.device, pid=os.getpid(), output=str(run))
    atomic_json(run / f"progress{TAG}.json", obj)


def stage(name, total=None, unit=""):
    P.update(stage=name, completed=0, total=total, unit=unit, stage_t0=time.time()); log(f"stage {name}" + (f" ({total} {unit})" if total else "")); progress()


def tick(): P["completed"] += 1; P["last"] = now(); progress()


def cls3(r, n):
    r, n = np.nan_to_num(r), np.nan_to_num(n)
    return np.where(r + n < SHARE_MAX, "empty", np.where(r >= n, "res", "nres"))


CLS = ("res", "nres", "empty")


def score(pred3, tc, pr, pn, tr, tn, region):
    f1 = []
    for c in CLS:
        tp = ((pred3 == c) & (tc == c)).sum(); fp = ((pred3 == c) & (tc != c)).sum(); fn = ((pred3 != c) & (tc == c)).sum()
        f1.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    er, en = np.abs(pr - tr), np.abs(pn - tn)
    o = dict(n=int(len(tc)), right3=int((pred3 == tc).sum()), macro_f1_3=float(np.mean(f1)), f1=dict(zip(CLS, map(float, f1))),
             mae_res=float(er.mean()), mae_nres=float(en.mean()), mae_mean=float((er.mean() + en.mean()) / 2),
             called=dict(zip(CLS, [int((pred3 == c).sum()) for c in CLS])))
    for c in CLS:
        m = tc == c; o[c] = dict(n=int(m.sum()), right=int((pred3[m] == c).sum()), mae_mean=float((er[m].mean() + en[m].mean()) / 2) if m.any() else None)
    o["by_region"] = {r: dict(n=int((region == r).sum()), right3=int(((pred3 == tc) & (region == r)).sum()),
                              mae_mean=float((er[region == r].mean() + en[region == r].mean()) / 2)) for r in sorted(set(region))}
    return o


# ----------------------------------------------------------------- footprints for the empty test
def footprints(reg, crs, lab_ids):
    import pyproj, shapely
    o = pd.read_parquet(OVT / f"{reg}.parquet", columns=["id", "wkt"]).drop_duplicates("id")
    tr = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    g = shapely.transform(shapely.from_wkt(o.wkt.to_numpy()), lambda xy: np.column_stack(tr.transform(xy[:, 0], xy[:, 1])))
    lab = lab_ids.reindex(o.id.to_numpy())               # y_res for labelled in-box footprints, NaN otherwise
    y = lab.to_numpy()
    return g[y == 1], g[y == 0], g[np.isnan(y)]


def cover(boxes, fp_res, fp_nres, fp_other):
    """(tr, tn, other_overlap) per cell, same union/intersection rule as week 18."""
    import shapely
    from shapely import STRtree
    out = []
    for fp in (fp_res, fp_nres):
        v = np.zeros(len(boxes))
        if len(fp):
            ci, fi = STRtree(fp).query(boxes, predicate="intersects")
            if len(ci):
                o = np.argsort(ci, kind="stable"); ci, fi = ci[o], fi[o]
                st = np.r_[0, np.nonzero(np.diff(ci))[0] + 1]; en = np.r_[st[1:], len(ci)]
                for a0, a1 in zip(st, en):
                    v[ci[a0]] = shapely.area(shapely.intersection(boxes[ci[a0]], shapely.union_all(fp[fi[a0:a1]])))
        out.append(v / (CELL * CELL))
    oth = np.zeros(len(boxes), dtype=bool)
    if len(fp_other):
        ci, fi = STRtree(fp_other).query(boxes, predicate="intersects")
        if len(ci):
            a = shapely.area(shapely.intersection(boxes[ci], fp_other[fi])); oth[np.unique(ci[a > 0])] = True
    return out[0], out[1], oth


def draw_empty(cx, cy, need, fps, rng, taken):
    """Sample candidate cells (centres cx, cy) in random order until `need` empties are accepted."""
    import shapely
    order = rng.permutation(len(cx)); acc, tried, pos = [], 0, 0
    TR, TN = [], []
    while len(acc) < need and pos < len(order):
        b = order[pos: pos + max(4 * (need - len(acc)), 2000)]; pos += len(b)
        b = b[[(int(round(cx[i])), int(round(cy[i]))) not in taken for i in b]] if taken else b
        boxes = shapely.box(cx[b] - 5, cy[b] - 5, cx[b] + 5, cy[b] + 5)
        tr, tn, oth = cover(boxes, *fps); ok = ((tr + tn) < SHARE_MAX) & ~oth; tried += len(b)
        k = np.nonzero(ok)[0][: need - len(acc)]
        acc += list(b[k]); TR += list(tr[k]); TN += list(tn[k])
    if len(acc) < need:
        raise RuntimeError(f"only {len(acc)} empty cells found, {need} needed")
    return np.array(acc), np.array(TR), np.array(TN), tried


def ring_kernel(lo, hi):
    r = int(np.ceil(hi / 10)); yy, xx = np.mgrid[-r:r + 1, -r:r + 1] * 10.0; d = np.hypot(xx, yy)
    return ((d > lo) & (d <= hi)).astype(np.float64)


# ----------------------------------------------------------------- stage 1: empty tiles on the AlphaEarth grid (+ features)
def empty_ae(regions, need_ae, lab_y, crs_of):
    import pyproj, rasterio
    from scipy.signal import fftconvolve
    import build_building_type_dataset as bt
    import build_building_bbox_grid_dataset as bg
    stage("empty_ae", total=len(regions), unit="boxes")
    kernels = [ring_kernel(lo, hi) for lo, hi in RINGS]
    for bi, reg in enumerate(regions):
        ck = run / "checkpoints/empty_ae" / f"{reg}.parquet"
        if ck.exists(): log(f"empty AE {reg}: reuse"); tick(); continue
        t1 = time.time(); crs = crs_of[reg]
        with rasterio.open(RAST / f"{reg}.tif") as src:
            raw = src.read(); T = src.transform; nod = src.nodata; assert str(src.crs) == crs
        H, W = raw.shape[1:]
        rr, cc = np.mgrid[0:H, 0:W]; rr, cc = rr.ravel(), cc.ravel()
        cx, cy = T.c + (cc + .5) * CELL, T.f - (rr + .5) * CELL
        lon, lat = pyproj.Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(cx, cy)
        x0, y0, x1, y1 = bt.US_REGIONS[reg]
        valid = (raw != nod).all(0).ravel() if nod is not None else np.ones(H * W, bool)
        inb = (lon >= x0) & (lon <= x1) & (lat >= y0) & (lat <= y1) & valid
        taken = set(map(tuple, pd.read_parquet(FEAT / "checkpoints" / f"{reg}.parquet", columns=["utm_x", "utm_y"]).to_numpy().astype(int).tolist()))
        fps = footprints(reg, crs, lab_y)
        idx = np.nonzero(inb)[0]
        acc, tr, tn, tried = draw_empty(cx[idx], cy[idx], need_ae[reg], fps, np.random.default_rng(SEED + bi), taken)
        sel = idx[acc]; r_, c_ = rr[sel], cc[sel]
        ae = bg.dequantize(raw[:, r_, c_]).T.astype(np.float32)
        x = bg.dequantize(raw).astype(np.float64); del raw
        ring_vals = []
        for K in kernels:
            cnt = np.rint(fftconvolve(np.ones((H, W)), K, mode="same"))[r_, c_]
            m_ = np.empty((len(sel), 64)); s_ = np.empty((len(sel), 64))
            for b in range(64):
                s1 = fftconvolve(x[b], K, mode="same")[r_, c_]; s2 = fftconvolve(x[b] * x[b], K, mode="same")[r_, c_]
                mu = s1 / cnt; m_[:, b] = mu; s_[:, b] = np.sqrt(np.maximum(s2 / cnt - mu * mu, 0))
            ring_vals += [m_, s_]
        del x
        d = pd.DataFrame(dict(region=reg, utm_x=np.round(cx[sel]).astype(int), utm_y=np.round(cy[sel]).astype(int), tr=tr, tn=tn, tc="empty"))
        d = pd.concat([d, pd.DataFrame(ae, columns=A), pd.DataFrame(np.hstack(ring_vals).astype(np.float32), columns=RING)], axis=1)
        assert (cls3(d.tr.to_numpy(), d.tn.to_numpy()) == "empty").all() and not d[["utm_x", "utm_y"]].duplicated().any()
        tmp = ck.with_suffix(".tmp.parquet"); d.to_parquet(tmp, index=False); tmp.replace(ck)
        log(f"empty AE {reg}: {len(d):,} accepted of {tried:,} tried ({len(d) / tried:.1%}) · {int(inb.sum()):,} valid cells in box · "
            f"mean cover {float((tr + tn).mean()):.4f} · {time.time() - t1:.0f}s"); tick()


# ----------------------------------------------------------------- stage 2: empty tiles on the GHSL grid
def empty_ghsl(regions, need_gh, lab_y):
    import pyproj, rasterio, rasterio.merge
    import build_building_type_dataset as bt
    spec = importlib.util.spec_from_file_location("w6", ROOT / "scripts/eval_week6_overture_polygon_mae.py")
    w6 = importlib.util.module_from_spec(spec); sys.modules["w6"] = w6; spec.loader.exec_module(w6)
    mos = w6.DualMosaic.open()
    stage("empty_ghsl", total=len(regions), unit="boxes")
    for bi, reg in enumerate(regions):
        ck = run / "checkpoints/empty_ghsl" / f"{reg}.parquet"
        if ck.exists(): log(f"empty GHSL {reg}: reuse"); tick(); continue
        t1 = time.time(); x0, y0, x1, y1 = bt.US_REGIONS[reg]
        lo = np.r_[np.linspace(x0, x1, 50), np.full(50, x1), np.linspace(x1, x0, 50), np.full(50, x0)]
        la = np.r_[np.full(50, y0), np.linspace(y0, y1, 50), np.full(50, y1), np.linspace(y1, y0, 50)]
        mx, my = pyproj.Transformer.from_crs("EPSG:4326", MOLL, always_xy=True).transform(lo, la)
        bounds = (mx.min() - 20, my.min() - 20, mx.max() + 20, my.max() + 20); di = mos.datasets_for_bounds(*bounds)
        bu, Tg = rasterio.merge.merge([mos.s_ds[i] for i in di], bounds=bounds, nodata=255)
        nr, Tn = rasterio.merge.merge([mos.nres_ds[i] for i in di], bounds=bounds, nodata=255)
        assert Tg == Tn; bu, nr = bu[0], nr[0]
        rr, cc = np.nonzero((bu != 255) & (nr != 255))
        cx, cy = Tg.c + (cc + .5) * CELL, Tg.f - (rr + .5) * CELL
        lon, lat = pyproj.Transformer.from_crs(MOLL, "EPSG:4326", always_xy=True).transform(cx, cy)
        inb = np.nonzero((lon >= x0) & (lon <= x1) & (lat >= y0) & (lat <= y1))[0]
        fps = footprints(reg, MOLL, lab_y)
        acc, tr, tn, tried = draw_empty(cx[inb], cy[inb], need_gh[reg], fps, np.random.default_rng(10_000 + SEED + bi), None)
        sel = inb[acc]
        pr, pn, valid = w6.raw_to_soft(bu[rr[sel], cc[sel]], nr[rr[sel], cc[sel]]); assert valid.all()
        d = pd.DataFrame(dict(region=reg, mx=cx[sel], my=cy[sel], tr=tr, tn=tn, tc="empty", pr=pr, pn=pn))
        tmp = ck.with_suffix(".tmp.parquet"); d.to_parquet(tmp, index=False); tmp.replace(ck)
        log(f"empty GHSL {reg}: {len(d):,} accepted of {tried:,} tried · GHSL calls {int((cls3(pr, pn) == 'empty').sum()):,} of them empty · {time.time() - t1:.0f}s"); tick()


# ----------------------------------------------------------------- stage 3: trials
def fit_predict(model, Xtr, ytr, Xte, device):
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import Ridge
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.multioutput import MultiOutputRegressor
    from xgboost import XGBRegressor
    sc = StandardScaler().fit(Xtr); Xtr = sc.transform(Xtr); Xte = sc.transform(Xte)
    name, _, arg = model.partition(":")
    if name == "ridge": p = Ridge(alpha=float(arg)).fit(Xtr, ytr).predict(Xte)
    elif name == "pls_reg": p = PLSRegression(n_components=int(arg), scale=False).fit(Xtr, ytr).predict(Xte)
    elif name == "xgb_native":
        p = XGBRegressor(**XGB_BASE, objective="reg:squarederror", multi_strategy="one_output_per_tree", device=device, random_state=SEED, n_jobs=8,
                         verbosity=0).fit(Xtr, ytr).predict(Xte)
    elif name in ("xgb_multi", "xgb_multi_scaled"):
        kw = dict(XGB_BASE); kw.update(dict(n_estimators=1800, learning_rate=0.025, colsample_bytree=0.172) if name == "xgb_multi_scaled" else {})
        p = MultiOutputRegressor(XGBRegressor(**kw, objective="reg:squarederror", device=device, random_state=SEED, n_jobs=8, verbosity=0)).fit(Xtr, ytr).predict(Xte)
    else: raise ValueError(model)
    return p[:, 0], p[:, 1]


def run_trial(tid, d, regions):
    feats, model, spec = TRIALS[tid]
    td = run / "trials" / tid; (td / "folds").mkdir(parents=True, exist_ok=True)
    if (td / "DONE").exists(): log(f"{tid}: reuse"); P["done_folds"] += len(regions); return
    atomic_json(td / "config.json", dict(trial=tid, model=model, spec=spec, n_features=len(feats), target="(tr, tn) fractions", seed=SEED,
                                         train="3-way balanced tiles of the other nine boxes", test="3-way balanced tiles of the held-out box"))
    X = np.nan_to_num(d[feats].to_numpy(np.float32)); Y = d[["tr", "tn"]].to_numpy(np.float32); preds = []
    for i, reg in enumerate(regions):
        P.update(trial=tid, fold=reg); progress()
        fd = td / "folds" / f"{i:02d}_{reg}"; fd.mkdir(exist_ok=True)
        if (fd / "DONE").exists(): preds.append(pd.read_parquet(fd / "preds.parquet")); P["done_folds"] += 1; continue
        t1 = time.time(); te = (d.region == reg).to_numpy()
        try:
            pr, pn = fit_predict(model, X[~te], Y[~te], X[te], args.device)
        except Exception as e:
            P["failed"] += 1; (fd / "FAILED").write_text(traceback.format_exc())
            with open(run / "failures/failures.jsonl", "a") as f: f.write(json.dumps(dict(trial=tid, box=reg, error=repr(e), at=now())) + "\n")
            log(f"{tid} {reg}: FAILED {e!r}"); raise
        q = d.loc[te, ["region", "utm_x", "utm_y", "tc", "tr", "tn"]].copy(); q["pr"], q["pn"] = np.clip(pr, 0, 1), np.clip(pn, 0, 1)
        if not np.isfinite(q[["pr", "pn"]].to_numpy()).all(): raise RuntimeError(f"{tid} {reg}: non-finite predictions")
        q["pred3"] = cls3(q.pr.to_numpy(), q.pn.to_numpy())
        tmp = fd / "preds.tmp.parquet"; q.to_parquet(tmp, index=False); tmp.replace(fd / "preds.parquet")
        s = score(q.pred3.to_numpy(), q.tc.to_numpy(), q.pr.to_numpy(), q.pn.to_numpy(), q.tr.to_numpy(), q.tn.to_numpy(), q.region.to_numpy()); s.pop("by_region")
        s.update(trial=tid, box=reg, n_train=int((~te).sum()), seconds=round(time.time() - t1, 1))
        atomic_json(fd / "metrics.json", s); (fd / "DONE").write_text(now())
        with open(run / f"metrics{TAG}.jsonl", "a") as f: f.write(json.dumps(s) + "\n")
        log(f"{tid} {reg}: right {s['right3']:,}/{s['n']:,} ({s['right3'] / s['n']:.3f}) · res {s['res']['right'] / s['res']['n']:.3f} · "
            f"nres {s['nres']['right'] / s['nres']['n']:.3f} · empty {s['empty']['right'] / s['empty']['n']:.3f} · MAE {s['mae_mean']:.4f} · {s['seconds']}s")
        preds.append(q); P["done_folds"] += 1; P["last"] = now(); progress()
    q = pd.concat(preds, ignore_index=True)
    atomic_json(td / "score.json", score(q.pred3.to_numpy(), q.tc.to_numpy(), q.pr.to_numpy(), q.pn.to_numpy(), q.tr.to_numpy(), q.tn.to_numpy(), q.region.to_numpy()))
    (td / "DONE").write_text(now())


def row(name, spec, s):
    return dict(trial=name, spec=spec, n=s["n"], right3=s["right3"] / s["n"], macro_f1_3=s["macro_f1_3"], mae_mean=s["mae_mean"], mae_res=s["mae_res"], mae_nres=s["mae_nres"],
                res_right=s["res"]["right"] / s["res"]["n"], nres_right=s["nres"]["right"] / s["nres"]["n"], empty_right=s["empty"]["right"] / s["empty"]["n"],
                **{f"box_{r}": v["right3"] / v["n"] for r, v in s["by_region"].items()})


def aggregate():
    stage("aggregate")
    gs = json.loads((run / "ghsl_score.json").read_text())
    done = [t for t in TRIALS if (run / "trials" / t / "DONE").exists()]
    rows = [row(t, TRIALS[t][2], json.loads((run / "trials" / t / "score.json").read_text())) for t in done]
    rows.append(row("ghsl_baseline", "GHS-BUILT-S + NRES 2018 on its own grid, 3-way balanced", gs))
    pd.DataFrame(rows).sort_values("right3", ascending=False).to_csv(run / "results.csv", index=False)
    missing = [t for t in TRIALS if t not in done]
    atomic_json(run / "summary.json", dict(status="completed" if not missing else "partial", trials=done, missing=missing, results=rows, ghsl=gs,
                                           tile_counts=json.loads((run / "tile_counts.json").read_text()),
                                           ground_truth=str(W18), features=str(FEAT), finished_at=now()))
    if not missing: (run / "DONE").write_text(now())
    log(f"aggregate: {len(rows)} rows · missing {missing}")


def main():
    if args.aggregate:
        aggregate(); return
    (run / f"job{TAG}.pid").write_text(str(os.getpid()))
    with open(run / "launch.txt", "a") as f:
        f.write(f"started_at={now()}\nargv={sys.argv}\ndevice={args.device}\nworker={args.worker}\nweek18={W18}\nweek19_features={FEAT}\n")
    import xgboost, sklearn
    (run / "environment.txt").write_text(f"python={sys.executable}\nhost={platform.node()}\ncpus={os.cpu_count()}\ngpus={json.dumps(gpus())}\n"
                                         f"xgboost={xgboost.__version__}\nsklearn={sklearn.__version__}\nseed={SEED}\nshare_max={SHARE_MAX}\nrings={RINGS}\n")
    assert (W18 / "DONE").exists() and (FEAT / "DONE").exists()
    lab = pd.read_parquet(W18 / "artifacts/buildings.parquet", columns=["id", "region", "crs", "y_res"])
    regions = sorted(lab.region.unique()); crs_of = lab.drop_duplicates("region").set_index("region").crs.to_dict()
    lab_y = lab.drop_duplicates("id").set_index("id").y_res.astype(float)

    # building tiles: week-19 feature rows with bal = True (res/non-res 1:1 per box, AlphaEarth grid)
    stage("load_building_tiles", total=len(regions), unit="boxes")
    parts = []
    for reg in regions:
        parts.append(pd.read_parquet(FEAT / "checkpoints" / f"{reg}.parquet", columns=["region", "utm_x", "utm_y", "tr", "tn", "tc", "bal"] + A + RING,
                                     filters=[("bal", "==", True)])); tick()
    bt_ = pd.concat(parts, ignore_index=True).drop(columns=["bal"])
    assert set(bt_.tc) == {"res", "nres"}
    need_ae = bt_[bt_.tc == "res"].groupby("region").size().to_dict()
    assert (bt_[bt_.tc == "nres"].groupby("region").size() == pd.Series(need_ae)).all()
    gh = pd.read_parquet(W18 / "artifacts/ghsl_tiles.parquet"); gh = gh[gh.bal]
    need_gh = gh[gh.tc == "res"].groupby("region").size().to_dict()
    log(f"building tiles: AE {len(bt_):,} · GHSL {len(gh):,} · empties to draw: AE {sum(need_ae.values()):,} · GHSL {sum(need_gh.values()):,}")

    empty_ae(regions, need_ae, lab_y, crs_of)
    empty_ghsl(regions, need_gh, lab_y)

    # 3-way datasets
    ea = pd.concat([pd.read_parquet(run / "checkpoints/empty_ae" / f"{r}.parquet") for r in regions], ignore_index=True)
    d = pd.concat([bt_, ea[bt_.columns]], ignore_index=True); del bt_, ea
    cnt = d.groupby(["region", "tc"]).size().unstack(); assert (cnt.nunique(axis=1) == 1).all(), cnt
    eg = pd.concat([pd.read_parquet(run / "checkpoints/empty_ghsl" / f"{r}.parquet") for r in regions], ignore_index=True)
    g3 = pd.concat([gh[["region", "mx", "my", "tr", "tn", "tc", "pr", "pn"]], eg], ignore_index=True)
    cg = g3.groupby(["region", "tc"]).size().unstack(); assert (cg.nunique(axis=1) == 1).all(), cg
    atomic_json(run / "tile_counts.json", dict(ae=cnt.to_dict(orient="index"), ghsl=cg.to_dict(orient="index")))
    log(f"3-way tiles: AE {len(d):,} ({len(d) // 3:,} per class) · GHSL {len(g3):,}")

    gs = score(cls3(g3.pr.to_numpy(), g3.pn.to_numpy()), g3.tc.to_numpy(), np.nan_to_num(g3.pr.to_numpy()), np.nan_to_num(g3.pn.to_numpy()),
               g3.tr.to_numpy(), g3.tn.to_numpy(), g3.region.to_numpy())
    atomic_json(run / "ghsl_score.json", gs)
    log(f"GHSL baseline: right {gs['right3'] / gs['n']:.3f} · res {gs['res']['right'] / gs['res']['n']:.3f} · nres {gs['nres']['right'] / gs['nres']['n']:.3f} · "
        f"empty {gs['empty']['right'] / gs['empty']['n']:.3f} · MAE {gs['mae_mean']:.4f}")

    trials = [t for t in args.only.split(",") if t] if args.only else list(TRIALS)
    assert all(t in TRIALS for t in trials), trials
    folds = regions[: args.folds or None]
    stage("trials", total=len(trials), unit="trials"); P["total_folds"] = len(trials) * len(folds); progress()
    for t in trials:
        run_trial(t, d, folds); tick()
    if not args.folds: aggregate()
    (run / f"DONE{TAG}").write_text(now()); progress("completed"); log(f"worker done · trials {trials}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        (run / f"FAILED{TAG}").write_text(f"{now()}\n{e!r}\n{traceback.format_exc()}"); log("FAILED: " + repr(e)); progress("failed"); raise
