#!/usr/bin/env python3
"""Week 18: week-17 fixed flow with (1) extended class mapping and (2) unknown footprints excluded from tiles.

  1 labels     every Overture 2026-10-21.0 footprint with centroid in a box (datasets/overture_all_buildings);
               label = CLASS_TO_LABEL (31 classes) + EXTRA_RES / EXTRA_NRES below
  unknown      footprints with no class or an ambiguous class (AMBIGUOUS), any centroid (box + 0.003° margin)
  2 area       true footprint area in the box's UTM zone
  3 filter     >= 1 AlphaEarth 10 m cell centre inside with a 2024 embedding (building_cells) AND
               >= 1 GHSL 10 m cell centre inside with valid data
  4 balance    per box, area 1:1 (larger class shuffled, seed 42, kept until its area first reaches the other's)
  5 tiles      each grid on its own: cells whose centre lies inside a kept building. Truth = area(union(class
               footprints) ∩ cell) / cell area, labelled footprints only (computed here for BOTH grids).
               A tile is left out when any unknown footprint overlaps it (intersection area > 0).
               AlphaEarth tiles without an embedding are left out and counted.
  6 balance    per box and grid, 1:1 residential / non-residential tiles by truth class (seed 42)
  7 AlphaEarth XGBoost (week-7 settings), leave-one-box-out, trained on balanced tiles of the other nine boxes
  8 score      3-class rule (empty < 0.15, else larger share) and res-vs-non-res only

Run layout as week 17: job.log · job.pid · launch.txt · environment.txt · progress.json · summary.json · DONE|FAILED ·
checkpoints/ (per stage, per box) · folds/<nn>_<box>/ · artifacts/ · failures/. Resume with --run-dir.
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
OVT = ROOT / "datasets/overture_all_buildings"
EXTRA = ROOT / "datasets/aef_cells_extra"
SEED, SHARE_MAX, CELL = 42, 0.15, 10.0
MOLL = "ESRI:54009"
A = [f"A{i:02d}" for i in range(64)]
WINDOW = (-73.9980, 40.7349, -73.9944, 40.7376)
EXTRA_RES = {"residential": "residential_generic", "terrace": "single_family", "static_caravan": "single_family", "houseboat": "single_family",
             "stilt_house": "single_family", "cabin": "single_family"}
EXTRA_NRES = {c: "other_nres" for c in ["library", "post_office", "train_station", "transportation", "hangar", "factory", "storage_tank", "silo",
              "bunker", "stadium", "grandstand", "sports_centre", "sports_hall", "chapel", "religious", "shrine", "greenhouse", "barn", "stable",
              "farm_auxiliary", "toilets", "kiosk", "guardhouse", "service", "bridge_structure"]}
AMBIGUOUS = ["garage", "garages", "shed", "carport", "roof", "parking", "shelter", "boathouse", "hut", "outbuilding", "allotment_house", "pavilion", "monastery"]
STAGES = ["labels", "area", "filter", "balance_buildings", "ae_tiles", "ghsl_tiles", "balance_tiles", "ae_model", "score", "export"]

ap = argparse.ArgumentParser(); ap.add_argument("--run-dir", type=Path, default=None)
ap.add_argument("--extra-emb", action="store_true", help="also use datasets/aef_cells_extra (fetch_aef_missing_cells.py)"); args = ap.parse_args()
run = args.run_dir or ROOT / "outputs/week18_labels_v2_unknown" / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
for d in ["checkpoints/ae", "checkpoints/ghsl", "artifacts", "folds", "failures"]:
    (run / d).mkdir(parents=True, exist_ok=True)
for m in ["DONE", "FAILED"]:
    (run / m).unlink(missing_ok=True)
latest = run.parent / "latest"; latest.unlink(missing_ok=True); latest.symlink_to(run.name)
(run / "job.pid").write_text(str(os.getpid()))
(run / "launch.txt").write_text(f"extra_emb={args.extra_emb}\n" + f"started_at={datetime.now(timezone.utc).isoformat()}\nargv={sys.argv}\n")
T0 = time.time(); STARTED = datetime.now(timezone.utc).isoformat()
ST = dict(stage="init", completed=0, total=None, unit="", t0=T0, last=STARTED)


def now(): return datetime.now(timezone.utc).isoformat()
def atomic_json(p, o): t = p.with_suffix(".tmp"); t.write_text(json.dumps(o, indent=1)); t.replace(p)


def gpus():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
        return [dict(zip(["gpu", "util_pct", "mem_used_mb"], map(int, l.split(", ")))) for l in out.strip().splitlines()]
    except Exception:
        return None


def progress(status="running"):
    el = time.time() - ST["t0"]; d, t = ST["completed"], ST["total"]; rate = d / el if d and el > 0 else None
    atomic_json(run / "progress.json", dict(status=status, stage=ST["stage"], stage_index=STAGES.index(ST["stage"]) + 1 if ST["stage"] in STAGES else 0,
        stages=STAGES, started_at=STARTED, updated_at=now(), last_progress_at=ST["last"], completed=d, total=t, unit=ST["unit"],
        percent_complete=round(100 * d / t, 1) if t else None, rate_per_second=round(rate, 3) if rate else None,
        eta_seconds=round((t - d) / rate) if rate and t else None, elapsed_seconds=round(time.time() - T0, 1),
        resources=dict(rss_gb=round(psutil.Process().memory_info().rss / 1e9, 2), ram_used_pct=psutil.virtual_memory().percent, load=os.getloadavg(), gpus=gpus()),
        output=str(run)))


def log(m):
    line = f"[{now()}] [{time.time() - T0:8.1f}s] {m}"; print(line, flush=True)
    with open(run / "job.log", "a") as f: f.write(line + "\n")


def stage(name, total=None, unit=""):
    ST.update(stage=name, completed=0, total=total, unit=unit, t0=time.time(), last=now()); log(f"== stage {STAGES.index(name) + 1}/{len(STAGES)}: {name}"); progress()


def tick(n=1): ST["completed"] += n; ST["last"] = now(); progress()


def cls3(r, n):
    r, n = np.nan_to_num(r), np.nan_to_num(n)
    return np.where(r + n < SHARE_MAX, "empty", np.where(r >= n, "res", "nres"))


def cls2(r, n):
    r, n = np.nan_to_num(r), np.nan_to_num(n)
    return np.where(r + n == 0, "none", np.where(r >= n, "res", "nres"))


def main():
    import pyproj, rasterio, rasterio.features, rasterio.merge, shapely, xgboost
    from shapely import STRtree
    import build_building_type_dataset as bt
    spec = importlib.util.spec_from_file_location("w6", ROOT / "scripts/eval_week6_overture_polygon_mae.py")
    w6 = importlib.util.module_from_spec(spec); sys.modules["w6"] = w6; spec.loader.exec_module(w6)
    assert (OVT / "manifest.csv").exists(), "run scripts/fetch_overture_all_buildings.py first"
    (run / "environment.txt").write_text("\n".join(f"{k}={v}" for k, v in dict(python=sys.executable, host=platform.node(), cpus=os.cpu_count(),
        gpus=json.dumps(gpus()), xgboost=xgboost.__version__, shapely=shapely.__version__, seed=SEED, share_max=SHARE_MAX,
        extra_res=sorted(EXTRA_RES), extra_nres=sorted(EXTRA_NRES), ambiguous=AMBIGUOUS).items()) + "\n")
    LABELS = {**bt.CLASS_TO_LABEL, **EXTRA_RES, **EXTRA_NRES}
    RES_LABELS = {"single_family", "multi_family", "residential_generic"}
    regions = sorted(bt.US_REGIONS)

    # ------------------------------------------------ 1 labels + unknown
    stage("labels", total=len(regions), unit="boxes")
    parts = []
    for reg in regions:
        o = pd.read_parquet(OVT / f"{reg}.parquet"); o["region"] = reg; parts.append(o); tick()
    ov = pd.concat(parts, ignore_index=True).drop_duplicates(["region", "id"])
    ov["label"] = ov["class"].map(LABELS)
    ov["y_res"] = np.where(ov.label.isna(), -1, ov.label.isin(RES_LABELS).astype(int))
    lab = ov[ov.label.notna() & ov.centroid_in_box].copy()
    unk = ov[ov.label.isna()].copy()                     # no class or ambiguous/unlisted class; any centroid
    old_ids = set(pd.read_parquet(w6.BUILDINGS, columns=["id"]).id.astype(str))
    lab["new"] = ~lab.id.isin(old_ids)
    log(f"labelled {len(lab):,} (res {int((lab.y_res == 1).sum()):,} · non-res {int((lab.y_res == 0).sum()):,}) · new vs week 6 table {int(lab.new.sum()):,} · "
        f"unknown footprints {len(unk):,} (no class {int(unk['class'].isna().sum()):,})")
    crs_of = pd.read_parquet(w6.BUILDINGS, columns=["region", "crs"]).drop_duplicates().set_index("region").crs.to_dict()
    lab["crs"] = lab.region.map(crs_of); unk["crs"] = unk.region.map(crs_of)

    # ------------------------------------------------ 2 true area (UTM)
    stage("area", total=len(regions), unit="boxes")
    g_ll = shapely.from_wkt(lab.wkt.to_numpy()); u_ll = shapely.from_wkt(unk.wkt.to_numpy())
    g_utm = np.empty(len(lab), dtype=object); u_utm = np.empty(len(unk), dtype=object)
    g_mol = np.empty(len(lab), dtype=object); u_mol = np.empty(len(unk), dtype=object)
    to_moll = pyproj.Transformer.from_crs("EPSG:4326", MOLL, always_xy=True)
    tf = lambda g, tr: shapely.transform(g, lambda xy: np.column_stack(tr.transform(xy[:, 0], xy[:, 1])))
    for reg in regions:
        tr = pyproj.Transformer.from_crs("EPSG:4326", crs_of[reg], always_xy=True)
        m = (lab.region == reg).to_numpy(); mu = (unk.region == reg).to_numpy()
        g_utm[m] = tf(g_ll[m], tr); u_utm[mu] = tf(u_ll[mu], tr); g_mol[m] = tf(g_ll[m], to_moll); u_mol[mu] = tf(u_ll[mu], to_moll); tick()
    lab["area"] = shapely.area(g_utm)
    lab = lab.reset_index(drop=True); unk = unk.reset_index(drop=True)

    # embedded AlphaEarth cells: (crs, utm_x, utm_y) -> row
    emb = pd.read_parquet(w6.CELLS, columns=["crs", "utm_x", "utm_y"] + A).drop_duplicates(["crs", "utm_x", "utm_y"])
    if args.extra_emb:                                  # cells fetched by scripts/fetch_aef_missing_cells.py (exactness-checked)
        man = pd.read_csv(EXTRA / "manifest.csv"); assert (man.status == "done").all() and (man.max_abs_diff.fillna(0) == 0).all(), "extra cells not verified"
        ex = pd.concat([pd.read_parquet(EXTRA / r.box / f"{r.fid}.parquet") for r in man.itertuples()], ignore_index=True)
        log(f"extra AlphaEarth cells: {len(ex):,} from {len(man)} tile reads")
        emb = pd.concat([emb, ex], ignore_index=True).drop_duplicates(["crs", "utm_x", "utm_y"])
    emb = emb.reset_index(drop=True)
    emb_key = {(c, int(x), int(y)): i for i, (c, x, y) in enumerate(zip(emb.crs, emb.utm_x, emb.utm_y))}
    log(f"embedded AlphaEarth cells available: {len(emb):,}")

    # ------------------------------------------------ 3 filter (centre-inside on both grids)
    stage("filter", total=len(regions), unit="boxes")
    mos = w6.DualMosaic.open()
    lab["ae_ok"] = False; lab["gh_ok"] = False
    ae_cells = {}                                      # reg -> DataFrame of (bidx, utm_x, utm_y) centres inside labelled buildings
    for reg in regions:
        idx = np.nonzero((lab.region == reg).to_numpy())[0]; gu = g_utm[idx]
        x0, y0, x1, y1 = shapely.total_bounds(gu); x0 = np.floor(x0 / CELL) * CELL; y1 = np.ceil(y1 / CELL) * CELL
        W_, H_ = int(np.ceil((x1 - x0) / CELL)) + 1, int(np.ceil((y1 - y0) / CELL)) + 1
        T = rasterio.transform.from_origin(x0, y1, CELL, CELL)
        lab_ids = rasterio.features.rasterize(((g, i + 1) for i, g in zip(idx, gu)), out_shape=(H_, W_), transform=T, fill=0, dtype="int32")
        # overlapping footprints: rasterize keeps the last; recover all owners with a point-in-polygon query on burned centres
        r_, c_ = np.nonzero(lab_ids)
        cx, cy = x0 + (c_ + 0.5) * CELL, y1 - (r_ + 0.5) * CELL
        pts = shapely.points(cx, cy)
        pi, gi = STRtree(gu).query(pts, predicate="within")
        d = pd.DataFrame(dict(bidx=idx[gi], utm_x=np.round(cx[pi]).astype(int), utm_y=np.round(cy[pi]).astype(int)))
        d["has_emb"] = [(crs_of[reg], x, y) in emb_key for x, y in zip(d.utm_x, d.utm_y)]
        ae_cells[reg] = d
        lab.loc[d.bidx[d.has_emb].unique(), "ae_ok"] = True
        # GHSL: valid cell centre inside
        gm = g_mol[idx]; bx0, by0, bx1, by1 = shapely.total_bounds(gm); pad = 20.0
        bounds = (bx0 - pad, by0 - pad, bx1 + pad, by1 + pad); di = mos.datasets_for_bounds(*bounds)
        bu, Tg = rasterio.merge.merge([mos.s_ds[i] for i in di], bounds=bounds, nodata=255)
        bu = bu[0]
        burn = rasterio.features.rasterize(((g, 1) for g in gm), out_shape=bu.shape, transform=Tg, fill=0, dtype="uint8")
        rr, cc = np.nonzero(burn & (bu != 255))
        gp = shapely.points(Tg.c + (cc + 0.5) * CELL, Tg.f - (rr + 0.5) * CELL)
        _, gj = STRtree(gm).query(gp, predicate="within")
        lab.loc[idx[np.unique(gj)], "gh_ok"] = True
        tick()
    lab["ok"] = lab.ae_ok & lab.gh_ok
    log(f"filter: {int(lab.ok.sum()):,} pass (res {int((lab.ok & (lab.y_res == 1)).sum()):,} · non-res {int((lab.ok & (lab.y_res == 0)).sum()):,}) · "
        f"fail AE {int((~lab.ae_ok).sum()):,} · fail GHSL {int((~lab.gh_ok).sum()):,} · new buildings passing {int((lab.ok & lab.new).sum()):,} of {int(lab.new.sum()):,}")

    # ------------------------------------------------ 4 area balance
    stage("balance_buildings", total=len(regions), unit="boxes")
    rng = np.random.default_rng(SEED); keep = []
    for reg, s in lab[lab.ok].groupby("region", sort=True):
        r, n = s[s.y_res == 1], s[s.y_res == 0]
        big, small = (r, n) if r.area.sum() > n.area.sum() else (n, r)
        perm = big.loc[rng.permutation(big.index)]
        k = int(np.searchsorted(perm.area.cumsum().to_numpy(), small.area.sum())) + 1
        keep += list(small.index) + list(perm.index[:min(k, len(perm))]); tick()
    lab["kept"] = False; lab.loc[keep, "kept"] = True
    K = lab[lab.kept]
    log(f"area 1:1: {len(K):,} kept (res {int((K.y_res == 1).sum()):,} · non-res {int((K.y_res == 0).sum()):,}) · res area share {K.area[K.y_res == 1].sum() / K.area.sum():.4f}")

    def truth_and_unknown(boxes, fp_res, fp_nres, fp_unk):
        out = {}
        for key, fp in [("tr", fp_res), ("tn", fp_nres)]:
            v = np.zeros(len(boxes))
            if len(fp):
                ci, fi = STRtree(fp).query(boxes, predicate="intersects")
                if len(ci):
                    o = np.argsort(ci, kind="stable"); ci, fi = ci[o], fi[o]
                    st = np.r_[0, np.nonzero(np.diff(ci))[0] + 1]; en = np.r_[st[1:], len(ci)]; one = (en - st) == 1
                    v[ci[st[one]]] = shapely.area(shapely.intersection(boxes[ci[st[one]]], fp[fi[st[one]]]))
                    for a0, a1 in zip(st[~one], en[~one]):
                        v[ci[a0]] = shapely.area(shapely.intersection(boxes[ci[a0]], shapely.union_all(fp[fi[a0:a1]])))
            out[key] = v / (CELL * CELL)
        unkn = np.zeros(len(boxes), dtype=bool)
        if len(fp_unk):
            ci, fi = STRtree(fp_unk).query(boxes, predicate="intersects")
            if len(ci):
                a = shapely.area(shapely.intersection(boxes[ci], fp_unk[fi])); unkn[np.unique(ci[a > 0])] = True
        out["unknown"] = unkn
        return out

    # ------------------------------------------------ 5a AlphaEarth tiles
    stage("ae_tiles", total=len(regions), unit="boxes")
    ae_parts = []
    for reg in regions:
        ck = run / "checkpoints/ae" / f"{reg}.parquet"
        if ck.exists():
            ae_parts.append(pd.read_parquet(ck)); tick(); continue
        d = ae_cells[reg]; d = d[d.bidx.isin(K.index)].drop_duplicates(["utm_x", "utm_y"]).reset_index(drop=True)
        boxes = shapely.box(d.utm_x - 5, d.utm_y - 5, d.utm_x + 5, d.utm_y + 5)
        m = (lab.region == reg).to_numpy(); mu = (unk.region == reg).to_numpy()
        t = truth_and_unknown(boxes, g_utm[m & (lab.y_res == 1).to_numpy()], g_utm[m & (lab.y_res == 0).to_numpy()], u_utm[mu])
        d = d.assign(region=reg, tr=t["tr"], tn=t["tn"], unknown=t["unknown"])
        rows = [emb_key.get((crs_of[reg], x, y), -1) for x, y in zip(d.utm_x, d.utm_y)]
        d["emb_row"] = rows
        d.to_parquet(ck, index=False); ae_parts.append(d)
        log(f"AE {reg}: {len(d):,} tiles on kept buildings · overlapped by unknown {int(d.unknown.sum()):,} · no embedding {int((d.emb_row < 0).sum()):,}"); tick()
    ae = pd.concat(ae_parts, ignore_index=True)

    # ------------------------------------------------ 5b GHSL tiles
    stage("ghsl_tiles", total=len(regions), unit="boxes")
    gh_parts = []
    for reg in regions:
        ck = run / "checkpoints/ghsl" / f"{reg}.parquet"
        if ck.exists():
            gh_parts.append(pd.read_parquet(ck)); tick(); continue
        m = (lab.region == reg).to_numpy(); mu = (unk.region == reg).to_numpy()
        kg = g_mol[m & lab.kept.to_numpy()]
        bx0, by0, bx1, by1 = shapely.total_bounds(kg); pad = 20.0; bounds = (bx0 - pad, by0 - pad, bx1 + pad, by1 + pad)
        di = mos.datasets_for_bounds(*bounds)
        bu, Tg = rasterio.merge.merge([mos.s_ds[i] for i in di], bounds=bounds, nodata=255)
        nr, Tn = rasterio.merge.merge([mos.nres_ds[i] for i in di], bounds=bounds, nodata=255)
        assert Tg == Tn; bu, nr = bu[0], nr[0]
        burn = rasterio.features.rasterize(((g, 1) for g in kg), out_shape=bu.shape, transform=Tg, fill=0, dtype="uint8")
        rr, cc = np.nonzero(burn); x0 = Tg.c + cc * CELL; y1 = Tg.f - rr * CELL
        boxes = shapely.box(x0, y1 - CELL, x0 + CELL, y1)
        t = truth_and_unknown(boxes, g_mol[m & (lab.y_res == 1).to_numpy()], g_mol[m & (lab.y_res == 0).to_numpy()], u_mol[mu])
        fr, fn, valid = w6.raw_to_soft(bu[rr, cc], nr[rr, cc])
        d = pd.DataFrame(dict(region=reg, mx=x0 + 5, my=y1 - 5, tr=t["tr"], tn=t["tn"], unknown=t["unknown"], pr=fr, pn=fn, valid=valid))
        d.to_parquet(ck, index=False); gh_parts.append(d)
        log(f"GHSL {reg}: {len(d):,} tiles on kept buildings · overlapped by unknown {int(d.unknown.sum()):,} · no-data {int((~d.valid).sum())}"); tick()
    gh = pd.concat(gh_parts, ignore_index=True)

    # ------------------------------------------------ 6 scope + tile balance
    stage("balance_tiles", total=2, unit="grids")
    ae["tc"] = cls3(ae.tr.to_numpy(), ae.tn.to_numpy()); gh["tc"] = cls3(gh.tr.to_numpy(), gh.tn.to_numpy())
    ae["scope"] = ~ae.unknown & (ae.emb_row >= 0); gh["scope"] = ~gh.unknown & gh.valid

    def bal(df):
        df["bal"] = False
        for reg in regions:
            r_ = np.random.default_rng(SEED); s = df[(df.region == reg) & df.scope & (df.tc != "empty")]
            a, b = s.index[s.tc == "res"], s.index[s.tc == "nres"]; m = min(len(a), len(b))
            df.loc[r_.choice(a, m, replace=False), "bal"] = True; df.loc[r_.choice(b, m, replace=False), "bal"] = True
        return df
    ae = bal(ae); tick(); gh = bal(gh); tick()
    log(f"tiles 1:1 · AE {int(ae.bal.sum()):,} of {int(ae.scope.sum()):,} in scope ({len(ae):,} on kept buildings) · "
        f"GHSL {int(gh.bal.sum()):,} of {int(gh.scope.sum()):,} ({len(gh):,})")

    # ------------------------------------------------ 7 AlphaEarth model (LORO, one folder per fold)
    from xgboost import XGBRegressor
    stage("ae_model", total=len(regions), unit="folds")
    sc = ae[ae.scope].copy()
    X = emb.loc[sc.emb_row.to_numpy(), A].to_numpy("float32"); Y = sc[["tr", "tn"]].to_numpy("float32")
    sc["pr"] = np.nan; sc["pn"] = np.nan
    for i, reg in enumerate(regions):
        fd = run / "folds" / f"{i:02d}_{reg}"; fd.mkdir(exist_ok=True); tem = (sc.region == reg).to_numpy()
        if (fd / "DONE").exists():
            p = pd.read_parquet(fd / "preds.parquet"); sc.loc[tem, "pr"], sc.loc[tem, "pn"] = p.pr.to_numpy(), p.pn.to_numpy(); tick(); continue
        t1 = time.time(); trm = (sc.region != reg).to_numpy() & sc.bal.to_numpy()
        mdl = XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0,
                           objective="reg:squarederror", multi_strategy="one_output_per_tree", tree_method="hist", device=f"cuda:{i % 2}",
                           random_state=SEED, n_jobs=8, verbosity=0)
        mdl.fit(X[trm], Y[trm]); p = np.clip(mdl.predict(X[tem]), 0, 1)
        if not np.isfinite(p).all(): raise RuntimeError(f"non-finite predictions in fold {reg}")
        sc.loc[tem, "pr"], sc.loc[tem, "pn"] = p[:, 0], p[:, 1]
        mdl.save_model(fd / "model.json"); pd.DataFrame(dict(pr=p[:, 0], pn=p[:, 1])).to_parquet(fd / "preds.parquet", index=False)
        hb = sc[tem & sc.bal.to_numpy()]
        met = dict(box=reg, n_train=int(trm.sum()), n_pred=int(tem.sum()), n_scored=int(len(hb)),
                   right3=int((cls3(hb.pr.to_numpy(), hb.pn.to_numpy()) == hb.tc.to_numpy()).sum()), seconds=round(time.time() - t1, 1))
        atomic_json(fd / "metrics.json", met); (fd / "DONE").write_text(now())
        with open(run / "metrics.jsonl", "a") as f: f.write(json.dumps(met) + "\n")
        log(f"fold {reg}: train {met['n_train']:,} → predict {met['n_pred']:,} · right {met['right3']:,}/{met['n_scored']:,} · {met['seconds']}s"); tick()
    ae = ae.join(sc[["pr", "pn"]])

    # ------------------------------------------------ 8 score
    stage("score")

    def score(df):
        s = df[df.bal]; p3 = cls3(s.pr.to_numpy(), s.pn.to_numpy()); p2 = cls2(s.pr.to_numpy(), s.pn.to_numpy()); tc = s.tc.to_numpy()
        o = dict(n=int(len(s)), right3=int((p3 == tc).sum()), right2=int((p2 == tc).sum()), called_empty=int((p3 == "empty").sum()))
        for c in ["res", "nres"]:
            m = tc == c; o[c] = dict(n=int(m.sum()), right3=int((p3[m] == c).sum()), right2=int((p2[m] == c).sum()))
        o["by_region"] = {r: dict(n=int((s.region == r).sum()), right3=int(((p3 == tc) & (s.region == r).to_numpy()).sum()),
                                  right2=int(((p2 == tc) & (s.region == r).to_numpy()).sum())) for r in regions}
        return o

    def scope(df):
        return dict(on_kept=int(len(df)), unknown=int(df.unknown.sum()), in_scope=int(df.scope.sum()), res=int((df.scope & (df.tc == "res")).sum()),
                    nres=int((df.scope & (df.tc == "nres")).sum()), empty=int((df.scope & (df.tc == "empty")).sum()))

    res = dict(ae=dict(scope=scope(ae), score=score(ae), no_embedding=int((ae.emb_row < 0).sum())), ghsl=dict(scope=scope(gh), score=score(gh), nodata=int((~gh.valid).sum())))
    for k in ["ae", "ghsl"]:
        s = res[k]["score"]; log(f"{k}: with empty {s['right3']:,}/{s['n']:,} ({s['right3'] / s['n']:.4f}) · res vs non-res {s['right2']:,}/{s['n']:,} ({s['right2'] / s['n']:.4f})")
    f = lambda d: dict(res=int((d.y_res == 1).sum()), nres=int((d.y_res == 0).sum()), a_res=float(d.area[d.y_res == 1].sum()), a_nres=float(d.area[d.y_res == 0].sum()))
    res["buildings"] = {reg: dict(labelled=f(s), passed=f(s[s.ok]), kept=f(s[s.kept]), new_labelled=int(s.new.sum()),
                                  cut="residential" if s[s.ok & (s.y_res == 1)].area.sum() > s[s.ok & (s.y_res == 0)].area.sum() else "non_residential")
                        for reg, s in lab.groupby("region", sort=True)}
    res["footprints"] = {reg: dict(all=int(((ov.region == reg) & ov.centroid_in_box).sum()), labelled=int((lab.region == reg).sum()),
                                   unknown_in_box=int(((unk.region == reg) & unk.centroid_in_box).sum())) for reg in regions}
    res["config"] = dict(seed=SEED, share_max=SHARE_MAX, cell_m=CELL, extra_res=sorted(EXTRA_RES), extra_nres=sorted(EXTRA_NRES), ambiguous=AMBIGUOUS, run=str(run.relative_to(ROOT)))

    # ------------------------------------------------ 9 export (window for the canvas)
    stage("export")
    lo0, la0, lo1, la1 = WINDOW; pd_ = 0.0003
    trn = pyproj.Transformer.from_crs(crs_of["NYC_NE"], "EPSG:4326", always_xy=True)
    an = ae[ae.region == "NYC_NE"]; lon, lat = trn.transform(an.utm_x.to_numpy(), an.utm_y.to_numpy())
    wa = an[(lon > lo0 - pd_) & (lon < lo1 + pd_) & (lat > la0 - pd_) & (lat < la1 + pd_)]
    xa, ya = to_moll.transform([lo0 - pd_, lo1 + pd_, lo0 - pd_, lo1 + pd_], [la0 - pd_, la0 - pd_, la1 + pd_, la1 + pd_])
    wg = gh[(gh.region == "NYC_NE") & gh.mx.between(min(xa), max(xa)) & gh.my.between(min(ya), max(ya))]
    wa.drop(columns=["bidx"]).to_parquet(run / "artifacts/window_ae_tiles.parquet", index=False)
    wg.to_parquet(run / "artifacts/window_ghsl_tiles.parquet", index=False)
    wl = lab[(lab.region == "NYC_NE") & lab.id.isin(set(ov[(ov.region == "NYC_NE")].id))]
    lab.drop(columns=["wkt"]).to_parquet(run / "artifacts/buildings.parquet", index=False)
    unk[unk.region == "NYC_NE"][["id", "class"]].to_parquet(run / "artifacts/unknown_nyc_ids.parquet", index=False)
    ae.drop(columns=["bidx"]).to_parquet(run / "artifacts/ae_tiles.parquet", index=False); gh.to_parquet(run / "artifacts/ghsl_tiles.parquet", index=False)
    res.update(status="completed", runtime_seconds=round(time.time() - T0, 1), finished_at=now(), window=dict(ae=int(len(wa)), ghsl=int(len(wg))))
    atomic_json(run / "summary.json", res); (run / "DONE").write_text(now()); ST["completed"] = 1; progress("completed")
    log(f"done → {run}/summary.json")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        (run / "failures/traceback.txt").write_text(traceback.format_exc()); (run / "FAILED").write_text(f"{now()}\n{e!r}\n")
        log("FAILED: " + repr(e)); progress("failed"); raise
