#!/usr/bin/env python3
"""US ↔ India leave-one-country-out with modern heads (rings+S2 XGB and ViT+S2).

Japan is excluded: no rings/S2/ViT inputs exist for JPN (only 64-d AE in the Nov-3 intl cache).

Protocols
  loco   Train on all cities of one country, score every city of the other.
  Also reports within-country city-LORO board means for context (from existing CSVs).

Models
  r_xgb_rings_s2      XGB multi-output, 464-d (AE + rings + S2/shape) — deck India head
  c_xgbclf_rings_s2   XGBClassifier, same 464-d
  d_vit_ae_s2         FootprintViTFusion + S2_16 (week-14/19)

  .venv/bin/python -u scripts/run_us_india_loco_rings_s2_vit.py
  .venv/bin/python -u scripts/run_us_india_loco_rings_s2_vit.py --only xgb --smoke
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

US_FEAT = (ROOT / "outputs/week19_tile_features/latest").resolve()
IND_FEAT = (ROOT / "outputs/week21_india_ae_s2/latest").resolve()
US_RAST = ROOT / "datasets/aef_box_rasters"
IND_RAST = IND_FEAT / "checkpoints/aef"
SEED, SHARE_MAX = 42, 0.15

A = [f"A{i:02d}" for i in range(64)]
RING = [f"r{h}_{s}_{a}" for h in (50, 100, 200) for s in ("mean", "std") for a in A]
IMG = ["s2_blue", "s2_green", "s2_red", "s2_nir", "s2_brightness", "s2_blue_dom", "s2_ndvi",
       "s2_contrast_small", "s2_contrast_large", "s2_contrast_ratio"]
SHAPE = ["fp_area_m2", "fp_equiv_diam_m", "fp_compactness"]
S2_16 = IMG + SHAPE + ["s2_nres_score", "s2_n_pix", "s2_ok"]
FEAT_464 = A + RING + S2_16
META = ["country", "city", "utm_x", "utm_y", "tr", "tn", "tc", "bidx"]

XGB_BASE = dict(
    n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8,
    colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0, tree_method="hist",
)
DEEP_EPOCHS, DEEP_BATCH = 3, 256


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, default=float))
    os.replace(tmp, path)


def log(run: Path, msg: str) -> None:
    line = f"[{utc()}] {msg}"
    print(line, flush=True)
    with (run / "job.log").open("a") as f:
        f.write(line + "\n")


def write_progress(run: Path, **kw: Any) -> None:
    path = run / "progress.json"
    prev = json.loads(path.read_text()) if path.exists() else {}
    prev.update(kw)
    prev["updated_at"] = utc()
    if "_t0" in prev:
        elapsed = max(0.0, time.time() - float(prev["_t0"]))
        prev["elapsed_seconds"] = round(elapsed, 1)
        if prev.get("total"):
            done = int(prev.get("completed", 0))
            total = int(prev["total"])
            prev["percent_complete"] = round(100.0 * done / total, 2)
            rate = done / max(elapsed, 1e-6)
            prev["rate_per_second"] = round(rate, 4)
            prev["eta_seconds"] = round((total - done) / rate, 1) if rate > 0 else None
    atomic_json(path, prev)


def probe_capacity(run: Path) -> dict[str, Any]:
    import subprocess

    mem = psutil.virtual_memory()
    load = os.getloadavg()
    nproc = os.cpu_count() or 1
    gpus = []
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.free,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        for line in out.strip().splitlines():
            idx, name, tot, free, util, temp = [x.strip() for x in line.split(",")]
            gpus.append(
                dict(
                    index=int(idx),
                    name=name,
                    mem_total_mb=int(tot),
                    mem_free_mb=int(free),
                    util_pct=int(util),
                    temp_c=int(temp),
                )
            )
    except Exception as e:
        gpus = [{"error": repr(e)}]

    usable_cpus = max(1, int(0.8 * nproc))
    free_gpus = [g for g in gpus if isinstance(g, dict) and g.get("util_pct", 100) < 15 and g.get("mem_free_mb", 0) > 4000]
    # with 2 GPUs, use both for the two LOCO folds (independent); still cap VRAM at 80% free
    cap = dict(
        nproc=nproc,
        loadavg=list(load),
        ram_available_gb=round(mem.available / (1024**3), 2),
        ram_budget_gb=round(0.8 * mem.available / (1024**3), 2),
        cpu_workers=usable_cpus,
        gpus=gpus,
        free_gpu_indices=[g["index"] for g in free_gpus],
        xgb_n_jobs=max(1, usable_cpus // 2),
        note="Japan excluded: no rings/S2/ViT features",
    )
    atomic_json(run / "capacity.json", cap)
    (run / "environment.txt").write_text(
        f"host={os.uname().nodename}\npython={sys.executable}\n{json.dumps(cap, indent=2)}\n"
    )
    return cap


def macro_f1(pred: np.ndarray, truth: np.ndarray, classes=("res", "nres")) -> float:
    f1s = []
    for c in classes:
        tp = int(((pred == c) & (truth == c)).sum())
        fp = int(((pred == c) & (truth != c)).sum())
        fn = int(((pred != c) & (truth == c)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec))
    return float(np.mean(f1s))


def mae_rn(tr, tn, pr, pn) -> float:
    m = np.isfinite(pr) & np.isfinite(pn) & np.isfinite(tr) & np.isfinite(tn)
    if not m.any():
        return float("nan")
    return float(0.5 * (np.mean(np.abs(tr[m] - pr[m])) + np.mean(np.abs(tn[m] - pn[m]))))


def call2(pr, pn) -> np.ndarray:
    return np.where(pr >= pn, "res", "nres")


def load_country_frames(smoke: bool = False) -> pd.DataFrame:
    cols = META[1:] + FEAT_464  # city instead of country first
    rows = []
    us_paths = sorted((US_FEAT / "checkpoints").glob("*.parquet"))
    ind_paths = sorted((IND_FEAT / "features/checkpoints").glob("IND_*.parquet"))
    if smoke:
        us_paths, ind_paths = us_paths[:2], ind_paths[:2]
    for p in us_paths:
        df = pd.read_parquet(p, columns=["utm_x", "utm_y", "tr", "tn", "tc", "bal", "bidx"] + FEAT_464)
        df = df[df.bal].copy()
        df["city"] = p.stem
        df["country"] = "USA"
        rows.append(df)
    for p in ind_paths:
        df = pd.read_parquet(p, columns=["utm_x", "utm_y", "tr", "tn", "tc", "bal", "bidx"] + FEAT_464)
        df = df[df.bal].copy()
        df["city"] = p.stem
        df["country"] = "IND"
        rows.append(df)
    d = pd.concat(rows, ignore_index=True)
    # drop empty-truth if any slipped in
    d = d[d.tc.isin(["res", "nres"])].reset_index(drop=True)
    return d


def ensure_india_bids(run: Path, cities: list[str], logf) -> Path:
    """Rasterize kept India buildings onto each AE grid for ViT masks."""
    import rasterio
    import rasterio.features
    import shapely
    import pyproj

    out = run / "india_bids"
    out.mkdir(parents=True, exist_ok=True)
    for city in cities:
        dest = out / f"{city}_bid.npy"
        if dest.exists():
            continue
        bpath = IND_FEAT / "checkpoints/tiles" / f"{city}_buildings.parquet"
        rast = IND_RAST / f"{city}.tif"
        lab = pd.read_parquet(IND_FEAT / "checkpoints/labels" / f"{city}.parquet", columns=["id", "wkt"])
        if bpath.exists():
            b = pd.read_parquet(bpath)
            kept_idx = b.index[b.kept].tolist() if "kept" in b.columns else list(b.index)
            # buildings parquet may use positional index matching labels
            if "id" in b.columns:
                ids = set(b.loc[b.kept, "id"]) if "kept" in b.columns else set(b.id)
                lab = lab[lab.id.isin(ids)]
            else:
                lab = lab.iloc[kept_idx]
        with rasterio.open(rast) as src:
            H, W = src.height, src.width
            T = src.transform
            crs = src.crs
        tr = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        geoms = shapely.transform(
            shapely.from_wkt(lab.wkt.to_numpy()),
            lambda xy: np.column_stack(tr.transform(xy[:, 0], xy[:, 1])),
        )
        # use positional label index as bid so it matches feature bidx
        full_lab = pd.read_parquet(IND_FEAT / "checkpoints/labels" / f"{city}.parquet", columns=["id"])
        id_to_i = {i: n for n, i in enumerate(full_lab.id)}
        shapes = ((g, id_to_i[i]) for g, i in zip(geoms, lab.id) if i in id_to_i)
        bid = rasterio.features.rasterize(shapes, out_shape=(H, W), transform=T, fill=-1, dtype="int32")
        np.save(dest, bid)
        logf(f"india bid {city}: {(bid >= 0).sum():,} painted px")
    return out


def fit_xgb_fold(payload: dict[str, Any]) -> dict[str, Any]:
    """Train one LOCO fold (CPU/GPU XGB). Runs in a spawned process."""
    from sklearn.preprocessing import StandardScaler
    from sklearn.multioutput import MultiOutputRegressor
    from xgboost import XGBRegressor, XGBClassifier

    t0 = time.time()
    Xtr = np.load(payload["Xtr"])
    Xte = np.load(payload["Xte"])
    ytr_reg = np.load(payload["ytr_reg"])
    yte_reg = np.load(payload["yte_reg"])
    ytr_bin = np.load(payload["ytr_bin"])
    yte_tc = np.load(payload["yte_tc"], allow_pickle=True)
    device = payload["device"]
    n_jobs = payload["n_jobs"]
    out_dir = Path(payload["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    sc = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)

    results = {}
    # regression
    reg_path = out_dir / "reg_preds.npz"
    if not reg_path.exists():
        kw = dict(XGB_BASE)
        m = MultiOutputRegressor(
            XGBRegressor(**kw, objective="reg:squarederror", device=device, random_state=SEED, n_jobs=n_jobs, verbosity=0)
        ).fit(Xtr_s, ytr_reg)
        p = m.predict(Xte_s)
        pr, pn = p[:, 0], p[:, 1]
        np.savez_compressed(reg_path, pr=pr, pn=pn)
    else:
        z = np.load(reg_path)
        pr, pn = z["pr"], z["pn"]
    results["reg"] = dict(
        mae=mae_rn(yte_reg[:, 0], yte_reg[:, 1], pr, pn),
        macro_f1=macro_f1(call2(pr, pn), yte_tc),
        n=int(len(yte_tc)),
    )

    # classification
    clf_path = out_dir / "clf_preds.npz"
    if not clf_path.exists():
        kw = dict(XGB_BASE)
        kw["n_estimators"] = 400
        spw = float((ytr_bin == 0).sum() / max(1, (ytr_bin == 1).sum()))
        m = XGBClassifier(
            **kw, objective="binary:logistic", device=device, random_state=SEED,
            n_jobs=n_jobs, verbosity=0, scale_pos_weight=spw,
        ).fit(Xtr_s, ytr_bin)
        prob = m.predict_proba(Xte_s)[:, 1]
        np.savez_compressed(clf_path, prob=prob)
    else:
        prob = np.load(clf_path)["prob"]
    pred = np.where(prob >= 0.5, "res", "nres")
    results["clf"] = dict(macro_f1=macro_f1(pred, yte_tc), n=int(len(yte_tc)))

    # city breakdown for reg MAE / clf F1
    cities = np.load(payload["yte_city"], allow_pickle=True)
    city_rows = []
    for c in sorted(set(cities.tolist())):
        m = cities == c
        city_rows.append(
            dict(
                city=c,
                n=int(m.sum()),
                mae=mae_rn(yte_reg[m, 0], yte_reg[m, 1], pr[m], pn[m]),
                f1_from_reg=macro_f1(call2(pr[m], pn[m]), yte_tc[m]),
                f1_clf=macro_f1(np.where(prob[m] >= 0.5, "res", "nres"), yte_tc[m]),
            )
        )
    results["by_city"] = city_rows
    results["seconds"] = round(time.time() - t0, 1)
    results["hold_country"] = payload["hold_country"]
    results["train_country"] = payload["train_country"]
    atomic_json(out_dir / "metrics.json", results)
    (out_dir / "DONE").write_text(utc())
    return results


def run_vit_fold(payload: dict[str, Any]) -> dict[str, Any]:
    """One ViT+S2 LOCO fold on a single GPU."""
    import torch
    import torch.nn as nn
    import rasterio
    import build_building_bbox_grid_dataset as bg

    t0 = time.time()
    device = torch.device(payload["device"])
    out_dir = Path(payload["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "DONE").exists():
        return json.loads((out_dir / "metrics.json").read_text())

    d = pd.read_parquet(payload["frame_parquet"])
    hold = payload["hold_country"]
    te = (d.country == hold).to_numpy()
    tr = ~te

    # Keep rasters on CPU (float16); move only the gathered batch to GPU.
    # Loading all US+India AE grids onto a 10 GB card OOMs.
    boxes = {}
    for city in sorted(d.city.unique()):
        country = d.loc[d.city == city, "country"].iloc[0]
        if country == "USA":
            tif = US_RAST / f"{city}.tif"
            bid_path = US_FEAT / "checkpoints" / f"{city}_bid.npy"
        else:
            tif = IND_RAST / f"{city}.tif"
            bid_path = Path(payload["india_bid_dir"]) / f"{city}_bid.npy"
        with rasterio.open(tif) as src:
            raw = src.read()
            T = src.transform
        v = torch.from_numpy(bg.dequantize(raw).astype(np.float16))  # CPU
        bid = torch.from_numpy(np.load(bid_path))  # CPU int32
        boxes[city] = (v, bid, T)
        del raw

    rr = np.empty(len(d), np.int64)
    cc = np.empty(len(d), np.int64)
    for city, (_, _, T) in boxes.items():
        m = (d.city == city).to_numpy()
        cc[m] = ((d.utm_x.to_numpy()[m] - T.c) // 10).astype(np.int64)
        rr[m] = ((T.f - d.utm_y.to_numpy()[m]) // 10).astype(np.int64)
    d_r = torch.from_numpy(rr)  # CPU
    d_c = torch.from_numpy(cc)
    d_b = torch.from_numpy(d.bidx.to_numpy(np.int32))
    cities_np = d.city.to_numpy()

    def gather(idx):
        """idx: 1-D LongTensor on GPU or CPU; returns (ii_gpu, x_gpu)."""
        out_ii = []
        out_x = []
        idx_cpu = idx.detach().cpu()
        off = torch.arange(-7, 9)
        for city, (v, bid, _) in boxes.items():
            m = cities_np[idx_cpu.numpy()] == city
            if not m.any():
                continue
            ii = idx_cpu[torch.from_numpy(m)]
            r = d_r[ii][:, None, None] + off[None, :, None]
            c = d_c[ii][:, None, None] + off[None, None, :]
            r = r.clamp(0, v.shape[1] - 1)
            c = c.clamp(0, v.shape[2] - 1)
            x = v[:, r, c].permute(1, 0, 2, 3).float()
            mk = (bid[r, c] == d_b[ii][:, None, None]).float()[:, None]
            out_ii.append(ii)
            out_x.append(torch.cat([x, mk], 1))
        ii = torch.cat(out_ii)
        x = torch.cat(out_x)
        order = torch.argsort(ii)
        return ii[order].to(device), x[order].to(device, non_blocking=True)

    side_ae = d[A].to_numpy(np.float32)
    side_s2 = np.nan_to_num(d[S2_16].to_numpy(np.float32), nan=0.0)
    # std floor
    mu_a, sd_a = side_ae[tr].mean(0), np.maximum(side_ae[tr].std(0), 1e-3)
    mu_s, sd_s = side_s2[tr].mean(0), np.maximum(side_s2[tr].std(0), 1e-3)
    SA = torch.from_numpy(((side_ae - mu_a) / sd_a).astype(np.float32)).to(device)
    SS = torch.from_numpy(((side_s2 - mu_s) / sd_s).astype(np.float32)).to(device)
    Y = torch.from_numpy(d[["tr", "tn"]].to_numpy(np.float32)).to(device)

    spec = importlib.util.spec_from_file_location("w14", ROOT / "scripts/run_week14_ae_grid_vit_s2_loro.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    net = mod.FootprintViTFusion(s2_dim=16, out_dim=2).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=mod.LR, weight_decay=1e-4)
    lossf = nn.MSELoss()

    tr_idx = torch.from_numpy(np.nonzero(tr)[0])  # CPU indices into frame
    te_idx = torch.from_numpy(np.nonzero(te)[0])
    g = torch.Generator(device="cpu").manual_seed(SEED)
    hist = []
    max_steps = payload.get("max_steps") or 0

    for ep in range(payload.get("epochs", DEEP_EPOCHS)):
        net.train()
        perm = tr_idx[torch.randperm(len(tr_idx), generator=g)]
        tot, nb = 0.0, 0
        t1 = time.time()
        for b in range(0, len(perm), DEEP_BATCH):
            ii, x = gather(perm[b : b + DEEP_BATCH])
            opt.zero_grad()
            out = net(x, SA[ii], SS[ii])
            loss = lossf(out, Y[ii])
            loss.backward()
            opt.step()
            tot += float(loss)
            nb += 1
            if max_steps and nb >= max_steps:
                break
            if nb % 200 == 0:
                atomic_json(
                    out_dir / "progress_fold.json",
                    dict(epoch=ep + 1, step=nb, train_mse=tot / nb, updated_at=utc()),
                )
        hist.append(dict(epoch=ep + 1, train_mse=tot / max(nb, 1), seconds=round(time.time() - t1, 1)))
        atomic_json(out_dir / "history.json", hist)
        torch.save({"model": net.state_dict(), "epoch": ep + 1}, out_dir / "last.pt")

    net.eval()
    outs = []
    with torch.no_grad():
        for b in range(0, len(te_idx), 1024):
            ii, x = gather(te_idx[b : b + 1024])
            pred = net(x, SA[ii], SS[ii]).clamp(0, 1)
            outs.append((ii.detach().cpu(), pred.detach().cpu()))
    ii = torch.cat([o[0] for o in outs])
    p = torch.cat([o[1] for o in outs])[torch.argsort(ii)].numpy()
    pr, pn = p[:, 0], p[:, 1]
    np.savez_compressed(out_dir / "reg_preds.npz", pr=pr, pn=pn)

    yte = d.loc[te, ["tr", "tn", "tc", "city"]]
    results = dict(
        hold_country=hold,
        train_country=payload["train_country"],
        mae=mae_rn(yte.tr.to_numpy(), yte.tn.to_numpy(), pr, pn),
        macro_f1=macro_f1(call2(pr, pn), yte.tc.to_numpy()),
        n=int(te.sum()),
        seconds=round(time.time() - t0, 1),
        by_city=[],
    )
    cities = yte.city.to_numpy()
    for c in sorted(set(cities.tolist())):
        m = cities == c
        results["by_city"].append(
            dict(
                city=c,
                n=int(m.sum()),
                mae=mae_rn(yte.tr.to_numpy()[m], yte.tn.to_numpy()[m], pr[m], pn[m]),
                f1_from_reg=macro_f1(call2(pr[m], pn[m]), yte.tc.to_numpy()[m]),
            )
        )
    atomic_json(out_dir / "metrics.json", results)
    (out_dir / "DONE").write_text(utc())
    return results


def ghsl_city_table() -> pd.DataFrame:
    """City-level GHSL from locked boards (independent of AE train country)."""
    f1 = pd.read_csv(ROOT / "outputs/ghsl_perf_by_region/ghsl_macro_f1_by_city.csv")
    mae = pd.read_csv(ROOT / "outputs/reg_perf_by_region/mae_mean_by_city.csv")
    mae = mae[mae.system == "GHSL"]
    rows = []
    # US
    for _, r in f1[f1.region == "United States"].iterrows():
        m = mae[(mae.geo == "United States") & (mae.city == r.city)]
        rows.append(dict(country="USA", city=r.city, ghsl_f1=float(r.macro_f1),
                         ghsl_mae=float(m.mae_mean.iloc[0]) if len(m) else float("nan")))
    # India — board cities may be short names
    for _, r in f1[f1.region == "India"].iterrows():
        city = r.city if str(r.city).startswith("IND_") else f"IND_{r.city.upper()}" if False else r.city
        # map board short name to IND_* 
        short = r.city
        ind_city = f"IND_{short.upper()}" if not str(short).startswith("IND_") else short
        # fix title case board names
        ind_city = "IND_" + str(short).upper().replace(" ", "_")
        # actually board uses Ahmedabad etc
        ind_city = "IND_" + str(short).upper()
        # Mumbai etc already proper - week21 uses IND_MUMBAI
        name_map = {
            "Ahmedabad": "IND_AHMEDABAD", "Bengaluru": "IND_BENGALURU", "Chennai": "IND_CHENNAI",
            "Delhi": "IND_DELHI", "Hyderabad": "IND_HYDERABAD", "Jaipur": "IND_JAIPUR",
            "Kolkata": "IND_KOLKATA", "Lucknow": "IND_LUCKNOW", "Mumbai": "IND_MUMBAI", "Pune": "IND_PUNE",
        }
        ind_city = name_map.get(short, ind_city)
        m = mae[(mae.geo == "India") & (mae.city == short)]
        rows.append(dict(country="IND", city=ind_city, ghsl_f1=float(r.macro_f1),
                         ghsl_mae=float(m.mae_mean.iloc[0]) if len(m) else float("nan")))
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path)
    ap.add_argument("--only", choices=["xgb", "vit", "all"], default="all")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=DEEP_EPOCHS)
    args = ap.parse_args()

    base = ROOT / "outputs/us_india_loco_rings_s2_vit"
    run = args.run_dir or (base / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S"))
    run = Path(run)
    run.mkdir(parents=True, exist_ok=True)
    lt = base / "latest"
    if not args.run_dir:
        lt.unlink(missing_ok=True)
        lt.symlink_to(run.name)

    (run / "job.pid").write_text(str(os.getpid()))
    cap = probe_capacity(run)
    log(run, f"US↔India LOCO rings+S2 / ViT+S2 · run={run}")
    log(run, f"Capacity: CPUs≤{cap['cpu_workers']} RAM budget {cap['ram_budget_gb']} GB GPUs {cap['free_gpu_indices']}")
    log(run, "NOTE: Japan excluded — no rings/S2/ViT feature cache (64-d AE only).")

    write_progress(run, stage="load", completed=0, total=4 if args.only == "all" else 2, _t0=time.time(), status="running")

    log(run, "Loading balanced US + India feature tables…")
    d = load_country_frames(smoke=args.smoke)
    log(run, f"Loaded n={len(d):,} · USA {int((d.country=='USA').sum()):,} · IND {int((d.country=='IND').sum()):,} · cities {d.city.nunique()}")
    d[META].to_parquet(run / "artifacts_frame_meta.parquet")
    # save feature matrices by country for folds (memory)
    cache = run / "cache"
    cache.mkdir(exist_ok=True)

    folds = [("USA", "IND"), ("IND", "USA")]  # (train, hold)
    ghsl = ghsl_city_table()
    ghsl.to_csv(run / "ghsl_city_board.csv", index=False)

    xgb_results = []
    if args.only in ("xgb", "all"):
        write_progress(run, stage="xgb_loco", completed=0)
        # materialize arrays once
        X = np.nan_to_num(d[FEAT_464].to_numpy(np.float32), nan=0.0)
        y_reg = d[["tr", "tn"]].to_numpy(np.float32)
        y_bin = (d.tc == "res").to_numpy(np.int32)
        cities = d.city.to_numpy()
        countries = d.country.to_numpy()

        payloads = []
        gpu_list = cap["free_gpu_indices"] or [0]
        for i, (tr_c, hold_c) in enumerate(folds):
            fd = run / "folds" / f"xgb_hold_{hold_c}"
            if (fd / "DONE").exists():
                xgb_results.append(json.loads((fd / "metrics.json").read_text()))
                log(run, f"xgb hold {hold_c}: reuse")
                continue
            tr = countries == tr_c
            te = countries == hold_c
            tag = f"{tr_c}_to_{hold_c}"
            np.save(cache / f"{tag}_Xtr.npy", X[tr])
            np.save(cache / f"{tag}_Xte.npy", X[te])
            np.save(cache / f"{tag}_ytr_reg.npy", y_reg[tr])
            np.save(cache / f"{tag}_yte_reg.npy", y_reg[te])
            np.save(cache / f"{tag}_ytr_bin.npy", y_bin[tr])
            np.save(cache / f"{tag}_yte_tc.npy", d.tc.to_numpy()[te])
            np.save(cache / f"{tag}_yte_city.npy", cities[te])
            device = f"cuda:{gpu_list[i % len(gpu_list)]}"
            payloads.append(
                dict(
                    Xtr=str(cache / f"{tag}_Xtr.npy"),
                    Xte=str(cache / f"{tag}_Xte.npy"),
                    ytr_reg=str(cache / f"{tag}_ytr_reg.npy"),
                    yte_reg=str(cache / f"{tag}_yte_reg.npy"),
                    ytr_bin=str(cache / f"{tag}_ytr_bin.npy"),
                    yte_tc=str(cache / f"{tag}_yte_tc.npy"),
                    yte_city=str(cache / f"{tag}_yte_city.npy"),
                    device=device,
                    n_jobs=max(1, cap["xgb_n_jobs"] // max(1, len(payloads) + 1)),
                    out_dir=str(fd),
                    hold_country=hold_c,
                    train_country=tr_c,
                )
            )

        if payloads:
            # fix n_jobs now that we know count
            for p in payloads:
                p["n_jobs"] = max(1, cap["cpu_workers"] // max(1, len(payloads)))
            log(run, f"Launching {len(payloads)} XGB LOCO folds in parallel…")
            # spawn to isolate CUDA
            ctx_payloads = payloads
            with ProcessPoolExecutor(max_workers=len(payloads), mp_context=__import__("multiprocessing").get_context("spawn")) as ex:
                futs = [ex.submit(fit_xgb_fold, p) for p in ctx_payloads]
                for fut in futs:
                    r = fut.result()
                    xgb_results.append(r)
                    log(run, f"xgb hold {r['hold_country']}: MAE {r['reg']['mae']:.3f} · clf F1 {r['clf']['macro_f1']:.3f} · {r['seconds']}s")
                    write_progress(run, stage="xgb_loco", completed=len(xgb_results))

        atomic_json(run / "xgb_loco_summary.json", xgb_results)

    vit_results = []
    if args.only in ("vit", "all"):
        write_progress(run, stage="vit_bids")
        ind_cities = sorted(d.loc[d.country == "IND", "city"].unique())
        bid_dir = ensure_india_bids(run, ind_cities, lambda m: log(run, m))
        # persist a slimmer parquet for vit worker
        frame_path = run / "vit_frame.parquet"
        if not frame_path.exists():
            d[META + A + S2_16].to_parquet(frame_path)
        gpu_list = cap["free_gpu_indices"] or [0]
        payloads = []
        for i, (tr_c, hold_c) in enumerate(folds):
            fd = run / "folds" / f"vit_hold_{hold_c}"
            if (fd / "DONE").exists():
                vit_results.append(json.loads((fd / "metrics.json").read_text()))
                continue
            payloads.append(
                dict(
                    frame_parquet=str(frame_path),
                    hold_country=hold_c,
                    train_country=tr_c,
                    device=f"cuda:{gpu_list[i % len(gpu_list)]}",
                    out_dir=str(fd),
                    india_bid_dir=str(bid_dir),
                    max_steps=args.max_steps,
                    epochs=1 if args.smoke else args.epochs,
                )
            )
        if payloads:
            # Sequential folds: each fold loads all country rasters on CPU (~tens of GB).
            log(run, f"Launching {len(payloads)} ViT+S2 LOCO folds sequentially…")
            for p in payloads:
                try:
                    # one GPU worker process isolates CUDA state between folds
                    with ProcessPoolExecutor(
                        max_workers=1,
                        mp_context=__import__("multiprocessing").get_context("spawn"),
                    ) as ex:
                        r = ex.submit(run_vit_fold, p).result()
                    vit_results.append(r)
                    log(run, f"vit hold {r['hold_country']}: MAE {r['mae']:.3f} · F1 {r['macro_f1']:.3f} · {r['seconds']}s")
                    write_progress(run, stage="vit_loco", completed=2 + len(vit_results))
                except Exception:
                    log(run, "ViT fold failed:\n" + traceback.format_exc())
                    raise
        atomic_json(run / "vit_loco_summary.json", vit_results)

    # ---- aggregate tables + figures ----
    rows = []
    for r in xgb_results:
        hold = r["hold_country"]
        gsub = ghsl[ghsl.country == hold]
        rows.append(
            dict(
                model="r_xgb_rings_s2",
                protocol="loco",
                hold_country=hold,
                train_country=r["train_country"],
                ae_mae=r["reg"]["mae"],
                ae_f1_clf=r["clf"]["macro_f1"],
                ae_f1_from_reg=r["reg"]["macro_f1"],
                ghsl_mae_citymean=float(gsub.ghsl_mae.mean()) if len(gsub) else float("nan"),
                ghsl_f1_citymean=float(gsub.ghsl_f1.mean()) if len(gsub) else float("nan"),
                n=r["reg"]["n"],
            )
        )
        # city wins vs GHSL board MAE
        wins = 0
        for c in r["by_city"]:
            hit = gsub.loc[gsub.city == c["city"], "ghsl_mae"]
            if len(hit) and c["mae"] < float(hit.iloc[0]):
                wins += 1
        rows[-1]["mae_wins"] = wins
        rows[-1]["n_cities"] = len(r["by_city"])
        # city csv
        pd.DataFrame(r["by_city"]).assign(hold_country=hold, model="r_xgb_rings_s2").to_csv(
            run / f"mae_by_city_xgb_hold_{hold}.csv", index=False
        )
    for r in vit_results:
        hold = r["hold_country"]
        gsub = ghsl[ghsl.country == hold]
        rows.append(
            dict(
                model="d_vit_ae_s2",
                protocol="loco",
                hold_country=hold,
                train_country=r["train_country"],
                ae_mae=r["mae"],
                ae_f1_clf=float("nan"),
                ae_f1_from_reg=r["macro_f1"],
                ghsl_mae_citymean=float(gsub.ghsl_mae.mean()) if len(gsub) else float("nan"),
                ghsl_f1_citymean=float(gsub.ghsl_f1.mean()) if len(gsub) else float("nan"),
                n=r["n"],
            )
        )
        pd.DataFrame(r["by_city"]).assign(hold_country=hold, model="d_vit_ae_s2").to_csv(
            run / f"mae_by_city_vit_hold_{hold}.csv", index=False
        )

    summary = dict(
        finished_at=utc(),
        run_dir=str(run.relative_to(ROOT)),
        excluded="JPN — no rings/S2/ViT features in repo",
        models=["r_xgb_rings_s2", "c_xgbclf_rings_s2", "d_vit_ae_s2"],
        protocol="leave-one-country-out USA↔IND",
        n_cells=int(len(d)),
        countries=dict(USA=int((d.country == "USA").sum()), IND=int((d.country == "IND").sum())),
        results=rows,
        status="completed",
    )
    atomic_json(run / "summary.json", summary)
    pd.DataFrame(rows).to_csv(run / "loco_country_summary.csv", index=False)
    (run / "DONE").write_text(utc() + "\n")
    write_progress(run, stage="done", completed=int(4 if args.only == "all" else 2), status="completed")
    log(run, f"DONE → {run / 'summary.json'}")
    for row in rows:
        log(
            run,
            f"  {row['model']} hold {row['hold_country']}: MAE {row['ae_mae']:.3f} vs GHSL {row['ghsl_mae_citymean']:.3f} · "
            f"clf F1 {row.get('ae_f1_clf', float('nan')):.3f} vs GHSL {row['ghsl_f1_citymean']:.3f}",
        )


if __name__ == "__main__":
    main()
