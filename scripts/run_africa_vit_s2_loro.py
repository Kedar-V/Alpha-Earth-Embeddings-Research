#!/usr/bin/env python3
"""Africa EGY+NGA leave-one-city-out ViT+S2 (FootprintViTFusion).

Pipeline:
  1) S2_16 cues for all 10 LORO cities (Element84 STAC; reuse africa_ae_s2_pixel sampler)
  2) Per-city 10 m AE grids from lon/lat → 16×16 neighborhood patches + mask
  3) Within-country LORO train of FootprintViTFusion (week14 arch, week19-ish epochs)
  4) OOF share MAE + macro F1 vs GHSL city baselines

Observability: progress.json, job.log, checkpoints/fold_*/DONE, summary.json, resources.jsonl.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
import traceback
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, mean_absolute_error
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
MP_CTX = mp.get_context("spawn")

BALANCED = (
    ROOT
    / "outputs/africa_city_loro_gpu/20261113_125451/artifacts/balanced_pure.parquet"
)
GHSL_F1 = ROOT / "outputs/ghsl_perf_by_region/ghsl_macro_f1_by_city.csv"
GHSL_MAE = ROOT / "outputs/africa_loro_vs_ghsl/20261113_125810/artifacts/compare_metrics.csv"

AE_COLS = [f"a{i:02d}" for i in range(64)]
S2_FEATS = [
    "s2_blue", "s2_green", "s2_red", "s2_nir", "s2_brightness", "s2_blue_dom", "s2_ndvi",
    "s2_contrast_small", "s2_contrast_large", "s2_contrast_ratio",
    "fp_area_m2", "fp_equiv_diam_m", "fp_compactness", "s2_nres_score", "s2_n_pix", "s2_ok",
]
# Constant 10 m pixel footprint cues — never fill missing merges with 0 (breaks z-score).
FP_AREA_M2 = 100.0
FP_EQUIV_DIAM_M = float(2.0 * np.sqrt(FP_AREA_M2 / np.pi))
FP_COMPACT = 1.0
FP_DEFAULTS = {
    "fp_area_m2": FP_AREA_M2,
    "fp_equiv_diam_m": FP_EQUIV_DIAM_M,
    "fp_compactness": FP_COMPACT,
}
PAD = 16
SEED = 42
WEB_M = 6378137.0
STD_FLOOR = 1e-3  # near-constant cols → sd=1 so z≈0

# Headroom-aware defaults (overridden after probe)
DEFAULT_S2_WORKERS = 4
DEFAULT_FOLD_WORKERS = 2
DEFAULT_EPOCHS = 3
DEFAULT_BATCH = 256
LR = 3e-4


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n")
    tmp.replace(path)


def log(run_dir: Path, msg: str) -> None:
    line = f"[{utc_now()}] {msg}"
    print(line, flush=True)
    with (run_dir / "job.log").open("a") as f:
        f.write(line + "\n")


def write_progress(run_dir: Path, **kwargs: Any) -> None:
    path = run_dir / "progress.json"
    prev: dict[str, Any] = {}
    if path.exists():
        try:
            prev = json.loads(path.read_text())
        except Exception:
            prev = {}
    prev.update(kwargs)
    prev["updated_at"] = utc_now()
    prev["last_progress_at"] = utc_now()
    if "_t0" in prev:
        elapsed = max(1e-6, time.time() - float(prev["_t0"]))
        prev["elapsed_seconds"] = round(elapsed, 1)
        if "completed" in prev and "total" in prev and int(prev["total"]) > 0:
            done, total = int(prev["completed"]), int(prev["total"])
            rate = done / elapsed
            prev["rate_per_second"] = round(rate, 4)
            prev["percent_complete"] = round(100.0 * done / total, 2)
            prev["eta_seconds"] = round(max(0.0, total - done) / rate, 1) if rate > 0 else None
    atomic_json(path, prev)


def lonlat_to_webm(lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.radians(lon.astype(np.float64)) * WEB_M
    y = np.log(np.tan(np.pi / 4.0 + np.radians(lat.astype(np.float64)) / 2.0)) * WEB_M
    return x, y


def load_vit_class():
    spec = importlib.util.spec_from_file_location(
        "w14", ROOT / "scripts/run_week14_ae_grid_vit_s2_loro.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod.FootprintViTFusion


def load_s2_worker():
    # Import by real module name so ProcessPool can pickle process_city_s2.
    import run_africa_ae_s2_pixel as mod  # scripts/ already on sys.path

    # Extend datetime windows for LORO cities missing from the intl-5 map
    for cid, win in {
        "EGY_ALEXANDRIA": "2018-05-01T00:00:00Z/2018-09-30T23:59:59Z",
        "EGY_ASWAN": "2018-05-01T00:00:00Z/2018-09-30T23:59:59Z",
        "EGY_LUXOR": "2018-05-01T00:00:00Z/2018-09-30T23:59:59Z",
        "EGY_PORT_SAID": "2018-05-01T00:00:00Z/2018-09-30T23:59:59Z",
        "NGA_ABUJA": "2017-12-01T00:00:00Z/2018-02-28T23:59:59Z",
        "NGA_IBADAN": "2017-12-01T00:00:00Z/2018-02-28T23:59:59Z",
        "NGA_KANO": "2017-12-01T00:00:00Z/2018-02-28T23:59:59Z",
        "NGA_PORT_HARCOURT": "2017-12-01T00:00:00Z/2018-02-28T23:59:59Z",
    }.items():
        mod.CITY_S2_DATETIME.setdefault(cid, win)
        mod.CITY_CLOUD_LT.setdefault(cid, 40 if cid.startswith("NGA") else 30)
    return mod


def city_country(cid: str) -> str:
    return cid.split("_", 1)[0]


def ensure_ae(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for i, c in enumerate(AE_COLS):
        if c not in out.columns and f"A{i:02d}" in out.columns:
            out[c] = out[f"A{i:02d}"]
    missing = [c for c in AE_COLS if c not in out.columns]
    if missing:
        raise SystemExit(f"missing AE cols: {missing[:5]}")
    return out


def build_city_index(g: pd.DataFrame) -> dict[str, Any]:
    """Map each row to grid coords; build sparse AE lookup for neighborhood patches."""
    x, y = lonlat_to_webm(g["pixel_lon"].to_numpy(), g["pixel_lat"].to_numpy())
    ix = np.floor(x / 10.0).astype(np.int64)
    iy = np.floor(y / 10.0).astype(np.int64)
    ae = g[AE_COLS].to_numpy(np.float32)
    lookup: dict[tuple[int, int], np.ndarray] = {}
    for i in range(len(g)):
        lookup[(int(ix[i]), int(iy[i]))] = ae[i]
    return {"ix": ix, "iy": iy, "lookup": lookup, "ae": ae}


def extract_patches(ix: np.ndarray, iy: np.ndarray, lookup: dict, batch_idx: np.ndarray) -> np.ndarray:
    """Return (B, 65, 16, 16) float32 — 64 AE + footprint mask (center + occupied cells)."""
    half0, half1 = 7, 9  # 7+9=16
    out = np.zeros((len(batch_idx), 65, PAD, PAD), dtype=np.float32)
    for bi, row in enumerate(batch_idx):
        cx, cy = int(ix[row]), int(iy[row])
        for di, dx in enumerate(range(-half0, half1)):
            for dj, dy in enumerate(range(-half0, half1)):
                vec = lookup.get((cx + dx, cy + dy))
                if vec is not None:
                    out[bi, :64, di, dj] = vec
                    out[bi, 64, di, dj] = 1.0
        # ensure center marked
        out[bi, 64, half0, half0] = 1.0
        if (cx, cy) in lookup:
            out[bi, :64, half0, half0] = lookup[(cx, cy)]
    return out


class PatchDS(Dataset):
    def __init__(self, patches: np.ndarray, ae_mean: np.ndarray, s2: np.ndarray, y: np.ndarray):
        self.patches = patches
        self.ae_mean = ae_mean
        self.s2 = s2
        self.y = y

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int):
        return (
            torch.from_numpy(self.patches[i]),
            torch.from_numpy(self.ae_mean[i]),
            torch.from_numpy(self.s2[i]),
            torch.from_numpy(self.y[i]),
        )


def score_city(pr: np.ndarray, pn: np.ndarray, tr: np.ndarray, tn: np.ndarray, y_bin: np.ndarray) -> dict:
    mae = float(0.5 * (mean_absolute_error(tr, pr) + mean_absolute_error(tn, pn)))
    pred = np.where(pr >= pn, 1, 0)
    f1 = float(f1_score(y_bin, pred, average="macro", zero_division=0))
    return {"n": int(len(pr)), "mae_mean_res_nres": mae, "macro_f1": f1}


def train_fold(payload: dict[str, Any]) -> dict[str, Any]:
    """One LORO fold in a subprocess (one GPU)."""
    device = payload["device"]
    fold_dir = Path(payload["fold_dir"])
    fold_dir.mkdir(parents=True, exist_ok=True)
    done = fold_dir / "DONE"
    if done.exists() and (fold_dir / "preds.parquet").exists():
        return {"city_id": payload["city_id"], "status": "cached", "fold_dir": str(fold_dir)}

    t0 = time.time()
    try:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(payload["gpu_index"])
        device = "cuda:0"
        FootprintViTFusion = load_vit_class()
        train = pd.read_parquet(payload["train_path"])
        test = pd.read_parquet(payload["test_path"])
        # Build indices on combined city shards listed in payload
        grids = {}
        for cid, p in payload["city_parquets"].items():
            g = ensure_ae(pd.read_parquet(p))
            grids[cid] = (g, build_city_index(g))

        def rows_to_tensors(df: pd.DataFrame):
            patches = []
            ae_means = []
            s2s = []
            ys = []
            for cid, gdf in df.groupby("city_id"):
                g, idx = grids[cid]
                # map test/train rows back to city frame positions via pixel_id
                pos = {pid: i for i, pid in enumerate(g["pixel_id"].to_numpy())}
                ii = np.array([pos[p] for p in gdf["pixel_id"].to_numpy()], dtype=np.int64)
                patches.append(extract_patches(idx["ix"], idx["iy"], idx["lookup"], ii))
                ae_means.append(idx["ae"][ii])
                s2s.append(np.nan_to_num(gdf[S2_FEATS].to_numpy(np.float32)))
                ys.append(gdf[["tr", "tn"]].to_numpy(np.float32))
            return (
                np.concatenate(patches),
                np.concatenate(ae_means),
                np.concatenate(s2s),
                np.concatenate(ys),
            )

        Xtr, Amtr, S2tr, Ytr = rows_to_tensors(train)
        Xte, Amte, S2te, Yte = rows_to_tensors(test)

        # standardize side features on train; floor tiny stds so constant fp_* don't explode
        mu_a, sd_a = Amtr.mean(0), Amtr.std(0)
        mu_s, sd_s = S2tr.mean(0), S2tr.std(0)
        sd_a = np.where(sd_a < STD_FLOOR, 1.0, sd_a).astype(np.float32)
        sd_s = np.where(sd_s < STD_FLOOR, 1.0, sd_s).astype(np.float32)
        Amtr = (Amtr - mu_a) / sd_a
        Amte = (Amte - mu_a) / sd_a
        S2tr = (S2tr - mu_s) / sd_s
        S2te = (S2te - mu_s) / sd_s
        Amtr = np.nan_to_num(Amtr, nan=0.0, posinf=0.0, neginf=0.0)
        Amte = np.nan_to_num(Amte, nan=0.0, posinf=0.0, neginf=0.0)
        S2tr = np.nan_to_num(S2tr, nan=0.0, posinf=0.0, neginf=0.0)
        S2te = np.nan_to_num(S2te, nan=0.0, posinf=0.0, neginf=0.0)

        ds = PatchDS(Xtr, Amtr.astype(np.float32), S2tr.astype(np.float32), Ytr)
        loader = DataLoader(
            ds,
            batch_size=int(payload["batch"]),
            shuffle=True,
            num_workers=0,
            pin_memory=True,
        )
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        net = FootprintViTFusion(s2_dim=16, out_dim=2).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
        lossf = nn.MSELoss()
        hist = []
        for ep in range(int(payload["epochs"])):
            net.train()
            tot = 0.0
            nb = 0
            t1 = time.time()
            for xb, ab, sb, yb in loader:
                xb = xb.to(device, non_blocking=True)
                ab = ab.to(device, non_blocking=True)
                sb = sb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                out = net(xb, ab, sb)
                loss = lossf(out, yb)
                if not torch.isfinite(loss):
                    raise RuntimeError("non-finite loss")
                loss.backward()
                opt.step()
                tot += float(loss)
                nb += 1
            hist.append({"epoch": ep + 1, "train_mse": tot / max(nb, 1), "seconds": round(time.time() - t1, 1)})
            atomic_json(fold_dir / "history.json", hist)
            torch.save(
                {"model": net.state_dict(), "epoch": ep + 1, "mu_a": mu_a, "sd_a": sd_a, "mu_s": mu_s, "sd_s": sd_s},
                fold_dir / "last.pt",
            )

        net.eval()
        preds = []
        with torch.no_grad():
            for i0 in range(0, len(Xte), 512):
                xb = torch.from_numpy(Xte[i0 : i0 + 512]).to(device)
                ab = torch.from_numpy(Amte[i0 : i0 + 512].astype(np.float32)).to(device)
                sb = torch.from_numpy(S2te[i0 : i0 + 512].astype(np.float32)).to(device)
                # week14 protocol: soft shares clipped to [0, 1]
                preds.append(net(xb, ab, sb).float().clamp(0, 1).cpu().numpy())
        p = np.concatenate(preds, 0)
        out = test[["pixel_id", "city_id"]].copy()
        out["pr"] = p[:, 0]
        out["pn"] = p[:, 1]
        out["tr"] = Yte[:, 0]
        out["tn"] = Yte[:, 1]
        out["y_bin"] = test["y_bin"].to_numpy()
        out.to_parquet(fold_dir / "preds.parquet", index=False)
        metrics = score_city(out.pr.to_numpy(), out.pn.to_numpy(), out.tr.to_numpy(), out.tn.to_numpy(), out.y_bin.to_numpy())
        metrics.update({"city_id": payload["city_id"], "seconds": round(time.time() - t0, 1)})
        atomic_json(fold_dir / "metrics.json", metrics)
        done.write_text(utc_now() + "\n")
        return {"city_id": payload["city_id"], "status": "ok", **metrics}
    except Exception as exc:
        (fold_dir / "FAILED").write_text(traceback.format_exc())
        return {"city_id": payload["city_id"], "status": "failed", "error": repr(exc)}


def probe_capacity(run_dir: Path) -> dict[str, Any]:
    import shutil

    mem = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":")
            mem[k] = int(v.strip().split()[0])
    disk = shutil.disk_usage(str(ROOT))
    nproc = os.cpu_count() or 1
    try:
        import subprocess

        smi = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.total,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip().splitlines()
        gpus = []
        for line in smi:
            idx, total, free, util = [x.strip() for x in line.split(",")]
            gpus.append(
                {
                    "index": int(idx),
                    "mem_total_mib": int(float(total)),
                    "mem_free_mib": int(float(free)),
                    "util": int(float(util)),
                }
            )
    except Exception:
        gpus = []

    free_gpus = [g for g in gpus if g["util"] < 10 and g["mem_free_mib"] > 6000]
    # ≤80% of available
    cpu_cap = max(1, int(0.8 * nproc))
    s2_workers = max(1, min(DEFAULT_S2_WORKERS, cpu_cap // 4, len(free_gpus) * 2 or 4))
    # use up to 2 free GPUs (both 3080s free → 2 fold workers)
    fold_workers = max(1, min(DEFAULT_FOLD_WORKERS, len(free_gpus) if free_gpus else 1))
    batch = DEFAULT_BATCH
    if free_gpus:
        # keep VRAM ≤80% free
        vram_budget = int(0.8 * min(g["mem_free_mib"] for g in free_gpus))
        if vram_budget < 5000:
            batch = 128

    cap = {
        "probed_at": utc_now(),
        "host": os.uname().nodename,
        "nproc": nproc,
        "mem_available_kb": mem.get("MemAvailable", 0),
        "mem_total_kb": mem.get("MemTotal", 0),
        "swap_used_kb": mem.get("SwapTotal", 0) - mem.get("SwapFree", 0),
        "disk_total": disk.total,
        "disk_free": disk.free,
        "disk_free_pct": round(100.0 * disk.free / disk.total, 2),
        "gpus": gpus,
        "free_gpus": free_gpus,
        "caps": {
            "s2_workers": s2_workers,
            "fold_workers": fold_workers,
            "batch": batch,
            "epochs": DEFAULT_EPOCHS,
            "cpu_cap": cpu_cap,
        },
        "headroom_note": "disk on /data already <20% free; keep mosaics ephemeral and delete after S2 sample",
    }
    atomic_json(run_dir / "capacity.json", cap)
    (run_dir / "environment.txt").write_text(json.dumps(cap, indent=2) + "\n")
    return cap


def resource_sampler(run_dir: Path, stop_flag: Path) -> None:
    """Background light sampler until stop_flag exists."""
    import shutil

    out = run_dir / "resources.jsonl"
    while not stop_flag.exists():
        mem_a = 0
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable"):
                    mem_a = int(line.split()[1])
                if line.startswith("SwapTotal"):
                    swap_t = int(line.split()[1])
                if line.startswith("SwapFree"):
                    swap_f = int(line.split()[1])
        disk = shutil.disk_usage(str(ROOT))
        row = {
            "ts": utc_now(),
            "mem_available_kb": mem_a,
            "swap_used_kb": swap_t - swap_f,
            "disk_free": disk.free,
            "disk_free_pct": round(100.0 * disk.free / disk.total, 2),
        }
        with out.open("a") as f:
            f.write(json.dumps(row) + "\n")
        # soft breach signal
        if mem_a < 0.2 * (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024):
            log(run_dir, f"HEADROOM_WARN mem_available_kb={mem_a}")
        time.sleep(30)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, default=None)
    ap.add_argument("--balanced", type=Path, default=BALANCED)
    ap.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    ap.add_argument("--batch", type=int, default=0, help="0 = from capacity probe")
    ap.add_argument("--s2-workers", type=int, default=0)
    ap.add_argument("--fold-workers", type=int, default=0)
    ap.add_argument("--smoke-city", type=str, default="", help="if set, only this held-out city")
    ap.add_argument("--skip-s2", action="store_true")
    args = ap.parse_args()

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = args.run_dir or (ROOT / "outputs" / "africa_vit_s2_loro" / ts)
    for sub in ("checkpoints", "artifacts", "failures", "s2_feats", "s2_mosaics", "logs", "folds"):
        (run_dir / sub).mkdir(parents=True, exist_ok=True)
    (run_dir / "job.pid").write_text(str(os.getpid()) + "\n")
    latest = ROOT / "outputs" / "africa_vit_s2_loro" / "latest"
    if latest.is_symlink() or latest.exists():
        latest.unlink()
    latest.symlink_to(run_dir.name)

    t0 = time.time()
    write_progress(run_dir, status="running", stage="probe", started_at=utc_now(), _t0=t0)
    cap = probe_capacity(run_dir)
    s2_workers = args.s2_workers or cap["caps"]["s2_workers"]
    fold_workers = args.fold_workers or cap["caps"]["fold_workers"]
    batch = args.batch or cap["caps"]["batch"]
    epochs = args.epochs
    gpu_indices = [g["index"] for g in cap["free_gpus"]] or [0]
    (run_dir / "launch.txt").write_text(
        f"pid={os.getpid()}\nstarted={utc_now()}\nepochs={epochs}\nbatch={batch}\n"
        f"s2_workers={s2_workers}\nfold_workers={fold_workers}\ngpus={gpu_indices}\n"
        f"balanced={args.balanced}\n"
    )
    log(
        run_dir,
        f"Africa ViT+S2 LORO start → {run_dir} · GPUs={gpu_indices} "
        f"s2_workers={s2_workers} fold_workers={fold_workers} batch={batch} epochs={epochs}",
    )
    log(
        run_dir,
        f"Capacity: disk_free={cap['disk_free_pct']}% mem_avail_kb={cap['mem_available_kb']} "
        f"(disk already tight; mosaics deleted after sample)",
    )

    stop_flag = run_dir / "STOP_SAMPLER"
    if stop_flag.exists():
        stop_flag.unlink()
    import threading

    th = threading.Thread(target=resource_sampler, args=(run_dir, stop_flag), daemon=True)
    th.start()

    bal = ensure_ae(pd.read_parquet(args.balanced))
    # soft targets
    bal["tr"] = bal["frac_res_full"].astype(np.float32)
    bal["tn"] = bal["frac_nres_full"].astype(np.float32)
    bal["y_bin"] = (bal["binary_label"].astype(str).str.lower().isin(["1", "res", "residential"])).astype(np.int32)
    if bal["y_bin"].sum() == 0:
        # fallback: majority soft share
        bal["y_bin"] = (bal["tr"] >= bal["tn"]).astype(np.int32)

    cities = sorted(bal["city_id"].unique())
    if args.smoke_city:
        # keep all train cities in country, hold out smoke only
        cities_run = [args.smoke_city]
    else:
        cities_run = cities
    log(run_dir, f"Balanced n={len(bal):,} cities={cities}")

    # ---------- S2 ----------
    write_progress(run_dir, stage="s2_extract", total=len(cities), completed=0)
    s2mod = load_s2_worker()
    payloads = []
    for cid in cities:
        shard = run_dir / "checkpoints" / f"pixels_{cid}.parquet"
        if not shard.exists():
            bal.loc[bal["city_id"] == cid, ["pixel_id", "pixel_lon", "pixel_lat"]].to_parquet(shard, index=False)
        out_s2 = run_dir / "s2_feats" / f"{cid}.parquet"
        payloads.append(
            {
                "city_id": cid,
                "pixels_path": str(shard),
                "out_path": str(out_s2),
                "mosaic_path": str(run_dir / "s2_mosaics" / f"{cid}_bgrn.tif"),
                "run_dir": str(run_dir),
                "max_scenes": 4,
            }
        )

    if not args.skip_s2:
        done_n = sum(1 for p in payloads if Path(p["out_path"]).exists())
        write_progress(run_dir, completed=done_n)
        todo = [p for p in payloads if not Path(p["out_path"]).exists()]
        log(run_dir, f"S2 extract todo={len(todo)} cached={done_n} workers={s2_workers}")
        if todo:
            # ThreadPool: STAC/rasterio is I/O-bound; keeps CITY_* patches from load_s2_worker.
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=s2_workers) as pool:
                futs = {pool.submit(s2mod.process_city_s2, p): p["city_id"] for p in todo}
                for fut in as_completed(futs):
                    cid = futs[fut]
                    try:
                        r = fut.result()
                        log(
                            run_dir,
                            f"S2 {cid}: {r.get('status')} n={r.get('n')} s2_ok={r.get('s2_ok', 0):.3f}",
                        )
                    except Exception as exc:
                        (run_dir / "failures" / f"s2_{cid}.txt").write_text(repr(exc))
                        log(run_dir, f"S2 {cid}: FAILED {exc!r}")
                    done_n += 1
                    write_progress(run_dir, completed=done_n, current_city=cid)
                    # delete mosaic to free disk
                    mos = run_dir / "s2_mosaics" / f"{cid}_bgrn.tif"
                    if mos.exists():
                        try:
                            mos.unlink()
                        except Exception:
                            pass

    # join S2
    s2_parts = []
    for cid in cities:
        p = run_dir / "s2_feats" / f"{cid}.parquet"
        if not p.exists():
            raise SystemExit(f"missing S2 feats for {cid}")
        s2_parts.append(pd.read_parquet(p))
    s2 = pd.concat(s2_parts, ignore_index=True)
    feat = bal.merge(s2, on=["pixel_id", "city_id"], how="left")
    miss = int(feat["s2_ok"].isna().sum()) if "s2_ok" in feat.columns else len(feat)
    if miss:
        log(run_dir, f"WARN S2 merge miss={miss}/{len(feat)} ({100.0 * miss / len(feat):.1f}%) — check pixel_id alignment")
    for c in S2_FEATS:
        if c not in feat.columns:
            feat[c] = np.nan
        if c in FP_DEFAULTS:
            feat[c] = feat[c].fillna(FP_DEFAULTS[c])
        else:
            # missing spectral → 0; s2_ok stays 0 so the head sees a failed sample
            feat[c] = feat[c].fillna(0.0)
    # persist per-city feature shards (small)
    city_paths = {}
    for cid, g in feat.groupby("city_id"):
        path = run_dir / "checkpoints" / f"feat_{cid}.parquet"
        cols = ["pixel_id", "city_id", "pixel_lon", "pixel_lat", "tr", "tn", "y_bin"] + AE_COLS + S2_FEATS
        g[cols].to_parquet(path, index=False)
        city_paths[cid] = str(path)
    log(run_dir, f"Feature shards ready for {len(city_paths)} cities")

    # ---------- LORO folds ----------
    folds = []
    for cid in cities_run:
        country = city_country(cid)
        train_cities = [c for c in cities if city_country(c) == country and c != cid]
        if not train_cities:
            log(run_dir, f"skip {cid}: no in-country train cities")
            continue
        folds.append(cid)

    write_progress(run_dir, stage="train_loro", total=len(folds), completed=0, unit="folds")
    # materialize train/test parquet per fold (references)
    fold_payloads = []
    for i, cid in enumerate(folds):
        country = city_country(cid)
        train_cities = [c for c in cities if city_country(c) == country and c != cid]
        fold_dir = run_dir / "folds" / f"{i:02d}_{cid}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        train_path = fold_dir / "train.parquet"
        test_path = fold_dir / "test.parquet"
        if not test_path.exists():
            feat[feat.city_id == cid].to_parquet(test_path, index=False)
        if not train_path.exists():
            feat[feat.city_id.isin(train_cities)].to_parquet(train_path, index=False)
        fold_payloads.append(
            {
                "city_id": cid,
                "fold_dir": str(fold_dir),
                "train_path": str(train_path),
                "test_path": str(test_path),
                "city_parquets": {c: city_paths[c] for c in train_cities + [cid]},
                "device": f"cuda:{gpu_indices[i % len(gpu_indices)]}",
                "gpu_index": gpu_indices[i % len(gpu_indices)],
                "epochs": epochs,
                "batch": batch,
            }
        )

    results = []
    # run folds with bounded GPU concurrency
    log(run_dir, f"Training {len(fold_payloads)} folds with fold_workers={fold_workers}")
    # ProcessPool: one fold per process
    completed = 0
    # sequential batches of fold_workers
    for start in range(0, len(fold_payloads), fold_workers):
        batch_p = fold_payloads[start : start + fold_workers]
        with ProcessPoolExecutor(max_workers=len(batch_p), mp_context=MP_CTX) as pool:
            futs = {pool.submit(train_fold, p): p["city_id"] for p in batch_p}
            for fut in as_completed(futs):
                cid = futs[fut]
                try:
                    r = fut.result()
                except Exception as exc:
                    r = {"city_id": cid, "status": "failed", "error": repr(exc)}
                    (run_dir / "failures" / f"fold_{cid}.txt").write_text(repr(exc))
                results.append(r)
                completed += 1
                write_progress(run_dir, completed=completed, current_city=cid)
                log(run_dir, f"Fold {cid}: {r.get('status')} mae={r.get('mae_mean_res_nres')} f1={r.get('macro_f1')}")

    # ---------- aggregate ----------
    write_progress(run_dir, stage="aggregate")
    pred_parts = []
    for p in fold_payloads:
        pp = Path(p["fold_dir"]) / "preds.parquet"
        if pp.exists():
            pred_parts.append(pd.read_parquet(pp))
    if not pred_parts:
        log(run_dir, "No predictions; FAILED")
        write_progress(run_dir, status="failed", stage="no_preds")
        stop_flag.write_text("1\n")
        (run_dir / "FAILED").write_text("no preds\n")
        return 1

    oof = pd.concat(pred_parts, ignore_index=True)
    oof.to_parquet(run_dir / "artifacts" / "oof_predictions.parquet", index=False)

    rows = []
    for cid, g in oof.groupby("city_id"):
        m = score_city(
            g.pr.to_numpy(), g.pn.to_numpy(), g.tr.to_numpy(), g.tn.to_numpy(), g.y_bin.to_numpy()
        )
        m["city_id"] = cid
        rows.append(m)
    city_m = pd.DataFrame(rows)

    # GHSL join
    ghsl_f1 = pd.read_csv(GHSL_F1)
    name_map = {
        "Alexandria": "EGY_ALEXANDRIA",
        "Aswan": "EGY_ASWAN",
        "Cairo": "EGY_CAIRO",
        "Luxor": "EGY_LUXOR",
        "Port Said": "EGY_PORT_SAID",
        "Abuja": "NGA_ABUJA",
        "Ibadan": "NGA_IBADAN",
        "Kano": "NGA_KANO",
        "Lagos": "NGA_LAGOS",
        "Port Harcourt": "NGA_PORT_HARCOURT",
    }
    ghsl_f1 = ghsl_f1[ghsl_f1.region == "Africa"].copy()
    ghsl_f1["city_id"] = ghsl_f1["city"].map(name_map)
    ghsl_mae = pd.read_csv(GHSL_MAE)
    ghsl_mae = ghsl_mae[(ghsl_mae.level == "city") & (ghsl_mae.model == "ghsl_built_s")][
        ["city_id", "mae_mean_res_nres"]
    ].rename(columns={"mae_mean_res_nres": "ghsl_mae"})
    city_m = city_m.merge(ghsl_f1[["city_id", "macro_f1"]].rename(columns={"macro_f1": "ghsl_macro_f1"}), on="city_id", how="left")
    city_m = city_m.merge(ghsl_mae, on="city_id", how="left")
    city_m["ae_wins_f1"] = city_m["macro_f1"] > city_m["ghsl_macro_f1"]
    city_m["ae_wins_mae"] = city_m["mae_mean_res_nres"] < city_m["ghsl_mae"]
    city_m.to_csv(run_dir / "artifacts" / "city_metrics.csv", index=False)

    summary = {
        "status": "completed",
        "model": "FootprintViTFusion + S2_16",
        "protocol": "within-country leave-one-city-out (EGY+NGA)",
        "n_cities": int(len(city_m)),
        "mean_macro_f1": float(city_m.macro_f1.mean()),
        "mean_mae": float(city_m.mae_mean_res_nres.mean()),
        "f1_wins_vs_ghsl": int(city_m.ae_wins_f1.sum()),
        "mae_wins_vs_ghsl": int(city_m.ae_wins_mae.sum()),
        "runtime_seconds": round(time.time() - t0, 1),
        "epochs": epochs,
        "batch": batch,
        "run_dir": str(run_dir),
        "city_metrics": str(run_dir / "artifacts" / "city_metrics.csv"),
    }
    atomic_json(run_dir / "summary.json", summary)
    atomic_json(run_dir / "artifacts" / "summary.json", summary)
    (run_dir / "DONE").write_text(json.dumps(summary, indent=2) + "\n")
    write_progress(run_dir, status="completed", stage="done", **{k: summary[k] for k in ("mean_macro_f1", "mean_mae", "f1_wins_vs_ghsl", "mae_wins_vs_ghsl")})
    stop_flag.write_text("1\n")
    log(run_dir, f"DONE mean_f1={summary['mean_macro_f1']:.3f} mean_mae={summary['mean_mae']:.3f} "
        f"F1 wins {summary['f1_wins_vs_ghsl']}/10 MAE wins {summary['mae_wins_vs_ghsl']}/10")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
