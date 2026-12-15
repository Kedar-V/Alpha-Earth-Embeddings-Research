"""Zero-shot USA -> India LOCO (2-way, tile_balance, Tile ViT + Tile-S2 + Rings) with GHSL SMOD breakdown."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm.auto import tqdm

from ae_landuse.config import AE_BANDS, PathsConfig, PipelineConfig, TrainConfig, US_REGIONS
from ae_landuse.ghsl import GHSLPipeline, SMODTagger
from ae_landuse.preprocessing import PreprocessingPipeline
from ae_landuse.run_context import RunContext, utc_now as utc_now_str
from ae_landuse.training.dataset import RasterPatchCache, write_raw_npy_cache
from ae_landuse.training.metrics import Evaluator
from ae_landuse.training.model import FootprintViTFusion

INDIA_REGIONS = (
    "IND_AHMEDABAD",
    "IND_BENGALURU",
    "IND_CHENNAI",
    "IND_DELHI",
    "IND_HYDERABAD",
    "IND_JAIPUR",
    "IND_KOLKATA",
    "IND_LUCKNOW",
    "IND_MUMBAI",
    "IND_PUNE",
)


# Peak RSS of one India preprocessing worker (60x60 km, 64-band AE + Overture), measured on gaia
# 2026-12-02 at ~35 GB; budget 40 GB. Headroom covers DDP ranks (~3 GB each), eval, other users.
PREP_WORKER_PEAK_GB = 40.0
PREP_HEADROOM_GB = 48.0


def _mem_available_gb() -> float:
    with open("/proc/meminfo") as fh:
        for line in fh:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1e6
    return 0.0


def _auto_prep_workers(n_regions: int) -> tuple[int, str]:
    """Size preprocessing workers from this machine's free RAM and cores (RAM is the binding limit)."""
    avail = _mem_available_gb()
    by_ram = int((avail - PREP_HEADROOM_GB) // PREP_WORKER_PEAK_GB)
    by_cpu = max(1, (os.cpu_count() or 1) // 2)
    n = max(1, min(n_regions, by_cpu, by_ram))
    why = (f"MemAvailable={avail:.0f} GB, headroom={PREP_HEADROOM_GB:.0f} GB, ~{PREP_WORKER_PEAK_GB:.0f} GB/worker "
           f"-> by_ram={by_ram}, by_cpu={by_cpu}, regions={n_regions} -> {n} workers")
    return n, why


def _india_prep_cfg() -> PipelineConfig:
    return PipelineConfig(
        level="tile",
        task="2way",
        balance_strategy="tile_balance",
        regions=INDIA_REGIONS,
        use_rings=True,
        paths=PathsConfig(outputs_dir=Path("outputs/clean_pipeline").resolve()).resolved(),
    )


def _preprocess_india(ind_prep_dir: Path, workers: int) -> Path:
    """Run PreprocessingPipeline (tile/2way/tile_balance) on all 10 India cities in parallel.

    Per-city parquet checkpoints in `ind_prep_dir` are reused on relaunch (force=False).
    """
    pipe = PreprocessingPipeline(_india_prep_cfg(), run_dir=ind_prep_dir)
    return pipe.run(force=False, workers=workers)


def _log(ctx: RunContext | None, msg: str) -> None:
    if ctx is not None:
        ctx.log(msg, stage="us_train")
    else:
        print(msg, flush=True)


def _train_cache_dir(us_prep_dir: Path, us_cfg: PipelineConfig) -> Path:
    tag = f"train_cache_{us_cfg.level}_{us_cfg.task}_{us_cfg.balance_strategy}_{'rings' if us_cfg.use_rings else 'norings'}"
    return us_prep_dir.resolve() / tag


def _build_train_cache(us_prep_dir: Path, us_cfg: PipelineConfig) -> Path:
    """Write normalised US training arrays once next to the preprocessing checkpoints (reused if DONE)."""
    out = _train_cache_dir(us_prep_dir, us_cfg)
    if (out / "DONE").exists():
        return out
    tmp = out.with_name(out.name + f".tmp{os.getpid()}")
    tmp.mkdir(parents=True, exist_ok=True)
    cols = ["region", "utm_x", "utm_y", "tc", "tr", "tn", "bal", *AE_BANDS, *us_cfg.side_columns]
    df = pd.concat(
        [pd.read_parquet(us_prep_dir / "checkpoints" / f"{reg}.parquet", columns=cols,
                         filters=[("bal", "==", True), ("tc", "in", ["res", "nres"])]) for reg in us_cfg.regions],
        ignore_index=True,
    )
    side_ae = df[list(AE_BANDS)].to_numpy(np.float32)
    side_extra = np.nan_to_num(df[list(us_cfg.side_columns)].to_numpy(np.float32))
    mu_a, sd_a = side_ae.mean(0), side_ae.std(0) + 1e-6
    mu_s, sd_s = side_extra.mean(0), side_extra.std(0) + 1e-6
    regions = list(us_cfg.regions)
    code = pd.Categorical(df["region"], categories=regions).codes.astype(np.int8)
    assert (code >= 0).all()
    for k, v in {
        "region_code": code, "utm_x": df["utm_x"].to_numpy(np.float64), "utm_y": df["utm_y"].to_numpy(np.float64),
        "sa": ((side_ae - mu_a) / sd_a).astype(np.float32), "ss": ((side_extra - mu_s) / sd_s).astype(np.float32),
        "targets": df[["tr", "tn"]].to_numpy(np.float32), "mu_a": mu_a, "sd_a": sd_a, "mu_s": mu_s, "sd_s": sd_s,
    }.items():
        np.save(tmp / f"{k}.npy", v)
    (tmp / "meta.json").write_text(json.dumps({"n": len(df), "regions": regions, "side_dim": int(side_extra.shape[1]),
                                               "side_columns": list(us_cfg.side_columns), "source": str(us_prep_dir.resolve())}))
    (tmp / "DONE").write_text(utc_now_str())
    if out.exists():  # a stale partial dir without DONE
        import shutil
        shutil.rmtree(out)
    tmp.rename(out)
    return out


def _train_us_full(
    us_prep_dir: Path,
    us_cfg: PipelineConfig,
    tcfg: TrainConfig,
    ckpt_path: Path,
    device_str: str = "cuda:0",
    ctx: RunContext | None = None,
) -> dict[str, Any]:
    """Train FootprintViTFusion (tile/2way/tile_balance) on ALL 10 US cities.

    DDP-aware: when torch.distributed is initialised, each rank owns one GPU and its own patch cache,
    every rank draws the identical global permutation, and rank r trains on global_batch[r::world].
    Gradients are all-reduced by DDP, so the effective batch is tcfg.batch_size across all ranks.
    Rank 0 alone writes progress, metrics, and checkpoints.
    """
    ddp = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if ddp else 0
    world = dist.get_world_size() if ddp else 1
    is_main = rank == 0
    ctx = ctx if is_main else None
    device = torch.device(device_str)
    # One-time caches in pipeline_data (rank 0 builds, every rank memory-maps): normalised training
    # arrays and pre-decoded int8 AE cubes. Without them all ranks decode the same parquet + GeoTIFFs
    # at once, which took ~6.5 min of DDP startup.
    cache_dir = _build_train_cache(us_prep_dir, us_cfg) if is_main else _train_cache_dir(us_prep_dir, us_cfg)
    raw_npy_dir = us_cfg.paths.ae_rasters_dir.parent / "npy_cache"
    if is_main:
        t_c = time.time()
        write_raw_npy_cache(us_cfg.regions, us_cfg.paths.ae_rasters_dir, raw_npy_dir)
        _log(ctx, f"[US train] Caches ready ({cache_dir.name}, raw npy) in {time.time() - t_c:.1f}s")
    if ddp:
        dist.barrier()
    meta = json.loads((cache_dir / "meta.json").read_text())
    arr = {k: np.load(cache_dir / f"{k}.npy", mmap_mode="r") for k in ("region_code", "utm_x", "utm_y", "sa", "ss", "targets")}
    mu_a, sd_a, mu_s, sd_s = (np.load(cache_dir / f"{k}.npy") for k in ("mu_a", "sd_a", "mu_s", "sd_s"))
    n = int(meta["n"])
    geo = pd.DataFrame({"region": np.asarray(meta["regions"], dtype=object)[arr["region_code"]],
                        "utm_x": arr["utm_x"], "utm_y": arr["utm_y"]})
    if is_main:
        _log(ctx, f"[US train] Loaded {n:,} balanced US 2-way tiles from cache; DDP world={world}")

    cache = RasterPatchCache(
        regions=us_cfg.regions,
        ae_rasters_dir=us_cfg.paths.ae_rasters_dir,
        level="tile",
        device=device,
        bid_dir=None,
        pad_px=tcfg.pad_px,
        raw_npy_dir=raw_npy_dir,
    )
    d_r, d_c, d_b, regs_np = cache.build_geo_index(geo)
    sa = torch.from_numpy(np.ascontiguousarray(arr["sa"])).to(device)
    ss = torch.from_numpy(np.ascontiguousarray(arr["ss"])).to(device)
    y_t = torch.from_numpy(np.ascontiguousarray(arr["targets"])).to(device)
    side_dim = int(meta["side_dim"])
    del geo, arr

    torch.manual_seed(tcfg.seed)
    np.random.seed(tcfg.seed)
    net = FootprintViTFusion(
        side_dim=side_dim,
        emb_dim=tcfg.emb_dim,
        patch_size=tcfg.patch_size,
        depth=tcfg.depth,
        heads=tcfg.heads,
        dropout=tcfg.dropout,
    ).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=tcfg.lr, weight_decay=tcfg.weight_decay)
    loss_fn = nn.MSELoss()

    all_idx = torch.arange(n, device=device)
    gen = torch.Generator(device="cpu").manual_seed(tcfg.seed)
    history: list[dict[str, Any]] = []

    # Resumable per-epoch checkpoint; only reused when the training config matches exactly.
    last_path = ckpt_path.with_name("us_full_last.pt")
    sig = {"n": n, "batch_size": tcfg.batch_size, "epochs": tcfg.epochs, "lr": tcfg.lr, "seed": tcfg.seed,
           "world": world, "mode": "ddp" if ddp else "single"}
    start_ep = 0
    if last_path.exists():
        st = torch.load(last_path, map_location="cpu", weights_only=False)
        if st.get("sig") == sig:
            net.load_state_dict(st["model"])
            opt.load_state_dict(st["opt"])
            gen.set_state(st["gen_state"])
            history = st["history"]
            start_ep = st["epoch"]
            if is_main:
                _log(ctx, f"[US train] Resumed from {last_path} at epoch {start_ep}/{tcfg.epochs}")
        elif is_main:
            _log(ctx, f"[US train] Ignoring {last_path}: config mismatch {st.get('sig')} != {sig}")
    # Wrap after loading so DDP broadcasts identical (possibly resumed) weights from rank 0.
    model = DDP(net, device_ids=[device.index]) if ddp else net
    per_rank = tcfg.batch_size // world
    if is_main:
        _log(ctx, f"[US train] global batch {tcfg.batch_size} = {world} rank(s) x {per_rank}/GPU; epochs {start_ep + 1}..{tcfg.epochs}")

    # Drop a trailing global batch smaller than `world` so every rank gets >=1 sample (keeps collectives in lockstep).
    starts = [b for b in range(0, n, tcfg.batch_size) if min(tcfg.batch_size, n - b) >= world]
    nb_per_ep = len(starts)
    total_batches = nb_per_ep * tcfg.epochs
    metrics_path = ckpt_path.with_name("metrics.jsonl")
    log_every = 50

    for ep in range(start_ep, tcfg.epochs):
        model.train()
        perm = all_idx[torch.randperm(n, generator=gen).to(device)]  # identical on every rank
        tot = torch.zeros(2, device=device)  # [sum of per-batch loss, n batches], no per-step host sync
        t_ep = time.time()
        bar = tqdm(starts, desc=f"US train ep {ep + 1}/{tcfg.epochs}", unit="batch", dynamic_ncols=True, disable=not is_main)
        for nb, b in enumerate(bar, start=1):
            ii, x = cache.gather(perm[b : b + tcfg.batch_size][rank::world], d_r, d_c, d_b, regs_np)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x, sa[ii], ss[ii]), y_t[ii])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tot[0] += loss.detach()
            tot[1] += 1
            if nb % log_every == 0 or nb == nb_per_ep:
                red = tot.clone()
                if ddp:
                    dist.all_reduce(red)
                run_mse = float(red[0] / red[1])
                if not np.isfinite(run_mse):
                    raise RuntimeError(f"Non-finite running loss in US train epoch {ep + 1} batch {nb}: {run_mse}")
                if is_main:
                    bar.set_postfix(mse=f"{run_mse:.5f}")
                    if ctx is not None:
                        ctx.update_progress(
                            stage="us_train",
                            completed=ep * nb_per_ep + nb,
                            total=total_batches,
                            extra={"epoch": ep + 1, "epochs": tcfg.epochs, "batch_in_epoch": nb, "batches_per_epoch": nb_per_ep,
                                   "running_train_mse": round(run_mse, 6), "batch_size": tcfg.batch_size,
                                   "world": world, "per_gpu_batch": per_rank, "train_n": n,
                                   "epoch_batches_per_s": round(nb / max(time.time() - t_ep, 1e-6), 2)},
                        )
        ep_mse = run_mse
        ep_s = round(time.time() - t_ep, 1)
        rec = {"epoch": ep + 1, "train_mse": ep_mse, "seconds": ep_s, "batches": nb_per_ep, "world": world}
        history.append(rec)
        if is_main:
            with open(metrics_path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            tmp_last = last_path.with_suffix(".tmp.pt")
            torch.save({"model": net.state_dict(), "opt": opt.state_dict(), "gen_state": gen.get_state(),
                        "epoch": ep + 1, "history": history, "sig": sig}, tmp_last)
            tmp_last.replace(last_path)
            _log(ctx, f"[US train] epoch {ep + 1}/{tcfg.epochs}: mse={ep_mse:.5f} ({ep_s}s); checkpoint -> {last_path}")
        if ddp:
            dist.barrier()

    if is_main:
        payload = {
            "model": {k: v.cpu() for k, v in net.state_dict().items()},
            "mu_a": mu_a,
            "sd_a": sd_a,
            "mu_s": mu_s,
            "sd_s": sd_s,
            "side_dim": side_dim,
            "level": "tile",
            "task": "2way",
            "balance_strategy": "tile_balance",
            "use_rings": True,
            "train_n": n,
            "history": history,
            "train_world": world,
        }
        tmp = ckpt_path.with_suffix(".tmp.pt")
        torch.save(payload, tmp)
        tmp.replace(ckpt_path)
    if ddp:
        dist.barrier()
    return {"train_n": n, "history": history, "ckpt": str(ckpt_path)}


def _eval_india_zero_shot(
    ind_prep_dir: Path,
    ckpt_path: Path,
    tcfg: TrainConfig,
    device_str: str = "cuda:0",
) -> pd.DataFrame:
    """Evaluate US-trained model zero-shot on all 10 India cities + tag GHSL SMOD."""
    device = torch.device(device_str)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ind_cfg = PipelineConfig(
        level="tile",
        task="2way",
        balance_strategy="tile_balance",
        regions=INDIA_REGIONS,
        use_rings=True,
    )
    cols = ["region", "utm_x", "utm_y", "bidx", "tc", "tr", "tn", "bal", *AE_BANDS, *ind_cfg.side_columns]
    parts = [
        pd.read_parquet(
            ind_prep_dir / "checkpoints" / f"{reg}.parquet",
            columns=cols,
            filters=[("bal", "==", True), ("tc", "in", ["res", "nres"])],
        )
        for reg in INDIA_REGIONS
    ]
    df = pd.concat(parts, ignore_index=True).drop(columns=["bal"])
    print(f"[India eval] Loaded {len(df):,} balanced India 2-way tiles", flush=True)

    cache = RasterPatchCache(
        regions=INDIA_REGIONS,
        ae_rasters_dir=PathsConfig().resolved().ae_rasters_dir,
        level="tile",
        device=device,
        bid_dir=None,
        pad_px=tcfg.pad_px,
    )
    d_r, d_c, d_b, regs_np = cache.build_geo_index(df)
    side_ae = df[list(AE_BANDS)].to_numpy(np.float32)
    side_extra = np.nan_to_num(df[list(ind_cfg.side_columns)].to_numpy(np.float32))
    sa = torch.from_numpy((side_ae - ckpt["mu_a"]) / ckpt["sd_a"]).to(device)
    ss = torch.from_numpy((side_extra - ckpt["mu_s"]) / ckpt["sd_s"]).to(device)

    net = FootprintViTFusion(
        side_dim=ckpt["side_dim"],
        emb_dim=tcfg.emb_dim,
        patch_size=tcfg.patch_size,
        depth=tcfg.depth,
        heads=tcfg.heads,
        dropout=tcfg.dropout,
    ).to(device)
    net.load_state_dict({k: v.to(device) for k, v in ckpt["model"].items()})
    net.eval()

    n = len(df)
    idx_all = torch.arange(n, device=device)
    pr = np.zeros(n, dtype=np.float32)
    pn = np.zeros(n, dtype=np.float32)
    with torch.no_grad():
        for b in tqdm(range(0, n, tcfg.eval_batch_size), desc="India zero-shot eval", unit="batch", dynamic_ncols=True):
            ii, x = cache.gather(idx_all[b : b + tcfg.eval_batch_size], d_r, d_c, d_b, regs_np)
            out = net(x, sa[ii], ss[ii]).cpu().numpy()
            ii_np = ii.cpu().numpy()
            pr[ii_np] = out[:, 0]
            pn[ii_np] = out[:, 1]

    preds = df[["region", "utm_x", "utm_y", "tc", "tr", "tn"]].copy()
    preds["pr"] = pr
    preds["pn"] = pn

    # Tag every India tile with GHSL SMOD (urban / semi_urban / rural)
    tagger = SMODTagger()
    smod_code = np.zeros(n, dtype=np.int16)
    smod_l1 = np.empty(n, dtype=object)
    smod_l2 = np.empty(n, dtype=object)
    for reg in INDIA_REGIONS:
        m = (preds["region"] == reg).to_numpy()
        with rasterio.open(PathsConfig().resolved().ae_rasters_dir / f"{reg}.tif") as src:
            crs = str(src.crs)
        c, l1, l2 = tagger.tag_points(preds.loc[m, "utm_x"].to_numpy(), preds.loc[m, "utm_y"].to_numpy(), src_crs=crs)
        smod_code[m] = c
        smod_l1[m] = l1
        smod_l2[m] = l2
    preds["smod_code"] = smod_code
    preds["smod_l1"] = smod_l1
    preds["smod_l2"] = smod_l2
    return preds


def _plot_smod(smod_df: pd.DataFrame, out_png: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    x = np.arange(len(smod_df))
    w = 0.36
    labels = [f"{r['smod_l1']}\n(n={int(r['n']):,})" for _, r in smod_df.iterrows()]

    axes[0].bar(x - w / 2, smod_df["macro_f1_vit"], w, label="US→India ViT (tile_balance)", color="#1f77b4")
    axes[0].bar(x + w / 2, smod_df["macro_f1_ghsl"], w, label="GHSL 2-way", color="#ff7f0e")
    axes[0].set_xticks(x, labels)
    axes[0].set_ylim(0, 1.0)
    axes[0].set_ylabel("Macro-F1 (higher is better)")
    axes[0].set_title("US→India Zero-Shot Macro-F1 by SMOD")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend()

    axes[1].bar(x - w / 2, smod_df["mae_mean_vit"], w, label="US→India ViT (tile_balance)", color="#1f77b4")
    axes[1].bar(x + w / 2, smod_df["mae_mean_ghsl"], w, label="GHSL 2-way", color="#ff7f0e")
    axes[1].set_xticks(x, labels)
    axes[1].set_ylabel("Share MAE (lower is better)")
    axes[1].set_title("US→India Zero-Shot Share MAE by SMOD")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


US_RUNS_BASE = Path("outputs/clean_pipeline/loco_us_to_india_tile_2way_tile_balance")


def _us_cfgs(batch_size: int) -> tuple[Path, PipelineConfig, TrainConfig]:
    us_prep_dir = (PathsConfig().resolved().data_root / "preprocessed" / "preprocess_tile_3way_tile_balance" / "latest").resolve()
    us_cfg = PipelineConfig(
        level="tile",
        task="2way",
        balance_strategy="tile_balance",
        regions=tuple(sorted(US_REGIONS)),
        use_rings=True,
        paths=PathsConfig().resolved(),
    )
    return us_prep_dir, us_cfg, TrainConfig(epochs=3, batch_size=batch_size)


def _ddp_train_main(run_dir: Path, batch_size: int) -> None:
    """Entry point for each torchrun rank: one process per GPU."""
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")
    try:
        us_prep_dir, us_cfg, tcfg = _us_cfgs(batch_size)
        ckpt_path = run_dir / "us_full_model.pt"
        if dist.get_rank() == 0:
            # Separate tagged files (progress_train.json, job_train.log, failures_train.jsonl, DONE_train)
            # so the parent's progress.json is never written by two processes.
            tctx = RunContext(base_dir=run_dir.parent, run_dir=run_dir, tag="train",
                              launch_meta={"world": dist.get_world_size(), "batch_size": batch_size})
            with tctx:
                info = _train_us_full(us_prep_dir, us_cfg, tcfg, ckpt_path, device_str=f"cuda:{local_rank}", ctx=tctx)
                tctx.mark_done({"train_n": info["train_n"], "history": info["history"], "ckpt": info["ckpt"],
                                "world": dist.get_world_size()})
        else:
            _train_us_full(us_prep_dir, us_cfg, tcfg, run_dir / "us_full_model.pt", device_str=f"cuda:{local_rank}")
    finally:
        dist.destroy_process_group()


def _launch_ddp_training(ctx: RunContext, gpus: int, batch_size: int) -> dict[str, Any]:
    """Run US training as `torchrun --nproc_per_node=gpus` in a child process; block until it exits."""
    out = ctx.run_dir / "train_ddp.out"
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={gpus}",
           str(Path(__file__).resolve()), "--ddp-train", "--run-dir", str(ctx.run_dir), "--batch-size", str(batch_size)]
    ctx.log(f"Launching DDP US training: {' '.join(cmd)} (log -> {out})", stage="loco")
    env = {**os.environ, "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "4")}
    with open(out, "a") as fh:
        rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env).returncode
    if rc != 0:
        tail = "".join(out.read_text(errors="replace").splitlines(keepends=True)[-40:])
        raise RuntimeError(f"DDP training failed (exit {rc}); last lines of {out}:\n{tail}")
    ck = torch.load(ctx.run_dir / "us_full_model.pt", map_location="cpu", weights_only=False)
    return {"train_n": int(ck["train_n"]), "history": ck["history"]}


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", type=int, default=torch.cuda.device_count() or 1, help="DDP world size (one rank per GPU)")
    ap.add_argument("--batch-size", type=int, default=256, help="Global batch size, split evenly across DDP ranks")
    ap.add_argument("--prep-workers", type=int, default=0, help="India preprocessing workers (0 = auto-size from free RAM/cores)")
    ap.add_argument("--ind-prep-dir", type=Path, default=None, help="India preprocessing run dir to reuse/resume (per-city checkpoints)")
    ap.add_argument("--resume-dir", type=Path, default=None, help="Reopen an earlier run dir (resumes us_full_last.pt / skips finished training)")
    ap.add_argument("--reuse-ckpt", type=Path, default=None, help="Reuse an already-trained US full model checkpoint")
    ap.add_argument("--ddp-train", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--run-dir", type=Path, default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.ddp_train:
        _ddp_train_main(args.run_dir.resolve(), args.batch_size)
        return

    _, _, tcfg = _us_cfgs(args.batch_size)
    if args.batch_size % args.gpus:
        raise SystemExit(f"--batch-size {args.batch_size} must be divisible by --gpus {args.gpus}")

    ctx = RunContext(
        base_dir=US_RUNS_BASE.resolve(),
        run_dir=args.resume_dir.resolve() if args.resume_dir else None,
        launch_meta={"direction": "USA->IND", "level": "tile", "task": "2way", "balance_strategy": "tile_balance",
                     "gpus": args.gpus, "batch_size": args.batch_size, "mode": "ddp"},
    )
    with ctx:
        if args.prep_workers > 0:
            prep_workers, why = args.prep_workers, "set by --prep-workers"
        else:
            prep_workers, why = _auto_prep_workers(len(INDIA_REGIONS))
        ind_prep_req = args.ind_prep_dir.resolve() if args.ind_prep_dir else (
            Path("outputs/clean_pipeline/preprocess_tile_2way_tile_balance").resolve()
            / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S"))
        ctx.log(f"India preprocessing: {prep_workers} workers ({why}); dir={ind_prep_req}", stage="loco")
        ctx.update_progress(stage="stage1", completed=0, total=None,
                            extra={"prep_workers": prep_workers, "ind_prep_dir": str(ind_prep_req), "gpus": args.gpus})

        ckpt_path = args.reuse_ckpt.resolve() if args.reuse_ckpt else (ctx.run_dir / "us_full_model.pt")
        with ThreadPoolExecutor(max_workers=1) as pool:
            ind_fut = pool.submit(_preprocess_india, ind_prep_req, prep_workers)
            if ckpt_path.exists():
                ctx.log(f"Using existing trained US model -> {ckpt_path}", stage="loco")
                train_info = {"train_n": int(torch.load(ckpt_path, map_location="cpu", weights_only=False)["train_n"])}
            else:
                train_info = _launch_ddp_training(ctx, args.gpus, args.batch_size)
            ctx.log(f"US full training done ({train_info['train_n']:,} tiles). Waiting for India preprocessing...", stage="loco")
            ctx.update_progress(stage="wait_india_prep", completed=0, total=None,
                                extra={"ind_prep_dir": str(ind_prep_req), "train_n": train_info["train_n"]})
            ind_prep_dir = ind_fut.result()
        ctx.log(f"India preprocessing complete -> {ind_prep_dir}", stage="loco")

        # Stage 2: Zero-shot India ViT evaluation + SMOD tagging
        ctx.update_progress(stage="india_eval", completed=0, total=None, extra={"ind_prep_dir": str(ind_prep_dir)})
        preds = _eval_india_zero_shot(ind_prep_dir, ckpt_path, tcfg, device_str="cuda:0")
        preds_path = ctx.run_dir / "india_oof_preds.parquet"
        preds.to_parquet(preds_path, index=False)

        # Stage 3: GHSL 2-way baseline on the exact same India tiles
        ctx.update_progress(stage="ghsl_baseline", completed=0, total=None, extra={"india_eval_n": len(preds)})
        ind_paths = PathsConfig(
            outputs_dir=Path("outputs/clean_pipeline").resolve(),
        ).resolved()
        ind_ghsl_cfg = PipelineConfig(level="tile", task="2way", balance_strategy="tile_balance", regions=INDIA_REGIONS, paths=ind_paths)
        ghsl_dir = GHSLPipeline(ind_ghsl_cfg).evaluate_preprocessed(ind_prep_dir)
        ghsl_preds = pd.read_parquet(ghsl_dir / "preds.parquet")
        # Attach SMOD to GHSL preds via exact merge on (region, utm_x, utm_y)
        ghsl_preds = ghsl_preds.merge(
            preds[["region", "utm_x", "utm_y", "smod_code", "smod_l1", "smod_l2"]],
            on=["region", "utm_x", "utm_y"],
            how="left",
        )

        # Stage 4: Score overall, per-city, and per-SMOD (urban / semi_urban / rural)
        ev = Evaluator(task="2way")
        vit_overall, vit_by_city = ev.score_frame(preds)
        ghsl_overall, ghsl_by_city = ev.score_frame(ghsl_preds)

        city_cmp = vit_by_city[["region", "n", "acc", "macro_f1", "mae_mean"]].merge(
            ghsl_by_city[["region", "acc", "macro_f1", "mae_mean"]],
            on="region",
            suffixes=("_vit", "_ghsl"),
        )
        city_cmp.to_csv(ctx.run_dir / "india_by_city.csv", index=False)

        smod_rows = []
        for grp in ["urban", "semi_urban", "rural"]:
            sv = preds[preds["smod_l1"] == grp]
            sg = ghsl_preds[ghsl_preds["smod_l1"] == grp]
            if len(sv) == 0:
                continue
            mv = ev.score_arrays(sv["tc"].to_numpy(), sv["tr"].to_numpy(), sv["tn"].to_numpy(), sv["pr"].to_numpy(), sv["pn"].to_numpy())
            mg = ev.score_arrays(sg["tc"].to_numpy(), sg["tr"].to_numpy(), sg["tn"].to_numpy(), sg["pr"].to_numpy(), sg["pn"].to_numpy())
            smod_rows.append({
                "smod_l1": grp,
                "n": mv["n"],
                "pct_of_india": round(100.0 * mv["n"] / len(preds), 1),
                "acc_vit": mv["acc"],
                "macro_f1_vit": mv["macro_f1"],
                "mae_mean_vit": mv["mae_mean"],
                "res_recall_vit": mv["res_recall"],
                "nres_recall_vit": mv["nres_recall"],
                "acc_ghsl": mg["acc"],
                "macro_f1_ghsl": mg["macro_f1"],
                "mae_mean_ghsl": mg["mae_mean"],
            })
        smod_df = pd.DataFrame(smod_rows)
        smod_df.to_csv(ctx.run_dir / "india_by_smod.csv", index=False)
        plot_path = ctx.run_dir / "us_to_india_smod_comparison.png"
        _plot_smod(smod_df, plot_path)

        ctx.mark_done({
            "direction": "USA->IND",
            "us_train_n": train_info["train_n"],
            "india_eval_n": len(preds),
            "india_prep_dir": str(ind_prep_dir),
            "ghsl_run_dir": str(ghsl_dir),
            "vit_overall": vit_overall,
            "ghsl_overall": ghsl_overall,
            "by_smod": smod_rows,
            "plot": str(plot_path),
        })
        print("\n=== OVERALL ZERO-SHOT US -> INDIA (tile_balance, 2-way) ===", flush=True)
        print(f"ViT : acc={vit_overall['acc']:.4f} F1={vit_overall['macro_f1']:.4f} MAE={vit_overall['mae_mean']:.4f} (n={vit_overall['n']:,})")
        print(f"GHSL: acc={ghsl_overall['acc']:.4f} F1={ghsl_overall['macro_f1']:.4f} MAE={ghsl_overall['mae_mean']:.4f} (n={ghsl_overall['n']:,})")
        print("\n=== GROUPED BY GHSL SMOD (urban / semi_urban / rural) ===", flush=True)
        print(smod_df.to_string(index=False))
        print("\n=== BY CITY ===", flush=True)
        print(city_cmp.to_string(index=False))


if __name__ == "__main__":
    main()
