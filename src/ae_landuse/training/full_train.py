"""Train FootprintViTFusion (tile or footprint level, 2-way) on ALL source regions, with optional early stopping on a
frozen target-domain validation split (see ae_landuse.eval.target_cohort).

Run one process per GPU under torchrun (`ae-landuse train-full ...` launches it). Design:
  * Rank 0 builds one-time caches in pipeline_data (normalised source arrays + pre-decoded int8 AE cubes);
    every rank memory-maps them, then holds its own GPU patch cache.
  * Every rank draws the identical global permutation; rank r trains on global_batch[r::world]; DDP
    all-reduces gradients, so the effective batch is `batch_size` across ranks.
  * Validation: target val regions are split across ranks (greedy by tile count); each rank scores its
    regions and the additive sums (n, abs errors, 2x2 confusion) are all-reduced, so every rank sees the
    same metrics and takes the same early-stopping decision.
  * Selection metric defaults to `selection_score = macro_F1 - soft_MAE` (both headline metrics).
  * Rank 0 writes: progress_train.json, metrics.jsonl, checkpoints/last.pt (resumable: model, optimiser,
    RNG, epoch, history, early-stopping state), best_model.pt (best val epoch) and model.pt (final pick).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

from ae_landuse.config import AE_BANDS, US_REGIONS, PipelineConfig, TrainConfig
from ae_landuse.embeddings import DEFAULT_EMBEDDING, check_same, marker_embedding
from ae_landuse.eval import scoring
from ae_landuse.embeddings.layers import PatchLayout
from ae_landuse.eval.predict import AE_MODES, TilePredictor, ae_passthrough, build_net, raster_layer_dirs
from ae_landuse.run_context import RunContext, atomic_write_json, utc_now
from ae_landuse.training.dataset import RasterPatchCache, write_raw_npy_cache
from ae_landuse.training.early_stopping import EarlyStopping
from ae_landuse.training.inputs import Augmenter, AugmentSpec, InputSpec, PatchDecoder


@dataclass(frozen=True)
class EarlyStopConfig:
    metric: str = "selection_score"  # any key of scoring.metrics_from_sums
    mode: str = "max"
    patience: int = 3
    min_delta: float = 1e-3
    min_epochs: int = 2  # never stop before this many epochs


@dataclass(frozen=True)
class FullTrainSpec:
    source_prep_dir: Path
    source_cfg: PipelineConfig
    tcfg: TrainConfig  # tcfg.epochs = max epochs when early stopping is on
    run_dir: Path
    val_features_dir: Path | None = None  # target_features dir (rows carry split == "val")
    val_regions: tuple[str, ...] = ()
    val_cohort_digest: str = ""
    early_stop: EarlyStopConfig | None = field(default_factory=EarlyStopConfig)
    ae_mode: str = "centre"  # AE passthrough to the head: centre pixel or masked mean over the patch (see predict)
    s2_prep_dir: Path | None = None  # tile-level prep run supplying S2 columns when cfg.s2_level != cfg.level
    val_tile_features_dir: Path | None = None  # tile-level target features (same cohort) for the same purpose
    loss: str = "mse"  # "mse" or "l1" (absolute error: matches the soft-MAE headline; commits instead of hedging)
    inputs: InputSpec = InputSpec()  # patch preprocessing (saved with the model; see training.inputs)
    augment: AugmentSpec = AugmentSpec()  # training-time augmentation of the source tiles


# --------------------------------------------------------------------------- caches
def train_cache_dir(prep_dir: Path, cfg: PipelineConfig) -> Path:
    tag = f"train_cache_{cfg.level}_{cfg.task}_{cfg.balance_strategy}_{'rings' if cfg.use_rings else 'norings'}"
    if cfg.s2_level and cfg.s2_level != cfg.level:
        tag += f"_s2{cfg.s2_level}"
    if not cfg.use_s2:
        tag += "_nos2"
    # a source-region subset (e.g. a leave-one-region-out fold) gets its own cache: never reuse arrays (or
    # normalisation stats) that include a held-out region
    if tuple(sorted(cfg.regions)) != tuple(sorted(US_REGIONS)):
        tag += "_src" + hashlib.sha256(",".join(sorted(cfg.regions)).encode()).hexdigest()[:10]
    return Path(prep_dir).resolve() / tag


def build_train_cache(prep_dir: Path, cfg: PipelineConfig, s2_prep_dir: Path | None = None) -> Path:
    """Normalised source training arrays, written once next to the preprocessing checkpoints (reused if DONE)."""
    out = train_cache_dir(prep_dir, cfg)
    if (out / "DONE").exists():
        return out
    tmp = out.with_name(out.name + f".tmp{os.getpid()}")
    tmp.mkdir(parents=True, exist_ok=True)
    fp = cfg.level == "footprint"
    cols = ["region", "utm_x", "utm_y", "tc", "tr", "tn", "bal", *(["bidx"] if fp else []), *AE_BANDS, *cfg.side_columns]
    import pyarrow.parquet as pq

    filt = [("bal", "==", True), ("tc", "in", ["res", "nres"])]
    keys = ["region", "utm_x", "utm_y"]
    parts = []
    for reg in cfg.regions:
        src = Path(prep_dir) / "checkpoints" / f"{reg}.parquet"
        have = set(pq.read_schema(src).names)
        missing = [c for c in cols if c not in have]
        d = pd.read_parquet(src, columns=[c for c in cols if c in have], filters=filt)
        if missing:
            # e.g. footprint masks + tile-level S2: join the S2 columns from a tile-level preprocessing run (same tiles)
            if s2_prep_dir is None:
                raise ValueError(f"{reg}: columns {missing[:3]}... not in {prep_dir}; pass s2_prep_dir")
            t = pd.read_parquet(Path(s2_prep_dir) / "checkpoints" / f"{reg}.parquet", columns=[*keys, *missing], filters=filt)
            d = d.merge(t, on=keys, how="left", validate="one_to_one", indicator=True)
            if (d["_merge"] != "both").any():
                raise RuntimeError(f"{reg}: {int((d['_merge'] != 'both').sum())} tiles missing from {s2_prep_dir}")
            d = d.drop(columns="_merge")[cols]
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    side_ae = df[list(AE_BANDS)].to_numpy(np.float32)
    side_extra = np.nan_to_num(df[list(cfg.side_columns)].to_numpy(np.float32))
    mu_a, sd_a = side_ae.mean(0), side_ae.std(0) + 1e-6
    mu_s, sd_s = side_extra.mean(0), side_extra.std(0) + 1e-6
    regions = list(cfg.regions)
    code = pd.Categorical(df["region"], categories=regions).codes.astype(np.int8)
    assert (code >= 0).all()
    for k, v in {
        "region_code": code, "utm_x": df["utm_x"].to_numpy(np.float64), "utm_y": df["utm_y"].to_numpy(np.float64),
        "sa": ((side_ae - mu_a) / sd_a).astype(np.float32), "ss": ((side_extra - mu_s) / sd_s).astype(np.float32),
        "targets": df[["tr", "tn"]].to_numpy(np.float32), "mu_a": mu_a, "sd_a": sd_a, "mu_s": mu_s, "sd_s": sd_s,
        **({"bidx": df["bidx"].to_numpy(np.int64)} if fp else {}),
    }.items():
        np.save(tmp / f"{k}.npy", v)
    (tmp / "meta.json").write_text(json.dumps({"n": len(df), "regions": regions, "level": cfg.level,
                                               "s2_level": cfg.s2_level or cfg.level,
                                               "s2_source": str(s2_prep_dir) if s2_prep_dir else None, "side_dim": int(side_extra.shape[1]),
                                               "side_columns": list(cfg.side_columns), "source": str(Path(prep_dir).resolve())}))
    (tmp / "DONE").write_text(utc_now())
    if out.exists():  # stale partial dir without DONE
        shutil.rmtree(out)
    tmp.rename(out)
    return out


def raw_npy_dir(cfg: PipelineConfig) -> Path | None:
    """Decoded int8 cubes (base layer) for fast DDP loading; AE_LANDUSE_NPY_CACHE=0 reads the GeoTIFFs instead (same
    values, slower start, no extra disk). Extra layers use their own dirs (embeddings.layers.Layer.npy_dir)."""
    if os.environ.get("AE_LANDUSE_NPY_CACHE", "1") == "0":
        return None
    return cfg.paths.ae_rasters_dir.parent / "npy_cache"


def assign_regions(sizes: dict[str, int], world: int) -> dict[int, list[str]]:
    """Greedy balance of regions over ranks by tile count (largest first)."""
    load = [0] * world
    out: dict[int, list[str]] = {r: [] for r in range(world)}
    for reg, n in sorted(sizes.items(), key=lambda kv: (-kv[1], kv[0])):
        r = int(np.argmin(load))
        out[r].append(reg)
        load[r] += n
    return out


def _atomic_save(obj: Any, dst: Path) -> None:
    tmp = dst.with_suffix(".tmp.pt")
    torch.save(obj, tmp)
    tmp.replace(dst)


# --------------------------------------------------------------------------- training
def train_full(spec: FullTrainSpec, device: torch.device, ctx: RunContext | None = None) -> dict[str, Any]:
    ddp = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if ddp else 0
    world = dist.get_world_size() if ddp else 1
    is_main = rank == 0
    ctx = ctx if is_main else None
    tcfg, cfg = spec.tcfg, spec.source_cfg
    run_dir = Path(spec.run_dir)
    ck_dir = run_dir / "checkpoints"

    def log(msg: str) -> None:
        if ctx is not None:
            ctx.log(msg, stage="train")
        elif is_main:
            print(msg, flush=True)

    # ---- caches (rank 0 builds, all ranks map)
    check_same(f"source preprocessing run {spec.source_prep_dir}", marker_embedding(spec.source_prep_dir), cfg.paths.embedding)
    npy_dir = raw_npy_dir(cfg)
    train_layout = PatchLayout.for_input(cfg.paths, spec.inputs.bands, spec.augment.years)  # base year first
    val_layout = PatchLayout.for_input(cfg.paths, spec.inputs.bands)  # validation: base year only
    if is_main:
        ck_dir.mkdir(parents=True, exist_ok=True)
        t_c = time.time()
        cache_dir = build_train_cache(spec.source_prep_dir, cfg, spec.s2_prep_dir)
        from ae_landuse.eval import chip_source

        # chipped val regions (e.g. Africa) have no AE GeoTIFF: their patches come from ChipPatchCache instead
        raster_val = tuple(r for r in spec.val_regions if not chip_source.is_chipped(cfg.paths, r))
        if npy_dir is not None:
            for y, blocks in enumerate(train_layout.layers()):
                for lay in blocks:
                    write_raw_npy_cache(cfg.regions + (raster_val if y == 0 else ()), lay.rasters_dir(cfg.paths),
                                        lay.npy_dir(cfg.paths))
        log(f"Caches ready ({cache_dir}, raw npy for {len(cfg.regions) + len(raster_val)} raster regions, layout "
            f"{train_layout}) in {time.time() - t_c:.1f}s")
    if ddp:
        dist.barrier()
    cache_dir = train_cache_dir(spec.source_prep_dir, cfg)
    meta = json.loads((cache_dir / "meta.json").read_text())
    fp = cfg.level == "footprint"
    keys = ("region_code", "utm_x", "utm_y", "sa", "ss", "targets") + (("bidx",) if fp else ())
    arr = {k: np.load(cache_dir / f"{k}.npy", mmap_mode="r") for k in keys}
    norm = {k: np.load(cache_dir / f"{k}.npy") for k in ("mu_a", "sd_a", "mu_s", "sd_s")}
    n = int(meta["n"])
    side_dim = int(meta["side_dim"])
    geo = pd.DataFrame({"region": np.asarray(meta["regions"], dtype=object)[arr["region_code"]],
                        "utm_x": arr["utm_x"], "utm_y": arr["utm_y"]})
    if fp:
        geo["bidx"] = np.asarray(arr["bidx"])
    # footprint level: the patch mask is the tile's own building (bid rasters saved by preprocess --level footprint)
    cache = RasterPatchCache(regions=cfg.regions, ae_rasters_dir=cfg.paths.ae_rasters_dir, level=cfg.level, device=device,
                             bid_dir=Path(spec.source_prep_dir) / "checkpoints" if fp else None, pad_px=tcfg.pad_px,
                             layer_dirs=raster_layer_dirs(cfg.paths, train_layout, npy_dir is not None),
                             decoder=PatchDecoder(spec.inputs))
    d_r, d_c, d_b, regs_np = cache.build_geo_index(geo)
    sa = torch.from_numpy(np.ascontiguousarray(arr["sa"])).to(device)
    ss = torch.from_numpy(np.ascontiguousarray(arr["ss"])).to(device)
    y_t = torch.from_numpy(np.ascontiguousarray(arr["targets"])).to(device)
    del geo, arr
    if spec.ae_mode not in AE_MODES:
        raise ValueError(f"unknown ae_mode {spec.ae_mode}")
    ae_stats = None
    ae_stats_np: dict[str, np.ndarray] = {}
    if spec.ae_mode != "centre":
        # Normaliser for the masked-mean AE passthrough: fixed seeded sample of training tiles, identical on all ranks.
        samp = np.sort(np.random.default_rng(0).choice(n, size=min(n, 65536), replace=False))
        samp_t = torch.from_numpy(samp).to(device)
        parts = []
        with torch.no_grad():
            for b in range(0, len(samp_t), 4096):
                _, xb = cache.gather(samp_t[b : b + 4096], d_r, d_c, d_b, regs_np)
                ones = (torch.zeros(64, device=device), torch.ones(64, device=device))
                parts.append(ae_passthrough(xb, None, spec.ae_mode, ones))
        mm = torch.cat(parts)
        ae_stats = (mm.mean(0), mm.std(0) + 1e-6)
        ae_stats_np = {"mu_m": ae_stats[0].cpu().numpy(), "sd_m": ae_stats[1].cpu().numpy()}
    log(f"Source: {n:,} balanced 2-way tiles ({cfg.level} level) from {len(cfg.regions)} regions; DDP world={world}")

    # ---- validation shard for this rank
    val_regions = tuple(spec.val_regions)
    use_val = spec.val_features_dir is not None and len(val_regions) > 0
    predictor: TilePredictor | None = None
    my_val: list[str] = []
    if use_val:
        sizes_path = Path(spec.val_features_dir) / "_val_sizes.json"
        if is_main:
            sizes = {r: len(pd.read_parquet(Path(spec.val_features_dir) / f"{r}.parquet", columns=["split"],
                                            filters=[("split", "==", "val")])) for r in val_regions}
            atomic_write_json(sizes_path, sizes)
        if ddp:
            dist.barrier()
        sizes = json.loads(sizes_path.read_text())
        my_val = assign_regions(sizes, world)[rank]
        if my_val:
            cols = ["region", "utm_x", "utm_y", "tc", "tr", "tn", *(["bidx"] if fp else []), *AE_BANDS, *cfg.side_columns]
            from ae_landuse.eval.target_features import read_region

            tdir = spec.val_tile_features_dir or spec.val_features_dir
            vdf = pd.concat([read_region(Path(spec.val_features_dir), Path(tdir), r, cols, split="val") for r in my_val],
                            ignore_index=True)
            predictor = TilePredictor(vdf, cfg.side_columns, norm, cfg.paths.ae_rasters_dir, device,
                                      pad_px=tcfg.pad_px, raw_npy_dir=npy_dir, level=cfg.level,
                                      bid_dir=Path(spec.val_features_dir) if fp else None, ae_mode=spec.ae_mode,
                                      ae_stats=(ae_stats_np["mu_m"], ae_stats_np["sd_m"]) if ae_stats_np else None,
                                      input_spec=spec.inputs)
            val_region_of_row = torch.from_numpy(
                pd.Categorical(vdf["region"], categories=list(val_regions)).codes.astype(np.int64)).to(device)
            del vdf
        log(f"Validation: {sum(sizes.values()):,} target val tiles over {len(val_regions)} regions; "
            f"rank0 holds {my_val}")

    def validate(net: nn.Module) -> dict[str, Any]:
        sums = torch.zeros((len(val_regions), scoring.N_SUMS), dtype=torch.float64, device=device)
        if predictor is not None:
            pr, pn = predictor.predict(net, tcfg.eval_batch_size)
            for j in torch.unique(val_region_of_row).tolist():
                m = val_region_of_row == j
                sums[j] = scoring.sums_2way_torch(predictor.is_res[m], predictor.tr[m], predictor.tn[m], pr[m], pn[m])
        if ddp:
            dist.all_reduce(sums)
        s = sums.cpu().numpy()
        out = scoring.metrics_from_sums(s.sum(0))
        out["by_region"] = {r: scoring.metrics_from_sums(s[j]) for j, r in enumerate(val_regions)}
        return out

    # ---- model / optimiser / resume
    torch.manual_seed(tcfg.seed)
    np.random.seed(tcfg.seed)
    net = build_net(side_dim, tcfg, device, in_bands=val_layout.bands)
    opt = torch.optim.AdamW(net.parameters(), lr=tcfg.lr, weight_decay=tcfg.weight_decay)
    aug = Augmenter(spec.augment, device, seed=tcfg.seed * 1000 + rank)  # per-rank draws
    if spec.loss not in ("mse", "l1"):
        raise ValueError("loss must be mse or l1")
    loss_fn = nn.L1Loss() if spec.loss == "l1" else nn.MSELoss()
    gen = torch.Generator(device="cpu").manual_seed(tcfg.seed)
    es_cfg = spec.early_stop if use_val else None
    es = EarlyStopping(metric=es_cfg.metric, mode=es_cfg.mode, patience=es_cfg.patience, min_delta=es_cfg.min_delta) if es_cfg else None
    history: list[dict[str, Any]] = []
    sig = {"n": n, "level": cfg.level, "s2_level": cfg.s2_level or cfg.level, "use_rings": cfg.use_rings, "ae_mode": spec.ae_mode, "batch_size": tcfg.batch_size, "max_epochs": tcfg.epochs, "lr": tcfg.lr, "seed": tcfg.seed, "world": world,
           "val_regions": list(val_regions), "val_digest": spec.val_cohort_digest,
           "early_stop": asdict(es_cfg) if es_cfg else None, **({"loss": spec.loss} if spec.loss != "mse" else {}),
           **({"embedding": cfg.paths.embedding} if cfg.paths.embedding != DEFAULT_EMBEDDING else {}),  # AE: unchanged sig
           **({"use_s2": False} if not cfg.use_s2 else {}),
           **({"input": asdict(spec.inputs)} if not spec.inputs.is_default() else {}),
           **({"augment": spec.augment.to_dict()} if not spec.augment.is_default() else {})}
    last_path = ck_dir / "last.pt"
    start_ep = 0
    if last_path.exists():
        st = torch.load(last_path, map_location="cpu", weights_only=False)
        if st.get("sig") == sig:
            net.load_state_dict(st["model"])
            opt.load_state_dict(st["opt"])
            gen.set_state(st["gen_state"])
            if st.get("aug_states"):
                aug.gen.set_state(st["aug_states"][rank])
            history, start_ep = st["history"], st["epoch"]
            if es is not None and st.get("early_stop"):
                es = EarlyStopping.from_state(st["early_stop"])
            log(f"Resumed from {last_path} at epoch {start_ep}")
        else:
            log(f"Ignoring {last_path}: config mismatch")
    model = DDP(net, device_ids=[device.index]) if ddp else net  # broadcasts rank-0 weights

    def payload(epoch: int, val: dict[str, Any] | None) -> dict[str, Any]:
        return {"model": {k: v.detach().cpu() for k, v in net.state_dict().items()}, **norm, **ae_stats_np,
                "ae_mode": spec.ae_mode, "s2_level": cfg.s2_level or cfg.level, "side_dim": side_dim,
                "level": cfg.level, "task": cfg.task, "balance_strategy": cfg.balance_strategy, "use_rings": cfg.use_rings,
                "train_n": n, "train_regions": list(cfg.regions), "epoch": epoch, "val": val, "history": history,
                "train_world": world, "tcfg": asdict(tcfg), "loss": spec.loss, "embedding": cfg.paths.embedding,
                "use_s2": cfg.use_s2, "input": asdict(spec.inputs), "augment": spec.augment.to_dict()}

    per_rank = tcfg.batch_size // world
    starts = [b for b in range(0, n, tcfg.batch_size) if min(tcfg.batch_size, n - b) >= world]
    nb_per_ep = len(starts)
    all_idx = torch.arange(n, device=device)
    metrics_path = run_dir / "metrics.jsonl"
    log(f"global batch {tcfg.batch_size} = {world} x {per_rank}; max epochs {tcfg.epochs}; "
        f"early stopping: {asdict(es_cfg) if es_cfg else 'off'}; input {spec.inputs}; augment {spec.augment}; "
        f"S2 features {'on' if cfg.use_s2 else 'off'}")
    t_start = time.time()
    if es is not None and es.stopped:
        log("Early stopping already triggered in the resumed state")
    ep = start_ep
    while ep < tcfg.epochs and not (es is not None and es.stopped):
        model.train()
        perm = all_idx[torch.randperm(n, generator=gen).to(device)]
        tot = torch.zeros(2, device=device)
        t_ep = time.time()
        for nb, b in enumerate(starts, start=1):
            bidx = perm[b : b + tcfg.batch_size][rank::world]
            ii, x = cache.gather(bidx, d_r, d_c, d_b, regs_np, jitter=aug.jitter(len(bidx)))
            x, side = aug(x, ss[ii])
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x, ae_passthrough(x, sa[ii], spec.ae_mode, ae_stats), side), y_t[ii])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tot[0] += loss.detach()
            tot[1] += 1
            if nb % 50 == 0 or nb == nb_per_ep:
                red = tot.clone()
                if ddp:
                    dist.all_reduce(red)
                run_mse = float(red[0] / red[1])
                if not np.isfinite(run_mse):
                    raise RuntimeError(f"Non-finite running loss at epoch {ep + 1} batch {nb}: {run_mse}")
                if ctx is not None and (nb % 500 == 0 or nb == nb_per_ep):
                    done_b = (ep - start_ep) * nb_per_ep + nb
                    rate = done_b / max(time.time() - t_start, 1e-6)
                    ctx.update_progress(stage="train", completed=ep * nb_per_ep + nb, total=tcfg.epochs * nb_per_ep, extra={
                        "epoch": ep + 1, "max_epochs": tcfg.epochs, "batch_in_epoch": nb, "batches_per_epoch": nb_per_ep,
                        f"running_train_{spec.loss}": round(run_mse, 6), "batches_per_s": round(rate, 2),
                        "epoch_eta_s": round((nb_per_ep - nb) / max(nb / max(time.time() - t_ep, 1e-6), 1e-6), 1),
                        "best_epoch": es.best_epoch if es else None, "best_val": es.best if es else None,
                        "bad_epochs": es.bad_epochs if es else None, "world": world, "batch_size": tcfg.batch_size})
        train_s = time.time() - t_ep
        rec: dict[str, Any] = {"epoch": ep + 1, f"train_{spec.loss}": round(run_mse, 6), "train_seconds": round(train_s, 1),
                               "batches": nb_per_ep, "world": world}
        is_best = False
        if use_val:
            t_v = time.time()
            val = validate(net)
            rec["val"] = {k: v for k, v in val.items() if k != "by_region"}
            rec["val_by_region"] = val["by_region"]
            rec["val_seconds"] = round(time.time() - t_v, 1)
            is_best = es.step(val[es.metric], ep + 1) if es else False
            if es is not None and ep + 1 < (es_cfg.min_epochs if es_cfg else 0):
                es.stopped = False
            rec.update({"is_best": is_best, "bad_epochs": es.bad_epochs if es else None, "stop": bool(es and es.stopped)})
        history.append(rec)
        aug_states: list[Any] = [None] * world  # every rank's augmentation RNG, so a resume replays the same draws
        if ddp:
            dist.all_gather_object(aug_states, aug.gen.get_state())
        else:
            aug_states = [aug.gen.get_state()]
        if is_main:
            with open(metrics_path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            if is_best:
                _atomic_save(payload(ep + 1, rec.get("val")), run_dir / "best_model.pt")
            _atomic_save({"model": net.state_dict(), "opt": opt.state_dict(), "gen_state": gen.get_state(), "epoch": ep + 1,
                          "history": history, "sig": sig, "early_stop": es.state_dict() if es else None,
                          "aug_states": aug_states}, last_path)
            v = rec.get("val", {})
            log(f"epoch {ep + 1}/{tcfg.epochs}: train_{spec.loss}={run_mse:.5f} ({train_s:.0f}s)"
                + (f" | val soft_MAE={v['soft_mae']:.4f} F1={v['macro_f1']:.4f} sel={v['selection_score']:.4f}"
                   f" ({rec['val_seconds']}s){' *best*' if is_best else ''} bad={es.bad_epochs}/{es.patience}" if v else ""))
        if ddp:
            dist.barrier()
        ep += 1

    stopped_early = bool(es and es.stopped)
    if is_main:
        final = run_dir / "model.pt"
        if use_val and (run_dir / "best_model.pt").exists():
            shutil.copyfile(run_dir / "best_model.pt", final.with_suffix(".tmp.pt"))
            final.with_suffix(".tmp.pt").replace(final)
        else:
            _atomic_save(payload(ep, None), final)
        log(f"Training finished at epoch {ep} ({'early stop' if stopped_early else 'max epochs'}); "
            f"model.pt = {'best val epoch ' + str(es.best_epoch) if es else 'last epoch'}")
    if ddp:
        dist.barrier()
    return {"train_n": n, "epochs_run": ep, "stopped_early": stopped_early,
            "best_epoch": es.best_epoch if es else ep, "best_val": es.best if es else None,
            "metric": es.metric if es else None, "history": history}
