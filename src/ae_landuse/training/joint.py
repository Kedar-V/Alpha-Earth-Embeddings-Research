"""Joint training on the labelled cohort tiles of several cohorts (e.g. USA + India + Africa), with city-level k-fold
cross-validation: each fold trains one FootprintViTFusion from scratch on every tile (all splits) of the in-fold
regions, early-stops on the VAL split of its held-out regions, and is scored (target-eval) on their TEST split.

Design (DDP, one process per GPU, launched by `ae-landuse train-joint`):
  * Training regions are sharded across ranks by tile count (each rank holds only its regions' patches on its GPU;
    37 cities do not fit on one GPU). Every step each rank takes the next slice of its own permutation, so the global
    batch (~batch_size) draws every training tile exactly once per epoch, i.e. natural tile counts across cities.
  * Optional economic stratification (`strata`, see training.strata): every training tile gets a sampling weight
    from its GDP-per-capita band and within-city RWI fifth (temperature `strata_tau`, capped at `strata_cap` x mean).
    An epoch then draws the same number of tiles (n_total) WITH replacement: each rank draws its share
    n_total * (its weight sum / total weight sum) from its own tiles by weight, so the global draw follows the weights
    exactly while ranks keep only their own regions.
    The loss is scaled so DDP's gradient average equals the mean loss over the global batch (as in finetune).
  * Side-feature normalisation (mu/sd of the AE centre bands and side columns) is computed over the training tiles
    of the fold (all-reduced sums), never touching a held-out region; it is saved with the model like train-full's.
  * Held-out VAL tiles are sharded the same way; the additive scoring sums are all-reduced so every rank takes the
    same early-stopping decision (selection_score = macro_F1 - soft_MAE by default).
  * Rank 0 writes metrics.jsonl, checkpoints/last.pt (resumable), best_model.pt and model.pt (= best val epoch), with
    the same payload keys as train-full, so target-eval / finetune load it unchanged.
"""
from __future__ import annotations

import json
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

from ae_landuse.config import AE_BANDS, PathsConfig, TrainConfig
from ae_landuse.eval import scoring, target_cohort, target_features
from ae_landuse.eval.predict import TilePredictor, ae_passthrough, build_net
from ae_landuse.run_context import RunContext, atomic_write_json
from ae_landuse.training.early_stopping import EarlyStopping
from ae_landuse.training.finetune import global_batch_sizes, step_bounds
from ae_landuse.training.full_train import EarlyStopConfig, _atomic_save, assign_regions, raw_npy_dir
from ae_landuse.training.inputs import InputSpec


# --------------------------------------------------------------------------- folds
def region_sizes(cohort_dirs: tuple[Path, ...]) -> dict[str, dict[str, int]]:
    """{cohort name: {region: n tiles}} over every cohort tile (all splits)."""
    out = {}
    for cd in cohort_dirs:
        c = target_cohort.load(Path(cd))
        out[Path(cd).name] = c.groupby("region").size().astype(int).to_dict()
    return out


def make_folds(sizes: dict[str, dict[str, int]], k: int) -> list[list[str]]:
    """k city-level folds balanced by cohort: each cohort's regions are spread so every fold gets floor/ceil of its
    share (largest region first, to the fold with the fewest of that cohort, then the fewest tiles). Deterministic."""
    folds: list[list[str]] = [[] for _ in range(k)]
    tiles = [0] * k
    for cohort in sorted(sizes, key=lambda c: -sum(sizes[c].values())):
        count = [0] * k
        for reg, n in sorted(sizes[cohort].items(), key=lambda kv: (-kv[1], kv[0])):
            j = min(range(k), key=lambda f: (count[f], tiles[f], f))
            folds[j].append(reg)
            count[j] += 1
            tiles[j] += n
    return [sorted(f) for f in folds]


# --------------------------------------------------------------------------- rank-local data
class ShardSet:
    """Rank-local tiles of several regions (raster and chipped mixed) behind one index: GPU patch caches,
    normalised side features and labels. Wraps one TilePredictor per input kind (raster / chips)."""

    def __init__(self, df: pd.DataFrame, side_columns: tuple[str, ...], norm: dict[str, np.ndarray], paths: PathsConfig,
                 device: torch.device, tcfg: TrainConfig, inputs: InputSpec, npy_dir: Path | None) -> None:
        from ae_landuse.eval import chip_source

        self.device = device
        self.n = len(df)
        self.parts: list[tuple[TilePredictor, int]] = []
        chipped = df["region"].map({r: chip_source.is_chipped(paths, r) for r in df["region"].unique()}).to_numpy(bool)  # once per region (2 stats each)
        frames, off = [], 0
        for kind in (False, True):
            d = df[chipped == kind].reset_index(drop=True)
            if d.empty:
                continue
            p = TilePredictor(d, side_columns, norm, paths.ae_rasters_dir, device, pad_px=tcfg.pad_px,
                              raw_npy_dir=npy_dir if not kind else None, input_spec=inputs)
            self.parts.append((p, off))
            frames.append(d[["region"]])
            off += p.n
        self.regions = pd.concat(frames, ignore_index=True)["region"].to_numpy() if frames else np.array([], dtype=object)
        cat = lambda name: (torch.cat([getattr(p, name) for p, _ in self.parts]) if self.parts  # noqa: E731
                            else torch.empty(0, device=device))
        self.sa, self.ss = cat("sa"), cat("ss")
        self.tr, self.tn, self.is_res = cat("tr"), cat("tn"), cat("is_res")
        for p, _ in self.parts:  # the concatenated copies above are the ones used
            p.sa = p.ss = p.tr = p.tn = p.is_res = None

    def gather(self, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(sorted idx, (B, C + 1, 16, 16) patches) for rank-local indices."""
        out_i, out_x = [], []
        for p, off in self.parts:
            m = (idx >= off) & (idx < off + p.n)
            if m.any():
                ii, x = p.cache.gather(idx[m] - off, p.d_r, p.d_c, p.d_b, p.regs_np)
                out_i.append(ii + off)
                out_x.append(x)
        i, x = torch.cat(out_i), torch.cat(out_x)
        order = torch.argsort(i)
        return i[order], x[order]

    @torch.no_grad()
    def predict(self, net: nn.Module, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        was = net.training
        net.eval()
        pr = torch.empty(self.n, device=self.device)
        pn = torch.empty(self.n, device=self.device)
        for b in range(0, self.n, batch_size):
            ii, x = self.gather(torch.arange(b, min(b + batch_size, self.n), device=self.device))
            o = net(x, ae_passthrough(x, self.sa[ii]), self.ss[ii]).float()
            pr[ii], pn[ii] = o[:, 0], o[:, 1]
        net.train(was)
        return pr, pn


# --------------------------------------------------------------------------- spec
@dataclass(frozen=True)
class JointSpec:
    cohort_dirs: tuple[Path, ...]
    heldout: tuple[str, ...]  # regions scored by this fold: never trained on; their val split drives early stopping
    tcfg: TrainConfig
    run_dir: Path
    loss: str = "l1"
    early_stop: EarlyStopConfig = field(default_factory=EarlyStopConfig)
    use_rings: bool = True
    use_s2: bool = True
    inputs: InputSpec = InputSpec()
    fold: dict[str, Any] = field(default_factory=dict)  # fold id / k / assignment, recorded in the payload
    strata: Path | None = None  # strata.parquet from `joint-strata`; None = natural tile counts
    strata_tau: float = 1.0  # 1 = natural counts, 0 = every GDP band / RWI fifth even
    strata_cap: float = 10.0  # max tile weight as a multiple of the mean
    strata_lift_below: float | None = 20_000.0  # only GDP bands below this are evened out; None = all bands


def _region_dirs(spec: JointSpec, paths: PathsConfig) -> dict[str, Path]:
    """region -> its cohort's tile-level feature dir (every region must belong to exactly one cohort)."""
    out: dict[str, Path] = {}
    for cd in spec.cohort_dirs:
        fd = target_features.features_dir(paths, Path(cd), "tile")
        for r in target_cohort.load_meta(Path(cd))["spec"]["regions"]:
            if r in out:
                raise ValueError(f"region {r} is in more than one cohort")
            out[r] = fd
    return out


def _read(dirs: dict[str, Path], regions: list[str], cols: list[str], split: str | None) -> pd.DataFrame:
    if not regions:
        return pd.DataFrame(columns=cols)
    return pd.concat([target_features.read_region(dirs[r], dirs[r], r, cols, split=split) for r in regions],
                     ignore_index=True)


# --------------------------------------------------------------------------- training
def train_joint(spec: JointSpec, paths: PathsConfig, device: torch.device, ctx: RunContext | None = None) -> dict[str, Any]:
    ddp = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if ddp else 0
    world = dist.get_world_size() if ddp else 1
    is_main = rank == 0
    ctx = ctx if is_main else None
    tcfg = spec.tcfg
    run_dir = Path(spec.run_dir)
    ck_dir = run_dir / "checkpoints"

    def log(msg: str) -> None:
        if ctx is not None:
            ctx.log(msg, stage="train")
        elif is_main:
            print(msg, flush=True)

    if spec.loss not in ("mse", "l1"):
        raise ValueError("loss must be mse or l1")
    dirs = _region_dirs(spec, paths)
    unknown = sorted(set(spec.heldout) - set(dirs))
    if unknown:
        raise ValueError(f"held-out regions {unknown} are in none of the cohorts")
    train_regions = tuple(sorted(r for r in dirs if r not in spec.heldout))
    val_regions = tuple(sorted(spec.heldout))
    cfg = target_features.feature_cfg(train_regions, paths, use_rings=spec.use_rings, use_s2=spec.use_s2)
    side_cols = tuple(cfg.side_columns)
    cols = ["region", "utm_x", "utm_y", "tc", "tr", "tn", *AE_BANDS, *side_cols, *(["tile_id"] if spec.strata else [])]

    # ---- sizes (rank 0 counts once; every rank reads the same json) -> region shards
    sizes_path = run_dir / "_sizes.json"
    if is_main:
        ck_dir.mkdir(parents=True, exist_ok=True)
        cnt = lambda r, split: len(pd.read_parquet(dirs[r] / f"{r}.parquet", columns=["split"],  # noqa: E731
                                                   filters=[("split", "==", split)] if split else None))
        atomic_write_json(sizes_path, {"train": {r: cnt(r, None) for r in train_regions},
                                       "val": {r: cnt(r, "val") for r in val_regions}})
    if ddp:
        dist.barrier()
    sizes = json.loads(sizes_path.read_text())
    tr_assign = assign_regions(sizes["train"], world)
    my_train = tr_assign[rank]
    my_val = assign_regions(sizes["val"], world)[rank] if val_regions else []
    rank_sizes = [sum(sizes["train"][r] for r in tr_assign[q]) for q in range(world)]
    n_total = sum(rank_sizes)
    draw_sizes = rank_sizes
    strata_info: dict[str, Any] | None = None
    if spec.strata:
        from ae_landuse.training import strata as strata_mod

        st = pd.read_parquet(spec.strata, columns=["tile_id", "region", "gdp_band", "rwi_fifth"],
                             filters=[("region", "in", list(train_regions))])
        if len(st) != n_total or st["tile_id"].duplicated().any():
            raise RuntimeError(f"strata cover {len(st):,} training tiles, expected {n_total:,} (rebuild joint-strata)")
        st["w"] = strata_mod.fold_weights(st, spec.strata_tau, spec.strata_cap, spec.strata_lift_below)
        w_reg = st.groupby("region")["w"].sum()
        w_rank = np.array([w_reg[list(tr_assign[q])].sum() for q in range(world)])
        exact = n_total * w_rank / w_rank.sum()
        draw_sizes = np.floor(exact).astype(int)
        draw_sizes[np.argsort(-(exact - draw_sizes))[:n_total - draw_sizes.sum()]] += 1  # largest remainder
        draw_sizes = [int(x) for x in draw_sizes]
        strata_info = {"path": str(spec.strata), "tau": spec.strata_tau, "cap": spec.strata_cap,
                       "lift_below": spec.strata_lift_below,
                       "draw_sizes": draw_sizes, **strata_mod.describe(st, st["w"].to_numpy())}
        st_w = st.set_index("tile_id")["w"]
        del st

    # ---- normalisation over the fold's training tiles (all ranks' sums)
    t0 = time.time()
    df = _read(dirs, my_train, cols, None)
    raw_a = df[list(AE_BANDS)].to_numpy(np.float64)
    raw_s = np.nan_to_num(df[list(side_cols)].to_numpy(np.float64))
    st = torch.from_numpy(np.concatenate([[len(df)], raw_a.sum(0), (raw_a ** 2).sum(0), raw_s.sum(0), (raw_s ** 2).sum(0)])
                          ).to(device)
    if ddp:
        dist.all_reduce(st)
    st = st.cpu().numpy()
    na, ns = raw_a.shape[1], raw_s.shape[1]
    nn_ = st[0]
    mu_a = st[1:1 + na] / nn_
    mu_s = st[1 + 2 * na:1 + 2 * na + ns] / nn_
    sd_a = np.sqrt(np.maximum(st[1 + na:1 + 2 * na] / nn_ - mu_a ** 2, 0)) + 1e-6
    sd_s = np.sqrt(np.maximum(st[1 + 2 * na + ns:] / nn_ - mu_s ** 2, 0)) + 1e-6
    norm = {"mu_a": mu_a.astype(np.float32), "sd_a": sd_a.astype(np.float32),
            "mu_s": mu_s.astype(np.float32), "sd_s": sd_s.astype(np.float32)}
    del raw_a, raw_s
    if int(nn_) != n_total:
        raise RuntimeError(f"normalisation saw {int(nn_)} tiles, expected {n_total}")

    npy_dir = raw_npy_dir(cfg)
    w_local = None
    if spec.strata:
        from ae_landuse.eval import chip_source

        chipped = df["region"].map({r: chip_source.is_chipped(paths, r) for r in df["region"].unique()}).to_numpy(bool)  # once per region (2 stats each)
        order = np.concatenate([np.flatnonzero(~chipped), np.flatnonzero(chipped)])  # ShardSet's row order
        wv = st_w.reindex(df["tile_id"].to_numpy()[order]).to_numpy()
        if np.isnan(wv).any():
            raise RuntimeError(f"{int(np.isnan(wv).sum())} rank-local tiles have no strata weight")
        w_local = torch.from_numpy(wv).to(device=device, dtype=torch.float64)
        del st_w
    data = ShardSet(df, side_cols, norm, paths, device, tcfg, spec.inputs, npy_dir)
    del df
    y = torch.stack([data.tr, data.tn], dim=1)
    vdata = ShardSet(_read(dirs, my_val, cols, "val"), side_cols, norm, paths, device, tcfg, spec.inputs, npy_dir) \
        if my_val else None
    v_code = (torch.from_numpy(pd.Categorical(vdata.regions, categories=list(val_regions)).codes.astype(np.int64))
              .to(device) if vdata is not None else None)
    if strata_info is not None:
        log(f"economic strata ({spec.strata}, tau={spec.strata_tau}, cap={spec.strata_cap}, "
            f"lift_below={spec.strata_lift_below}): per-rank draws {draw_sizes} "
            f"(tiles {rank_sizes}); GDP band % natural->sampled "
            + ", ".join(f"{k} {v['natural_pct']}->{v['sampled_pct']}" for k, v in strata_info["gdp_band"].items())
            + "; RWI fifth % " + ", ".join(f"{k} {v['natural_pct']}->{v['sampled_pct']}"
                                         for k, v in strata_info["rwi_fifth"].items())
            + f"; max weight {strata_info['max_repeat']}")
    log(f"Joint fold {spec.fold.get('fold', '?')}: train {n_total:,} tiles over {len(train_regions)} regions, "
        f"held-out {list(val_regions)} ({sum(sizes['val'].values()):,} val tiles); world={world}; rank0 holds "
        f"{my_train} ({rank_sizes[0]:,}) + val {my_val}; data ready in {time.time() - t0:.0f}s")

    def validate(net: nn.Module) -> dict[str, Any]:
        sums = torch.zeros((len(val_regions), scoring.N_SUMS), dtype=torch.float64, device=device)
        if vdata is not None:
            pr, pn = vdata.predict(net, tcfg.eval_batch_size)
            for j in torch.unique(v_code).tolist():
                m = v_code == j
                sums[j] = scoring.sums_2way_torch(vdata.is_res[m], vdata.tr[m], vdata.tn[m], pr[m], pn[m])
        if ddp:
            dist.all_reduce(sums)
        s = sums.cpu().numpy()
        out = scoring.metrics_from_sums(s.sum(0))
        out["by_region"] = {r: scoring.metrics_from_sums(s[j]) for j, r in enumerate(val_regions)}
        return out

    # ---- model / optimiser / resume
    torch.manual_seed(tcfg.seed)
    np.random.seed(tcfg.seed)
    net = build_net(len(side_cols), tcfg, device, in_bands=spec.inputs.bands)
    opt = torch.optim.AdamW(net.parameters(), lr=tcfg.lr, weight_decay=tcfg.weight_decay)
    gen = torch.Generator(device="cpu").manual_seed(tcfg.seed * 1000 + rank)
    es_cfg = spec.early_stop
    es = EarlyStopping(metric=es_cfg.metric, mode=es_cfg.mode, patience=es_cfg.patience, min_delta=es_cfg.min_delta)
    steps = max(1, n_total // tcfg.batch_size)
    gb = global_batch_sizes(draw_sizes, steps)
    n_draw = draw_sizes[rank]
    sig = {"train_regions": list(train_regions), "heldout": list(val_regions), "n": n_total, "world": world,
           "batch_size": tcfg.batch_size, "max_epochs": tcfg.epochs, "lr": tcfg.lr, "seed": tcfg.seed, "loss": spec.loss,
           "early_stop": asdict(es_cfg), "use_rings": spec.use_rings, "use_s2": spec.use_s2, "input": asdict(spec.inputs),
           "embedding": paths.embedding,
           **({"strata": {k: strata_info[k] for k in ("path", "tau", "cap", "lift_below", "draw_sizes")}} if strata_info else {})}
    history: list[dict[str, Any]] = []
    start_ep = 0
    last_path = ck_dir / "last.pt"
    if last_path.exists():
        stt = torch.load(last_path, map_location="cpu", weights_only=False)
        if stt.get("sig") == sig:
            net.load_state_dict(stt["model"])
            opt.load_state_dict(stt["opt"])
            gen.set_state(stt["gen_state"][rank])
            history, start_ep = stt["history"], stt["epoch"]
            es = EarlyStopping.from_state(stt["early_stop"])
            log(f"Resumed from {last_path} at epoch {start_ep}")
        else:
            log(f"Ignoring {last_path}: config mismatch")
    model = DDP(net, device_ids=[device.index]) if ddp else net
    loss_of = (lambda e: e.abs()) if spec.loss == "l1" else (lambda e: e ** 2)

    def payload(epoch: int, val: dict[str, Any] | None) -> dict[str, Any]:
        return {"model": {k: v.detach().cpu() for k, v in net.state_dict().items()}, **norm,
                "ae_mode": "centre", "s2_level": "tile", "side_dim": len(side_cols), "level": "tile", "task": "2way",
                "balance_strategy": "econ_strata" if strata_info else "tile_balance", "use_rings": spec.use_rings, "train_n": n_total,
                "train_regions": list(train_regions), "epoch": epoch, "val": val, "history": history,
                "train_world": world, "tcfg": asdict(tcfg), "loss": spec.loss, "embedding": paths.embedding,
                "use_s2": spec.use_s2, "input": asdict(spec.inputs), "augment": {}, "sampling": strata_info,
                "joint": {"cohorts": [Path(c).name for c in spec.cohort_dirs], "heldout": list(val_regions), **spec.fold}}

    log(f"global batch ~{tcfg.batch_size} (min {gb.min()}, max {gb.max()}) x {steps} steps/epoch; lr {tcfg.lr} "
        f"(constant); max epochs {tcfg.epochs}; early stopping {asdict(es_cfg)}; loss {spec.loss}; input {spec.inputs}; "
        f"S2 {'on' if spec.use_s2 else 'off'}; rings {'on' if spec.use_rings else 'off'}")
    t_start = time.time()
    ep = start_ep
    while ep < tcfg.epochs and not es.stopped:
        model.train()
        if w_local is not None:  # stratified: n_draw tiles by weight, with replacement (CPU generator -> resumable)
            perm = torch.multinomial(w_local.cpu(), n_draw, replacement=True, generator=gen).to(device)
        else:
            perm = torch.randperm(data.n, generator=gen).to(device)
        tot = torch.zeros(2, device=device, dtype=torch.float64)
        t_ep = time.time()
        for k in range(steps):
            lo, hi = step_bounds(n_draw, steps, k)
            ii, x = data.gather(perm[lo:hi])
            err = model(x, ae_passthrough(x, data.sa[ii]), data.ss[ii]) - y[ii]
            s = loss_of(err).sum()
            loss = s * world / (2.0 * float(gb[k]))  # DDP mean over ranks -> mean per-output loss of the global batch
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tot[0] += s.detach()
            tot[1] += 2 * (hi - lo)
            if (k + 1) % 500 == 0 or k + 1 == steps:
                red = tot.clone()
                if ddp:
                    dist.all_reduce(red)
                run = float(red[0] / red[1])
                if not np.isfinite(run):
                    raise RuntimeError(f"non-finite running loss at epoch {ep + 1} step {k + 1}")
                if ctx is not None:
                    done = (ep - start_ep) * steps + k + 1
                    rate = done / max(time.time() - t_start, 1e-6)
                    ctx.update_progress(stage="train", completed=ep * steps + k + 1, total=tcfg.epochs * steps, extra={
                        "epoch": ep + 1, "max_epochs": tcfg.epochs, "step_in_epoch": k + 1, "steps_per_epoch": steps,
                        f"running_train_{spec.loss}": round(run, 6), "steps_per_s": round(rate, 2),
                        "epoch_eta_s": round((steps - k - 1) / max((k + 1) / max(time.time() - t_ep, 1e-6), 1e-6)),
                        "best_epoch": es.best_epoch, "best_val": es.best, "bad_epochs": es.bad_epochs})
        train_s = time.time() - t_ep
        t_v = time.time()
        val = validate(net)
        is_best = es.step(val[es.metric], ep + 1)
        if ep + 1 < es_cfg.min_epochs:
            es.stopped = False
        rec = {"epoch": ep + 1, f"train_{spec.loss}": round(run, 6), "train_seconds": round(train_s, 1),
               "val": {k_: v for k_, v in val.items() if k_ != "by_region"}, "val_by_region": val["by_region"],
               "val_seconds": round(time.time() - t_v, 1), "is_best": is_best, "bad_epochs": es.bad_epochs,
               "stop": es.stopped}
        history.append(rec)
        states: list[Any] = [None] * world
        if ddp:
            dist.all_gather_object(states, gen.get_state())
        else:
            states = [gen.get_state()]
        if is_main:
            with open(run_dir / "metrics.jsonl", "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            if is_best:
                _atomic_save(payload(ep + 1, rec["val"]), run_dir / "best_model.pt")
            _atomic_save({"model": net.state_dict(), "opt": opt.state_dict(), "gen_state": states, "epoch": ep + 1,
                          "history": history, "sig": sig, "early_stop": es.state_dict()}, last_path)
            v = rec["val"]
            log(f"epoch {ep + 1}/{tcfg.epochs}: train_{spec.loss}={run:.5f} ({train_s:.0f}s) | val soft_MAE="
                f"{v['soft_mae']:.4f} F1={v['macro_f1']:.4f} sel={v['selection_score']:.4f} ({rec['val_seconds']}s)"
                f"{' *best*' if is_best else ''} bad={es.bad_epochs}/{es.patience}")
        if ddp:
            dist.barrier()
        ep += 1

    if is_main:
        final = run_dir / "model.pt"
        best = run_dir / "best_model.pt"
        import shutil

        shutil.copyfile(best, final.with_suffix(".tmp.pt"))
        final.with_suffix(".tmp.pt").replace(final)
        log(f"Training finished at epoch {ep} ({'early stop' if es.stopped else 'max epochs'}); "
            f"model.pt = best val epoch {es.best_epoch}")
    if ddp:
        dist.barrier()
    return {"train_n": n_total, "train_regions": list(train_regions), "heldout": list(val_regions), "epochs_run": ep,
            "stopped_early": es.stopped, "best_epoch": es.best_epoch, "best_val": es.best, "metric": es.metric}
