"""Stage 2 of two-stage training: fine-tune a source-trained FootprintViTFusion on a balanced set of target tiles.

Stage 1 (`train-full`) produces a model.pt; this stage starts from it and trains on a frozen *fine-tune set*:
labelled target tiles, drawn by FinetuneSampler either from a cohort's `val` split (balanced per region; the
cohort's `test` split is the holdout) or from the whole cohort pool (`frac`, pooled across regions; with
`leak_safe` whole 2 km blocks plus a guard band, the holdout written next to the set). `target-eval` scores the
holdout as "test", labels the fine-tune tiles "val" (in-sample) and refuses to tune a decision offset on them.

Plug and play with the existing pipeline:
  * inputs are the cached target feature tables + patch caches used by `target-eval` (no new preprocessing);
  * input normalisers, level, S2 set, rings, AE passthrough and patch preprocessing (InputSpec) are inherited from
    the base model; augmentation (AugmentSpec) is chosen per fine-tune run;
  * the output model.pt has the same payload format as stage 1 (+ a `finetune` block), so `target-eval`
    and `register-model` work unchanged.

Fine-tune sets are frozen like cohorts: pipeline_data/finetune_sets/<cohort>__<name>/{tiles.parquet, meta.json};
rebuilding with the same spec must reproduce the same tiles or `build_finetune_set` refuses.

Multi-GPU: the target AE rasters do not fit on one GPU (~2.4 GB per Indian city), so regions are sharded across
ranks (greedy by tile count) and every rank holds only its own regions' patches. Each optimiser step, rank r takes
its next slice of a per-epoch permutation of its tiles, sized in proportion to its share, so one epoch visits every
tile exactly once and the global batch is ~`batch_size`. Each rank's loss is weighted so the DDP-averaged gradient
equals the gradient of the mean per-output loss over the whole global batch (MSE as in stage 1, or L1).
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from ae_landuse.config import AE_BANDS, PathsConfig, TrainConfig
from ae_landuse.eval import scoring, target_cohort, target_features
from ae_landuse.eval.predict import TilePredictor, ae_passthrough, load_net
from ae_landuse.run_context import RunContext, atomic_write_json, utc_now
from ae_landuse.training.full_train import _atomic_save, assign_regions
from ae_landuse.training.inputs import Augmenter, AugmentSpec, InputSpec

FREEZE_MODES = ("none", "head_only")


# --------------------------------------------------------------------------- fine-tune sets
SOURCES = ("val", "pool")
BALANCE = ("auto", "per_region", "global")


@dataclass(frozen=True)
class FinetuneSetSpec:
    """What a fine-tune set is drawn from and how.

    source="val"  : the cohort's val split (test untouched; the cohort's own test split is the holdout).
    source="pool" : `frac` of ALL cohort tiles, pooled across regions (no per-region quota); the holdout is every
                    other tile, written next to the set (holdout.parquet) and scored by `target-eval` as "test".
      leak_safe=True  : sample whole cohort blocks (block_m x block_m, 2 km by default) and drop holdout tiles within
                        `guard_m` of any fine-tune tile, so no holdout tile shares a building or model inputs (ViT
                        patch +-80 m, rings 200 m) with a training tile.
      leak_safe=False : sample individual tiles, no guard band (neighbouring tiles leak; diagnostics only).
    balance: equal res/nres per region ("per_region") or over the whole set ("global");
             "auto" = per_region for source="val" (original behaviour), global for source="pool".
    """
    name: str = "val_bal"
    source_split: str = "val"  # "val" or "pool"; never "test"
    per_region_class_cap: int | None = None  # source="val": max tiles per region and class
    seed: int = 0
    frac: float = 0.10  # source="pool": share of all cohort tiles sampled (before balancing)
    leak_safe: bool = True  # source="pool": block sampling + guard band
    guard_m: float = 250.0  # source="pool", leak_safe: holdout exclusion radius around fine-tune tiles
    balance: str = "auto"
    exclude_regions: tuple[str, ...] = ()  # regions left out entirely (leave-one-region-out folds)

    def resolved_balance(self) -> str:
        return self.balance if self.balance != "auto" else ("per_region" if self.source_split == "val" else "global")


def finetune_sets_root(paths: PathsConfig) -> Path:
    return paths.data_root / "finetune_sets"


def finetune_set_dir(paths: PathsConfig, cohort_dir: Path, name: str) -> Path:
    return finetune_sets_root(paths) / f"{Path(cohort_dir).name}__{name}"


def _rng(seed: int, key: str) -> np.random.Generator:
    return np.random.default_rng([seed, int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)])


def _balance(tiles: pd.DataFrame, rng: np.random.Generator, cap: int | None = None) -> pd.DataFrame:
    """Equal res/nres counts: the minority count (optionally capped) drawn from each class."""
    k = min((tiles["tc"] == "res").sum(), (tiles["tc"] == "nres").sum())
    if cap is not None:
        k = min(k, cap)
    parts = []
    for tc in ("res", "nres"):
        ids = np.sort(tiles.loc[tiles["tc"] == tc, "tile_id"].to_numpy())
        parts.append(tiles[tiles["tile_id"].isin(rng.choice(ids, size=k, replace=False))])
    return pd.concat(parts)


def select_balanced(tiles: pd.DataFrame, cap: int | None, seed: int) -> pd.DataFrame:
    """Per region: an equal number of res and nres tiles (the minority count, optionally capped), sampled with a
    seeded RNG keyed on the region so the result does not depend on region order."""
    out = [_balance(tiles[tiles["region"] == reg], _rng(seed, reg), cap)[["tile_id", "region", "tc"]]
           for reg in sorted(tiles["region"].unique())]
    return pd.concat(out, ignore_index=True).sort_values("tile_id", kind="stable").reset_index(drop=True)


class FinetuneSampler:
    """Draws a fine-tune set (and, for source="pool", its holdout) from a frozen cohort. Deterministic in the spec."""

    def __init__(self, spec: FinetuneSetSpec) -> None:
        if spec.source_split not in SOURCES:
            raise ValueError(f"source_split must be one of {SOURCES} (test is reserved for reporting)")
        if spec.balance not in BALANCE:
            raise ValueError(f"balance must be one of {BALANCE}")
        if spec.source_split == "pool" and not 0 < spec.frac < 1:
            raise ValueError("frac must be in (0, 1)")
        self.spec = spec

    def sample(self, cohort: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame | None]:
        """(fine-tune tiles [tile_id, region, tc], holdout tiles [tile_id] or None when the cohort's test split is it)."""
        sp = self.spec
        if sp.exclude_regions:
            missing = sorted(set(sp.exclude_regions) - set(cohort["region"]))
            if missing:
                raise ValueError(f"exclude_regions {missing} not in cohort")
            cohort = cohort[~cohort["region"].isin(sp.exclude_regions)]
        if sp.source_split == "val":
            pool = cohort[cohort["split"] == "val"]
            if sp.resolved_balance() == "per_region":
                return select_balanced(pool, sp.per_region_class_cap, sp.seed), None
            return self._finish(_balance(pool, _rng(sp.seed, "global"))), None
        chosen = self._pick_blocks(cohort) if sp.leak_safe else self._pick_tiles(cohort)
        ft = (_balance(chosen, _rng(sp.seed, "balance")) if sp.resolved_balance() == "global" else
              pd.concat([_balance(chosen[chosen["region"] == r], _rng(sp.seed, r)) for r in sorted(chosen["region"].unique())]))
        ft = self._finish(ft)
        rest = cohort[~cohort["tile_id"].isin(set(chosen["tile_id"]))]
        if sp.leak_safe:
            rest = rest[self._far_from(rest, cohort[cohort["tile_id"].isin(set(ft["tile_id"]))], sp.guard_m)]
        return ft, rest[["tile_id"]].sort_values("tile_id").reset_index(drop=True)

    @staticmethod
    def _finish(ft: pd.DataFrame) -> pd.DataFrame:
        return ft[["tile_id", "region", "tc"]].sort_values("tile_id", kind="stable").reset_index(drop=True)

    def _pick_tiles(self, cohort: pd.DataFrame) -> pd.DataFrame:
        n = int(round(self.spec.frac * len(cohort)))
        ids = np.sort(cohort["tile_id"].to_numpy())
        return cohort[cohort["tile_id"].isin(_rng(self.spec.seed, "tiles").choice(ids, size=n, replace=False))]

    def _pick_blocks(self, cohort: pd.DataFrame) -> pd.DataFrame:
        """Whole blocks from all regions in one seeded random order, until the closest cumulative count to frac."""
        blocks = cohort.groupby(["region", "block_x", "block_y"]).size().rename("n").reset_index()
        blocks = blocks.sort_values(["region", "block_x", "block_y"]).reset_index(drop=True)
        blocks = blocks.iloc[_rng(self.spec.seed, "blocks").permutation(len(blocks))].reset_index(drop=True)
        cum = np.concatenate([[0], blocks["n"].cumsum().to_numpy()])
        k = int(np.argmin(np.abs(cum - self.spec.frac * len(cohort))))
        keep = blocks.iloc[:k][["region", "block_x", "block_y"]]
        return cohort.merge(keep, on=["region", "block_x", "block_y"], how="inner")

    @staticmethod
    def _far_from(tiles: pd.DataFrame, ref: pd.DataFrame, radius_m: float) -> np.ndarray:
        """Mask of `tiles` farther than radius_m from every `ref` tile in the same region."""
        from scipy.spatial import cKDTree

        ok = np.ones(len(tiles), dtype=bool)
        regs = tiles["region"].to_numpy()
        for reg, r in ref.groupby("region"):
            m = regs == reg
            if m.any():
                d, _ = cKDTree(r[["utm_x", "utm_y"]].to_numpy()).query(tiles.loc[m, ["utm_x", "utm_y"]].to_numpy())
                ok[m] = d > radius_m
        return ok


def _digest(tiles: pd.DataFrame) -> str:
    return hashlib.sha256("\n".join(tiles["tile_id"].tolist()).encode()).hexdigest()


def build_finetune_set(cohort_dir: Path, paths: PathsConfig, spec: FinetuneSetSpec = FinetuneSetSpec()) -> Path:
    """Write (or verify) a frozen fine-tune set: tiles.parquet + meta.json (+ holdout.parquet for source="pool")."""
    sampler = FinetuneSampler(spec)
    cmeta = target_cohort.load_meta(cohort_dir)
    cohort = target_cohort.load(cohort_dir)
    tiles, holdout = sampler.sample(cohort)
    meta = {"spec": json.loads(json.dumps(asdict(spec))), "cohort": str(Path(cohort_dir).resolve()), "cohort_digest": cmeta["digest"],
            "n": len(tiles), "digest": _digest(tiles),
            "holdout": None if holdout is None else {"n": len(holdout), "digest": _digest(holdout),
                                                       "n_excluded": int(len(cohort) - len(holdout) - len(tiles))},
            "per_region": tiles.groupby(["region", "tc"]).size().unstack(fill_value=0).to_dict(orient="index")}
    out = finetune_set_dir(paths, cohort_dir, spec.name)
    if (out / "meta.json").exists():
        old = json.loads((out / "meta.json").read_text())
        old_spec = {**json.loads(json.dumps(asdict(FinetuneSetSpec()))), **old["spec"]}  # sets written before newer fields
        if (old["digest"] != meta["digest"] or old_spec != meta["spec"] or old["cohort_digest"] != meta["cohort_digest"]
                or (old.get("holdout") or {}).get("digest") != (meta["holdout"] or {}).get("digest")):
            raise SystemExit(f"{out} exists with a different spec/content; choose another --name")
        return out
    out.mkdir(parents=True, exist_ok=True)
    frames = {"tiles": tiles, **({"holdout": holdout} if holdout is not None else {})}
    for name, frame in frames.items():
        frame.to_parquet(out / f"{name}.tmp.parquet", index=False)
        (out / f"{name}.tmp.parquet").replace(out / f"{name}.parquet")
    atomic_write_json(out / "meta.json", {**meta, "created_at": utc_now()})
    return out


def load_finetune_set(set_dir: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    return pd.read_parquet(Path(set_dir) / "tiles.parquet"), json.loads((Path(set_dir) / "meta.json").read_text())


def scoring_splits(set_dir: Path, tile_ids: pd.Series) -> np.ndarray | None:
    """For a source="pool" set: split label per cohort tile for scoring -- "test" (holdout), "val" (fine-tune tiles,
    in-sample) or "guard" (excluded). None for source="val" sets, whose cohort val/test split already applies."""
    hold = Path(set_dir) / "holdout.parquet"
    if not hold.exists():
        return None
    ft = set(pd.read_parquet(Path(set_dir) / "tiles.parquet", columns=["tile_id"])["tile_id"])
    ho = set(pd.read_parquet(hold)["tile_id"])
    return np.where(tile_ids.isin(ho), "test", np.where(tile_ids.isin(ft), "val", "guard"))


# --------------------------------------------------------------------------- sharded batching
def step_bounds(n_local: int, steps: int, k: int) -> tuple[int, int]:
    """Slice [lo, hi) of a rank's per-epoch permutation for step k of `steps`; covers 0..n_local exactly once."""
    return (k * n_local) // steps, ((k + 1) * n_local) // steps


def global_batch_sizes(sizes: list[int], steps: int) -> np.ndarray:
    """Number of tiles in the global batch at every step (all ranks), known to every rank without communication."""
    k = np.arange(steps)
    return sum(((k + 1) * n) // steps - (k * n) // steps for n in sizes)


# --------------------------------------------------------------------------- training
@dataclass(frozen=True)
class FinetuneSpec:
    base_model: Path
    cohort_dir: Path
    set_dir: Path
    run_dir: Path
    epochs: int = 5
    batch_size: int = 256
    lr: float = 1e-4
    weight_decay: float = 1e-4
    warmup_steps: int = 100
    schedule: str = "cosine"  # cosine decay to 0 after warmup, or "constant"
    freeze: str = "none"  # "head_only": train only the MLP head
    seed: int = 42
    loss: str = "mse"  # "mse" (= stage 1) or "l1": absolute error, matches the soft-MAE headline (median, not mean,
    #                    is optimal under L1, so an uncertain tile commits instead of splitting cover across classes)
    augment: AugmentSpec = AugmentSpec()  # applied to the fine-tune tiles (years need those layers for the target)


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _lr_at(step: int, total: int, spec: FinetuneSpec) -> float:
    if step < spec.warmup_steps:
        return spec.lr * (step + 1) / spec.warmup_steps
    if spec.schedule == "constant":
        return spec.lr
    t = (step - spec.warmup_steps) / max(1, total - spec.warmup_steps)
    return spec.lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, t)))


def finetune(spec: FinetuneSpec, device: torch.device, paths: PathsConfig, ctx: RunContext | None = None) -> dict[str, Any]:
    ddp = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if ddp else 0
    world = dist.get_world_size() if ddp else 1
    is_main = rank == 0
    ctx = ctx if is_main else None
    run_dir = Path(spec.run_dir)
    ck_dir = run_dir / "checkpoints"
    if spec.freeze not in FREEZE_MODES:
        raise ValueError(f"freeze must be one of {FREEZE_MODES}")
    if spec.schedule not in ("cosine", "constant"):
        raise ValueError("schedule must be cosine or constant")
    if spec.loss not in ("mse", "l1"):
        raise ValueError("loss must be mse or l1")

    def log(msg: str) -> None:
        if ctx is not None:
            ctx.log(msg, stage="finetune")
        elif is_main:
            print(msg, flush=True)

    # ---- base model and the input pipeline it was trained with
    base = torch.load(spec.base_model, map_location="cpu", weights_only=False)
    from ae_landuse.embeddings import check_same

    check_same(f"base model {spec.base_model}", base.get("embedding"), paths.embedding)
    tcfg = TrainConfig(**{k: v for k, v in base.get("tcfg", {}).items() if k in TrainConfig.__dataclass_fields__})
    level = base.get("level", "tile")
    fp = level == "footprint"
    ae_mode = base.get("ae_mode", "centre")
    ae_stats = (base["mu_m"], base["sd_m"]) if ae_mode != "centre" else None
    ispec = InputSpec.from_payload(base)
    norm = {k: np.asarray(base[k]) for k in ("mu_a", "sd_a", "mu_s", "sd_s")}
    tiles, set_meta = load_finetune_set(spec.set_dir)
    cmeta = target_cohort.load_meta(spec.cohort_dir)
    if set_meta["cohort_digest"] != cmeta["digest"]:
        raise SystemExit(f"fine-tune set {spec.set_dir} was built from a different version of {spec.cohort_dir}")
    sizes = tiles.groupby("region").size().to_dict()
    if world > len(sizes):
        raise SystemExit(f"{world} GPUs but only {len(sizes)} regions in the fine-tune set; use --gpus <= {len(sizes)}")
    my_regions = assign_regions(sizes, world)[rank]
    rank_sizes = [sum(sizes[r] for r in assign_regions(sizes, world)[q]) for q in range(world)]

    # ---- this rank's tiles: GPU patch cache + normalised side features + targets (TilePredictor = same as eval)
    cfg = target_features.model_feature_cfg(tuple(sorted(sizes)), paths, base)
    feat_dir = target_features.features_dir(paths, spec.cohort_dir, level)
    tile_dir = target_features.features_dir(paths, spec.cohort_dir, "tile")
    cols = ["tile_id", "region", "utm_x", "utm_y", "tc", "tr", "tn", *(["bidx"] if fp else []), *AE_BANDS, *cfg.side_columns]
    keep = set(tiles["tile_id"])
    df = pd.concat([target_features.read_region(feat_dir, tile_dir, r, cols) for r in my_regions],
                   ignore_index=True)
    df = df[df["tile_id"].isin(keep)].reset_index(drop=True)
    if len(df) != rank_sizes[rank]:
        raise RuntimeError(f"rank {rank}: {len(df)} feature rows for {rank_sizes[rank]} fine-tune tiles in {my_regions}")
    data = TilePredictor(df, cfg.side_columns, norm, paths.ae_rasters_dir, device, pad_px=tcfg.pad_px,
                         level=level, bid_dir=feat_dir if fp else None, ae_mode=ae_mode, ae_stats=ae_stats,
                         input_spec=ispec, years=spec.augment.years)
    y = torch.stack([data.tr, data.tn], dim=1)
    n_local = data.n
    del df
    log(f"Fine-tune set {spec.set_dir.name}: {len(tiles):,} tiles over {len(sizes)} regions; world={world}; "
        f"rank0 holds {my_regions} ({n_local:,} tiles)")

    # ---- model / optimiser / resume
    torch.manual_seed(spec.seed + rank)
    net = load_net(base, tcfg, device)
    net.train()
    if spec.freeze == "head_only":
        for name, p in net.named_parameters():
            p.requires_grad_(name.startswith("head."))
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=spec.lr, weight_decay=spec.weight_decay)
    gen = torch.Generator(device="cpu").manual_seed(spec.seed * 1000 + rank)
    aug = Augmenter(spec.augment, device, seed=spec.seed * 1000 + world + rank)
    steps = max(1, round(len(tiles) / spec.batch_size))
    gb = global_batch_sizes(rank_sizes, steps)
    total_steps = steps * spec.epochs
    base_sha = _sha256(Path(spec.base_model))
    sig = {"base_sha": base_sha, "set_digest": set_meta["digest"], "world": world, **{k: str(v) for k, v in asdict(spec).items()
                                                                                     if k not in ("run_dir",) and not (k == "loss" and v == "mse")
                                                                                     and not (k == "augment" and spec.augment.is_default())}}  # older runs keep their resume signature
    history: list[dict[str, Any]] = []
    start_ep = 0
    last_path = ck_dir / "last.pt"
    if is_main:
        ck_dir.mkdir(parents=True, exist_ok=True)
    if last_path.exists():
        st = torch.load(last_path, map_location="cpu", weights_only=False)
        if st.get("sig") == sig:
            net.load_state_dict(st["model"])
            opt.load_state_dict(st["opt"])
            gen.set_state(st["gen_state"][rank])
            if st.get("aug_states"):
                aug.gen.set_state(st["aug_states"][rank])
            history, start_ep = st["history"], st["epoch"]
            log(f"Resumed from {last_path} at epoch {start_ep}")
        else:
            log(f"Ignoring {last_path}: config mismatch")
    model = DDP(net, device_ids=[device.index]) if ddp else net

    ft_meta = {"base_model": str(Path(spec.base_model).resolve()), "base_sha256": base_sha, "cohort": str(spec.cohort_dir),
               "cohort_digest": cmeta["digest"], "set_dir": str(spec.set_dir), "set_digest": set_meta["digest"],
               "set_spec": set_meta["spec"], "n_tiles": len(tiles), "regions": sorted(sizes),
               "in_sample_split": set_meta["spec"]["source_split"], **{k: v for k, v in asdict(spec).items()
                                                                       if k not in ("base_model", "cohort_dir", "set_dir", "run_dir", "augment")},
               "augment": spec.augment.to_dict(),
               "world": world}

    def payload(epoch: int) -> dict[str, Any]:
        out = {k: v for k, v in base.items() if k != "model"}
        out["model"] = {k: v.detach().cpu() for k, v in net.state_dict().items()}
        out["base_val"], out["val"] = base.get("val"), None
        out["finetune"] = {**ft_meta, "epoch": epoch, "history": history}
        return out

    def in_sample() -> dict[str, Any]:
        sums = torch.zeros(scoring.N_SUMS, dtype=torch.float64, device=device)
        pr, pn = data.predict(net, tcfg.eval_batch_size)
        sums += scoring.sums_2way_torch(data.is_res, data.tr, data.tn, pr, pn)
        if ddp:
            dist.all_reduce(sums)
        return scoring.metrics_from_sums(sums.cpu().numpy())

    log(f"steps/epoch {steps} (global batch ~{spec.batch_size}, min {gb.min()}, max {gb.max()}); epochs {spec.epochs}; "
        f"lr {spec.lr} ({spec.schedule}, warmup {spec.warmup_steps}); freeze={spec.freeze}; no early stopping; "
        f"input {ispec} (from base); augment {spec.augment}")
    t_start = time.time()
    for ep in range(start_ep, spec.epochs):
        model.train()
        perm = torch.randperm(n_local, generator=gen).to(device)
        tot = torch.zeros(2, device=device, dtype=torch.float64)
        t_ep = time.time()
        for k in range(steps):
            step = ep * steps + k
            for g in opt.param_groups:
                g["lr"] = _lr_at(step, total_steps, spec)
            lo, hi = step_bounds(n_local, steps, k)
            ii, x = data.cache.gather(perm[lo:hi], data.d_r, data.d_c, data.d_b, data.regs_np, jitter=aug.jitter(hi - lo))
            x, side = aug(x, data.ss[ii])
            out = model(x, ae_passthrough(x, data.sa[ii], ae_mode, data.ae_stats), side)
            err = out - y[ii]
            sse = (err.abs() if spec.loss == "l1" else err ** 2).sum()  # sum of per-output losses (named sse for mse)
            # DDP averages gradients over ranks: scale so the result is d/dw of the mean per-output loss over the global batch
            loss = sse * world / (2.0 * float(gb[k]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            tot[0] += sse.detach()
            tot[1] += 2 * (hi - lo)
            if ctx is not None and ((k + 1) % 200 == 0 or k + 1 == steps):
                done = step + 1 - start_ep * steps
                rate = done / max(time.time() - t_start, 1e-6)
                ctx.update_progress(stage="finetune", completed=step + 1, total=total_steps, extra={
                    "epoch": ep + 1, "epochs": spec.epochs, "step_in_epoch": k + 1, "steps_per_epoch": steps,
                    "steps_per_s": round(rate, 2), "eta_seconds": round((total_steps - step - 1) / max(rate, 1e-6)),
                    "lr": opt.param_groups[0]["lr"], f"running_{spec.loss}_rank0": round(float(tot[0] / max(tot[1], 1)), 6)})
        if ddp:
            dist.all_reduce(tot)
        mse = float(tot[0] / tot[1])  # mean per-output training loss (MSE, or MAE when loss="l1")
        if not np.isfinite(mse):
            raise RuntimeError(f"non-finite fine-tune loss at epoch {ep + 1}")
        m = in_sample()
        rec = {"epoch": ep + 1, f"train_{spec.loss}": round(mse, 6), "train_seconds": round(time.time() - t_ep, 1),
               "lr_end": opt.param_groups[0]["lr"], "ft_set_in_sample": m}
        history.append(rec)
        # every rank's shuffle-generator state goes into last.pt so a resume replays the same permutations
        states: list[Any] = [None] * world
        aug_states: list[Any] = [None] * world
        if ddp:
            dist.all_gather_object(states, gen.get_state())
            dist.all_gather_object(aug_states, aug.gen.get_state())
        else:
            states, aug_states = [gen.get_state()], [aug.gen.get_state()]
        if is_main:
            with open(run_dir / "metrics.jsonl", "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            _atomic_save(payload(ep + 1), ck_dir / f"epoch_{ep + 1:02d}.pt")
            _atomic_save({"model": net.state_dict(), "opt": opt.state_dict(), "epoch": ep + 1, "history": history,
                          "sig": sig, "gen_state": states, "aug_states": aug_states}, last_path)
            log(f"epoch {ep + 1}/{spec.epochs}: train_{spec.loss}={mse:.5f} ({rec['train_seconds']:.0f}s) | fine-tune set "
                f"(in-sample) soft_MAE={m['soft_mae']:.4f} F1={m['macro_f1']:.4f}")
        if ddp:
            dist.barrier()

    if is_main:
        final = run_dir / "model.pt"
        src = ck_dir / f"epoch_{spec.epochs:02d}.pt"
        shutil.copyfile(src, final.with_suffix(".tmp.pt"))
        final.with_suffix(".tmp.pt").replace(final)
        log(f"Fine-tuning finished: {spec.epochs} epochs; model.pt = last epoch (fixed in advance, no early stopping)")
    if ddp:
        dist.barrier()
    return {"n_tiles": len(tiles), "epochs": spec.epochs, "history": history, "model": str(run_dir / "model.pt")}
