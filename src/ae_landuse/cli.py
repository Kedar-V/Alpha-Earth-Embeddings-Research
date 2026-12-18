"""Unified CLI for fetch, preprocess, ghsl, and vit training stages."""
from __future__ import annotations

import argparse
from pathlib import Path

from ae_landuse.config import PathsConfig, PipelineConfig, TrainConfig, US_REGIONS
from ae_landuse.fetch import AlphaEarthFetcher, OvertureFetcher, Sentinel2Fetcher
from ae_landuse.ghsl import GHSLPipeline
from ae_landuse.preprocessing import PreprocessingPipeline
from ae_landuse.run_context import RunContext
from ae_landuse.training import ViTTrainer


def _parse_regions(raw: str) -> tuple[str, ...]:
    if not raw:
        return tuple(sorted(US_REGIONS))
    return tuple(r.strip() for r in raw.split(",") if r.strip())


def _parse_years(raw: str) -> tuple[int, ...]:
    return tuple(int(y) for y in raw.split(",") if y.strip())


def _add_augment_args(p: argparse.ArgumentParser) -> None:
    """Training-time augmentation of the ViT patch / side vector (training.inputs.AugmentSpec); default: none."""
    g = p.add_argument_group("augmentation")
    g.add_argument("--aug-dihedral", action="store_true", help="random flips / quarter turns of the patch + mask")
    g.add_argument("--aug-shift-px", type=int, default=0, help="random patch window shift, up to +-N px per axis (<= 4)")
    g.add_argument("--aug-side-dropout", type=float, default=0.0,
                   help="per-sample probability of zeroing the standardised side vector (S2 + rings)")
    g.add_argument("--aug-years", type=_parse_years, default=(),
                   help="extra annual embedding layers drawn per sample with the base year, e.g. 2022,2023,2025 "
                        "(fetch them with fetch-embedding --year)")


def _augment_spec(args: argparse.Namespace):
    from ae_landuse.training.inputs import AugmentSpec

    return AugmentSpec(dihedral=args.aug_dihedral, shift_px=args.aug_shift_px, side_dropout=args.aug_side_dropout,
                       years=tuple(args.aug_years))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ae-landuse", description="AlphaEarth + S2 ViT & GHSL land-use pipeline")
    parser.add_argument("--embedding", default=None,
                        help="embedding source: alphaearth (default) | olmoearth. Accepted anywhere on the command line; "
                             "same as AE_LANDUSE_EMBEDDING. Selects rasters/chips, feature caches, outputs and model tags.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_fe = sub.add_parser("fetch-embedding",
                          help="Build a non-AlphaEarth embedding (e.g. olmoearth) on exactly the AlphaEarth grids")
    p_fe.add_argument("--regions", default="all", help="Comma-separated regions, or 'all' (every AE raster + chipped region)")
    p_fe.add_argument("--run-dir", type=Path, default=None)
    p_fe.add_argument("--region-workers", type=int, default=2)
    p_fe.add_argument("--threads", type=int, default=16, help="parallel chunk downloads per region")
    p_fe.add_argument("--near-cohorts", default="", help="raster regions: fetch only around these cohorts' tiles "
                                                          "(comma-separated; rest of the raster = nodata)")
    p_fe.add_argument("--margin-px", type=int, default=32, help="neighbourhood kept around each tile (>= 28 px)")
    p_fe.add_argument("--year", type=int, default=None, help="annual layer (default: the embedding's base year)")
    p_fe.add_argument("--band-block", type=int, default=0,
                      help="64-dim block: 0 = dims 0..63 (base), 1 = dims 64..127 (128-d sources, e.g. olmoearth)")

    p_re = sub.add_parser("reembed", help="Copy a preprocessing run / target feature dir, recomputing only the embedding "
                                          "columns (A00..A63 + rings) from --embedding")
    p_re.add_argument("--src", type=Path, required=True)
    p_re.add_argument("--dst", type=Path, required=True)
    p_re.add_argument("--regions", default="", help="Comma-separated subset (default: every table)")
    p_re.add_argument("--workers", type=int, default=2)
    p_re.add_argument("--ring-threads", type=int, default=4)

    # fetch
    p_fetch = sub.add_parser("fetch", help="Fetch Overture footprints, AlphaEarth rasters, and Sentinel-2 mosaics")
    p_fetch.add_argument("--sources", default="overture,ae,s2", help="Comma-separated: overture,ae,s2")
    p_fetch.add_argument("--regions", default="", help="Comma-separated region names (default: all 10 US regions)")
    p_fetch.add_argument("--force", action="store_true")

    # preprocess
    p_prep = sub.add_parser("preprocess", help="Run shared preprocessing pipeline (footprint|tile, 2way|3way)")
    p_prep.add_argument("--level", choices=["footprint", "tile"], required=True)
    p_prep.add_argument("--task", choices=["2way", "3way"], required=True)
    p_prep.add_argument(
        "--balance-strategy",
        choices=["area_balance", "tile_balance", "country_tile_balance"],
        default="tile_balance",
        help="Sampling strategy: area_balance, tile_balance (per-city), or country_tile_balance (pooled country)",
    )
    p_prep.add_argument("--no-rings", action="store_true", help="Disable 384-dim AE ring features")
    p_prep.add_argument("--regions", default="")
    p_prep.add_argument("--run-dir", type=Path, default=None)
    p_prep.add_argument("--force", action="store_true")

    # ghsl
    p_ghsl = sub.add_parser("ghsl", help="Evaluate GHSL baseline on preprocessed tiles")
    p_ghsl.add_argument("--level", choices=["footprint", "tile"], default="tile")
    p_ghsl.add_argument("--task", choices=["2way", "3way"], required=True)
    p_ghsl.add_argument("--preprocess-dir", type=Path, required=True)
    p_ghsl.add_argument("--regions", default="")
    p_ghsl.add_argument("--run-dir", type=Path, default=None)

    # train
    p_train = sub.add_parser("train", help="Train ViT+S2 LORO across all visible GPUs")
    p_train.add_argument("--level", choices=["footprint", "tile"], required=True)
    p_train.add_argument("--task", choices=["2way", "3way"], required=True)
    p_train.add_argument("--preprocess-dir", type=Path, required=True)
    p_train.add_argument("--no-rings", action="store_true")
    p_train.add_argument("--regions", default="")
    p_train.add_argument("--epochs", type=int, default=3)
    p_train.add_argument("--batch-size", type=int, default=256)
    p_train.add_argument("--devices", default="", help="Comma-separated devices, e.g. cuda:0,cuda:1 (default: all GPUs)")
    p_train.add_argument("--run-dir", type=Path, default=None)

    # target-domain cohort / features / full training with early stopping / eval
    p_tc = sub.add_parser("target-cohort", help="Build (or verify) a frozen val/test cohort for a target domain")
    p_tc.add_argument("--regions", required=True, help="Region names, ISO3 prefixes (IND, NGA) or boxes.json groups (INDIA)")
    p_tc.add_argument("--name", default="", help="Cohort name (default: target_<regions spec>)")
    p_tc.add_argument("--version", default="v1")
    p_tc.add_argument("--val-frac", type=float, default=0.2)
    p_tc.add_argument("--block-m", type=float, default=2000.0)
    p_tc.add_argument("--tiles-from-prep", type=Path, default=None,
                      help="Take labelled tiles from a preprocessing run (checkpoints/<region>.parquet) instead of "
                           "expanded_boxes, e.g. the US source tiles; --regions USA = all 10 US regions")

    p_tf = sub.add_parser("target-features", help="Compute model inputs at every tile of a target cohort (cached)")
    p_tf.add_argument("--cohort", required=True, help="Cohort dir or name (e.g. target_IND_v1)")
    p_tf.add_argument("--workers", type=int, default=4)
    p_tf.add_argument("--ring-threads", type=int, default=4)
    p_tf.add_argument("--seed-from", type=Path, default=None, help="Dir of earlier per-region feature parquets to reuse")
    p_tf.add_argument("--level", choices=["tile", "footprint"], default="tile",
                      help="footprint: adds bidx + per-building S2 + building masks on top of the tile-level features")
    p_tf.add_argument("--footprint-from-prep", type=Path, default=None,
                      help="--level footprint on a cohort built from source tiles: copy bidx / building S2 / building-ID "
                           "rasters from this footprint preprocessing run (what training used)")

    p_ft = sub.add_parser("train-full", help="DDP training on all source regions; early stopping on a target val split")
    p_ft.add_argument("--level", choices=["tile", "footprint"], default="tile")
    p_ft.add_argument("--no-rings", action="store_true", help="Drop the 384 AE ring features from the side vector")
    p_ft.add_argument("--s2-level", choices=["auto", "tile", "footprint"], default="auto",
                      help="S2 feature set (auto = same as --level); e.g. footprint masks with tile-level S2")
    p_ft.add_argument("--s2-prep-dir", type=Path, default=None,
                      help="Tile-level prep run supplying S2 columns when --s2-level differs from --level")
    p_ft.add_argument("--ae-passthrough", choices=["centre", "masked_mean"], default="centre",
                      help="AE vector passed straight to the head: tile pixel, or mean over the masked patch pixels")
    p_ft.add_argument("--source-prep-dir", type=Path, default=None,
                      help="Source preprocessing run (default: tile -> preprocess_tile_3way_tile_balance/latest, "
                           "footprint -> preprocess_footprint_2way_tile_balance/latest)")
    p_ft.add_argument("--source-regions", default="", help="Default: all 10 US regions")
    p_ft.add_argument("--target-cohort", default="", help="Cohort dir/name whose val split drives early stopping")
    p_ft.add_argument("--target-regions", default="",
                      help="Only these cohort regions' val split drives early stopping (e.g. the held-out region of a LORO fold)")
    p_ft.add_argument("--loss", choices=["mse", "l1"], default="mse", help="mse or l1 (absolute error; matches soft MAE)")
    p_ft.add_argument("--no-s2", action="store_true", help="Drop the S2 columns from the side vector")
    g = p_ft.add_argument_group("patch preprocessing (saved with the model; reused by finetune / target-eval)")
    g.add_argument("--bands", type=int, default=64, help="patch channels: 64, or 128 (both olmoearth blocks)")
    g.add_argument("--pixel-norm", choices=["none", "l2"], default="none", help="l2: unit-length pixel vectors")
    g.add_argument("--mask-nodata", action="store_true", help="zero nodata pixels and drop them from the patch mask")
    _add_augment_args(p_ft)
    p_ft.add_argument("--epochs", type=int, default=30, help="Max epochs")
    p_ft.add_argument("--batch-size", type=int, default=256, help="Global batch (split across GPUs)")
    p_ft.add_argument("--patience", type=int, default=3)
    p_ft.add_argument("--min-delta", type=float, default=1e-3)
    p_ft.add_argument("--min-epochs", type=int, default=2)
    p_ft.add_argument("--es-metric", default="selection_score", help="selection_score (F1-MAE), soft_mae or macro_f1")
    p_ft.add_argument("--gpus", type=int, default=0, help="0 = all visible GPUs")
    p_ft.add_argument("--run-dir", type=Path, default=None)

    # joint training on several cohorts with city-level k-fold cross-validation (training.joint, eval.joint_report)
    p_jf = sub.add_parser("joint-folds", help="Write <root>/folds.json: k city-level folds balanced by cohort")
    p_jf.add_argument("--root", type=Path, required=True)
    p_jf.add_argument("--cohorts", required=True, help="Comma-separated cohorts, e.g. target_USA_v1,target_IND_v1,target_AFRICA_v1")
    p_jf.add_argument("--k", type=int, default=10)
    p_tj = sub.add_parser("train-joint", help="DDP: train one k-fold model on all cohort tiles of the in-fold regions")
    p_tj.add_argument("--root", type=Path, required=True, help="k-fold run dir holding folds.json")
    p_tj.add_argument("--fold", type=int, required=True)
    p_tj.add_argument("--loss", choices=["mse", "l1"], default="l1")
    p_tj.add_argument("--no-s2", action="store_true")
    p_tj.add_argument("--no-rings", action="store_true")
    g = p_tj.add_argument_group("patch preprocessing (saved with the model)")
    g.add_argument("--bands", type=int, default=64)
    g.add_argument("--pixel-norm", choices=["none", "l2"], default="none")
    g.add_argument("--mask-nodata", action="store_true")
    p_tj.add_argument("--epochs", type=int, default=30, help="Max epochs")
    p_tj.add_argument("--batch-size", type=int, default=256, help="Global batch (split across GPUs by tile share)")
    p_tj.add_argument("--patience", type=int, default=3)
    p_tj.add_argument("--min-delta", type=float, default=1e-3)
    p_tj.add_argument("--min-epochs", type=int, default=2)
    p_tj.add_argument("--es-metric", default="selection_score")
    p_tj.add_argument("--gpus", type=int, default=0)
    g = p_tj.add_argument_group("economic stratification (training.strata)")
    g.add_argument("--strata", type=Path, default=None, help="strata.parquet from joint-strata; omit = natural tile counts")
    g.add_argument("--strata-tau", type=float, default=0.5, help="1 = natural counts, 0 = every GDP band / RWI fifth even")
    g.add_argument("--strata-cap", type=float, default=10.0, help="Max tile weight as a multiple of the mean")
    g.add_argument("--strata-lift-below", type=float, default=20000.0,
                   help="Only GDP-per-capita bands below this are evened out (0 = every band)")
    p_js = sub.add_parser("joint-strata", help="Tag every cohort tile with a GDP-per-capita band and within-city RWI fifth")
    p_js.add_argument("--cohorts", required=True, help="Comma-separated cohorts")
    p_js.add_argument("--out", type=Path, required=True, help="Output dir (strata.parquet, strata_meta.json)")
    p_js.add_argument("--rwi-dir", type=Path, required=True)
    p_js.add_argument("--gdppc", required=True, help="GDP per capita raster as PATH[:BAND]")
    p_js.add_argument("--ghsl-dir", type=Path, default=None, help="GHSL BUILT-S tiles (default: the pipeline's)")
    p_jr = sub.add_parser("joint-report", help="Pool the k-fold held-out predictions into one report per cohort + all")
    p_jr.add_argument("--root", type=Path, required=True)
    p_je = sub.add_parser("joint-econ", help="k-fold held-out performance by economic indicator (RWI, GDP pc, HDI)")
    p_je.add_argument("--root", type=Path, required=True)
    p_je.add_argument("--rwi-dir", type=Path, default=None, help="Dir with Meta RWI country CSVs (HDX)")
    p_je.add_argument("--gdppc", default="", help="GDP per capita raster as PATH[:BAND] (GDAL path; NetCDF: NETCDF:\"f.nc\":var)")
    p_je.add_argument("--hdi", default="", help="HDI raster as PATH[:BAND]")
    p_je.add_argument("--acs-tracts", type=Path, default=None,
                      help="US tract income GeoParquet from scripts/fetch_acs_income.py (USA only)")

    p_te = sub.add_parser("target-eval", help="Score a model on a frozen target cohort (test = headline) + GHSL")
    p_te.add_argument("--model", type=Path, required=True)
    p_te.add_argument("--cohort", required=True)
    p_te.add_argument("--gpus", type=int, default=0)
    p_te.add_argument("--run-dir", type=Path, default=None)
    p_te.add_argument("--tune-offset", action="store_true",
                      help="Also report test with a res/nres decision offset tuned on the cohort val split")
    p_te.add_argument("--regions", default="", help="Score only these cohort regions (comma-separated), e.g. a LORO held-out region")
    p_te.add_argument("--tta-years", type=_parse_years, default=(),
                      help="average predictions over the base year and these annual layers (fetched for the cohort)")

    # two-stage training: stage 2 fine-tunes a train-full model on a balanced set of target val tiles
    p_fs = sub.add_parser("finetune-set", help="Build (or verify) a frozen balanced fine-tune set from a cohort's val split")
    p_fs.add_argument("--cohort", required=True)
    p_fs.add_argument("--name", default="val_bal")
    p_fs.add_argument("--per-region-class-cap", type=int, default=None,
                      help="Max tiles per region and class (default: all of the minority class)")
    p_fs.add_argument("--seed", type=int, default=0)
    p_fs.add_argument("--source", choices=["val", "pool"], default="val",
                      help="val: the cohort val split (cohort test = holdout); pool: --frac of all cohort tiles, pooled "
                           "across regions, with its own holdout")
    p_fs.add_argument("--frac", type=float, default=0.10, help="--source pool: share of all cohort tiles to sample")
    p_fs.add_argument("--leak-safe", action=argparse.BooleanOptionalAction, default=True,
                      help="--source pool: sample whole 2 km blocks and exclude holdout tiles within --guard-m of a "
                           "fine-tune tile (default on); --no-leak-safe samples single tiles")
    p_fs.add_argument("--guard-m", type=float, default=250.0)
    p_fs.add_argument("--exclude-regions", default="",
                      help="Comma-separated cohort regions left out of the set (leave-one-region-out folds)")
    p_fs.add_argument("--balance", choices=["auto", "per_region", "global"], default="auto",
                      help="auto = per_region for --source val, global for --source pool")

    p_fn = sub.add_parser("finetune", help="Stage 2: fine-tune a model.pt on a fine-tune set (fixed epochs, DDP)")
    p_fn.add_argument("--base-model", type=Path, required=True, help="Stage-1 model.pt (or pipeline_data/models/<name>/model.pt)")
    p_fn.add_argument("--cohort", required=True, help="Cohort the fine-tune set was drawn from")
    p_fn.add_argument("--set-name", default="val_bal", help="Fine-tune set name (built with finetune-set)")
    p_fn.add_argument("--epochs", type=int, default=5)
    p_fn.add_argument("--batch-size", type=int, default=256, help="Global batch (split across GPUs by region share)")
    p_fn.add_argument("--lr", type=float, default=1e-4)
    p_fn.add_argument("--weight-decay", type=float, default=1e-4)
    p_fn.add_argument("--warmup-steps", type=int, default=100)
    p_fn.add_argument("--schedule", choices=["cosine", "constant"], default="cosine")
    p_fn.add_argument("--freeze", choices=["none", "head_only"], default="none")
    p_fn.add_argument("--loss", choices=["mse", "l1"], default="mse",
                      help="mse (= stage 1) or l1 (absolute error; matches the soft-MAE headline)")
    p_fn.add_argument("--seed", type=int, default=42)
    p_fn.add_argument("--gpus", type=int, default=0, help="0 = min(all visible GPUs, regions in the set)")
    _add_augment_args(p_fn)
    p_fn.add_argument("--run-dir", type=Path, required=True)

    p_lr = sub.add_parser("loro-report", help="Pool leave-one-region-out fine-tune folds into one held-out report")
    p_lr.add_argument("--loro-dir", type=Path, required=True)
    p_lr.add_argument("--cohort", required=True)
    p_lr.add_argument("--zero-shot-eval-dir", type=Path, default=None,
                      help="target-eval dir of the stage-1 model on this cohort, scored on the same tiles")
    p_lr.add_argument("--share-calib", action="store_true",
                      help="also score with a label-free per-region threshold matching the other regions' val res share")

    p_rm = sub.add_parser("register-model", help="Copy a trained model.pt into pipeline_data/models/<name>/ (+ meta.json)")
    p_rm.add_argument("--model", type=Path, required=True)
    p_rm.add_argument("--name", required=True, help="e.g. us_tile_2way_tile_balance")
    p_rm.add_argument("--note", default="")

    return parser


def _cohort_dir(paths: PathsConfig, spec: str) -> Path:
    from ae_landuse.eval.target_cohort import cohorts_root

    p = Path(spec)
    d = p if p.is_dir() else cohorts_root(paths) / spec
    if not (d / "meta.json").exists():
        raise SystemExit(f"cohort {spec} not found (looked at {d})")
    return d.resolve()


def _maybe_torchrun(gpus: int) -> None:
    """Outside torchrun with >1 GPU: re-exec this exact command under torchrun (one rank per GPU) and exit."""
    import os
    import subprocess
    import sys

    if "LOCAL_RANK" in os.environ or gpus <= 1:
        return
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={gpus}",
           "-m", "ae_landuse.cli", *sys.argv[1:]]
    raise SystemExit(subprocess.run(cmd, env={**os.environ, "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "4")}).returncode)


def _ddp_init() -> tuple[bool, int, int]:
    """(ddp, rank, local_rank); sets the CUDA device and initialises NCCL under torchrun."""
    import os

    import torch
    import torch.distributed as dist

    ddp = "LOCAL_RANK" in os.environ
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    if ddp:
        import datetime

        # 60 min: ranks load different regions from disk and can reach the first collective minutes apart
        dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=60))
    return ddp, (dist.get_rank() if ddp else 0), local_rank


def _finetune(args: argparse.Namespace, paths: PathsConfig) -> None:
    import torch
    import torch.distributed as dist

    from ae_landuse.training.finetune import FinetuneSpec, finetune, finetune_set_dir, load_finetune_set

    cdir = _cohort_dir(paths, args.cohort)
    set_dir = finetune_set_dir(paths, cdir, args.set_name)
    if not (set_dir / "meta.json").exists():
        raise SystemExit(f"fine-tune set {set_dir} missing; run `finetune-set --cohort {args.cohort} --name {args.set_name}`")
    n_regions = load_finetune_set(set_dir)[0]["region"].nunique()
    gpus = min(args.gpus or torch.cuda.device_count() or 1, n_regions)
    _maybe_torchrun(gpus)
    ddp, rank, local_rank = _ddp_init()
    try:
        run_dir = args.run_dir.resolve()
        spec = FinetuneSpec(base_model=args.base_model.resolve(), cohort_dir=cdir, set_dir=set_dir, run_dir=run_dir,
                            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, weight_decay=args.weight_decay,
                            warmup_steps=args.warmup_steps, schedule=args.schedule, freeze=args.freeze, seed=args.seed,
                            loss=args.loss, augment=_augment_spec(args))
        device = torch.device(f"cuda:{local_rank}")
        if rank == 0:
            ctx = RunContext(base_dir=run_dir.parent, run_dir=run_dir, tag="finetune", launch_meta={
                **{k: str(v) for k, v in vars(args).items()}, "set_dir": str(set_dir),
                "world": dist.get_world_size() if ddp else 1})
            with ctx:
                info = finetune(spec, device, paths, ctx)
                ctx.mark_done({k: v for k, v in info.items() if k != "history"})
        else:
            finetune(spec, device, paths)
    finally:
        if ddp:
            dist.destroy_process_group()


def _train_full(args: argparse.Namespace, paths: PathsConfig) -> None:
    import os

    import torch

    from ae_landuse.config import US_REGIONS
    from ae_landuse.eval import target_cohort, target_features
    from ae_landuse.training.full_train import EarlyStopConfig, FullTrainSpec, train_full

    gpus = args.gpus or torch.cuda.device_count() or 1
    if args.batch_size % gpus:
        raise SystemExit(f"--batch-size {args.batch_size} must be divisible by {gpus} GPUs")
    _maybe_torchrun(gpus)

    import torch.distributed as dist

    from ae_landuse.config import PipelineConfig as PC

    ddp = "LOCAL_RANK" in os.environ
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    if ddp:
        dist.init_process_group("nccl")
    try:
        src_regions = _parse_regions(args.source_regions) if args.source_regions else tuple(sorted(US_REGIONS))
        default_prep = {"tile": "preprocess_tile_3way_tile_balance", "footprint": "preprocess_footprint_2way_tile_balance"}
        prep = (args.source_prep_dir or paths.data_root / "preprocessed" / default_prep[args.level] / "latest").resolve()
        s2_level = None if args.s2_level in ("auto", args.level) else args.s2_level
        if s2_level and args.s2_prep_dir is None:
            raise SystemExit("--s2-level differs from --level: pass --s2-prep-dir (a tile-level preprocessing run)")
        src_cfg = PC(level=args.level, task="2way", balance_strategy="tile_balance", regions=src_regions,
                     use_rings=not args.no_rings, paths=paths, s2_level=s2_level, use_s2=not args.no_s2)
        from ae_landuse.training.inputs import InputSpec

        inputs = InputSpec(bands=args.bands, pixel_norm=args.pixel_norm, mask_nodata=args.mask_nodata)
        augment = _augment_spec(args)
        val_dir, val_regions, digest, val_tile_dir = None, (), "", None
        if args.target_cohort:
            cdir = _cohort_dir(paths, args.target_cohort)
            meta = target_cohort.load_meta(cdir)
            val_dir = target_features.features_dir(paths, cdir, args.level)
            val_tile_dir = target_features.features_dir(paths, cdir, "tile")
            val_regions, digest = tuple(meta["spec"]["regions"]), meta["digest"]
            if args.target_regions:
                want = _parse_regions(args.target_regions)
                if set(want) - set(val_regions):
                    raise SystemExit(f"--target-regions {sorted(set(want) - set(val_regions))} not in cohort {args.target_cohort}")
                if set(want) & set(src_regions):
                    raise SystemExit(f"--target-regions {sorted(set(want) & set(src_regions))} are also source (training) regions")
                val_regions = tuple(r for r in val_regions if r in want)
            missing = [r for r in val_regions if not (val_dir / f"{r}.parquet").exists()]
            if missing:
                raise SystemExit(f"target features missing for {missing}; run "
                                 f"`target-features --cohort {args.target_cohort} --level {args.level}`")
        if args.es_metric not in ("selection_score", "soft_mae", "macro_f1", "acc"):
            raise SystemExit(f"unknown --es-metric {args.es_metric}")
        es = EarlyStopConfig(metric=args.es_metric, mode="min" if args.es_metric == "soft_mae" else "max",
                             patience=args.patience, min_delta=args.min_delta, min_epochs=args.min_epochs)
        rank = dist.get_rank() if ddp else 0
        run_dir = args.run_dir
        if run_dir is None:
            if not ddp:
                raise SystemExit("--run-dir is required")  # unreachable when launched via the CLI re-exec on >1 GPU
        run_dir = Path(run_dir).resolve()
        spec = FullTrainSpec(source_prep_dir=prep, source_cfg=src_cfg,
                             tcfg=TrainConfig(epochs=args.epochs, batch_size=args.batch_size), run_dir=run_dir,
                             val_features_dir=val_dir, val_regions=val_regions, val_cohort_digest=digest, early_stop=es,
                             ae_mode=args.ae_passthrough,
                             s2_prep_dir=args.s2_prep_dir.resolve() if (s2_level and args.s2_prep_dir) else None,
                             val_tile_features_dir=val_tile_dir if args.target_cohort else None, loss=args.loss,
                             inputs=inputs, augment=augment)
        device = torch.device(f"cuda:{local_rank}")
        if rank == 0:
            ctx = RunContext(base_dir=run_dir.parent, run_dir=run_dir, tag="train", launch_meta={
                "level": args.level, "s2_level": s2_level or args.level, "use_rings": not args.no_rings, "ae_passthrough": args.ae_passthrough,
                "source_prep_dir": str(prep), "source_regions": list(src_regions), "target_cohort": args.target_cohort,
                "target_regions": list(val_regions), "loss": args.loss, "use_s2": not args.no_s2,
                "input": vars(inputs), "augment": augment.to_dict(),
                "cohort_digest": digest, "batch_size": args.batch_size, "max_epochs": args.epochs, "early_stop": vars(es),
                "world": dist.get_world_size() if ddp else 1})
            with ctx:
                info = train_full(spec, device, ctx)
                ctx.mark_done({k: v for k, v in info.items() if k != "history"} | {"model": str(run_dir / "model.pt")})
        else:
            train_full(spec, device)
    finally:
        if ddp:
            dist.destroy_process_group()


def _joint_folds(args: argparse.Namespace, paths: PathsConfig) -> None:
    import json

    from ae_landuse.run_context import atomic_write_json
    from ae_landuse.training.joint import make_folds, region_sizes

    cdirs = tuple(_cohort_dir(paths, c) for c in args.cohorts.split(",") if c)
    sizes = region_sizes(cdirs)
    folds = make_folds(sizes, args.k)
    out = {"k": args.k, "cohorts": [d.name for d in cdirs], "folds": folds,
           "tiles": [sum(sizes[c].get(r, 0) for c in sizes for r in f) for f in folds]}
    dst = args.root / "folds.json"
    if dst.exists():
        old = json.loads(dst.read_text())
        if old["folds"] != folds or old["cohorts"] != out["cohorts"]:
            raise SystemExit(f"{dst} exists with a different assignment; use a new --root")
        print(f"{dst} unchanged")
        return
    args.root.mkdir(parents=True, exist_ok=True)
    atomic_write_json(dst, out)
    for i, f in enumerate(folds):
        print(f"fold {i:02d} ({out['tiles'][i]:,} tiles): {', '.join(f)}")


def _train_joint(args: argparse.Namespace, paths: PathsConfig) -> None:
    import json

    import torch
    import torch.distributed as dist

    from ae_landuse.training.full_train import EarlyStopConfig
    from ae_landuse.training.inputs import InputSpec
    from ae_landuse.training.joint import JointSpec, train_joint
    from ae_landuse.eval.joint_report import fold_dir

    gpus = args.gpus or torch.cuda.device_count() or 1
    _maybe_torchrun(gpus)
    ddp, rank, local_rank = _ddp_init()
    try:
        root = args.root.resolve()
        fj = json.loads((root / "folds.json").read_text())
        if not 0 <= args.fold < len(fj["folds"]):
            raise SystemExit(f"--fold {args.fold} not in 0..{len(fj['folds']) - 1}")
        if args.es_metric not in ("selection_score", "soft_mae", "macro_f1", "acc"):
            raise SystemExit(f"unknown --es-metric {args.es_metric}")
        es = EarlyStopConfig(metric=args.es_metric, mode="min" if args.es_metric == "soft_mae" else "max",
                             patience=args.patience, min_delta=args.min_delta, min_epochs=args.min_epochs)
        run_dir = fold_dir(root, args.fold)
        spec = JointSpec(cohort_dirs=tuple(_cohort_dir(paths, c) for c in fj["cohorts"]),
                         heldout=tuple(fj["folds"][args.fold]), tcfg=TrainConfig(epochs=args.epochs, batch_size=args.batch_size),
                         run_dir=run_dir, loss=args.loss, early_stop=es, use_rings=not args.no_rings, use_s2=not args.no_s2,
                         inputs=InputSpec(bands=args.bands, pixel_norm=args.pixel_norm, mask_nodata=args.mask_nodata),
                         fold={"fold": args.fold, "k": fj["k"], "folds": fj["folds"]},
                         strata=args.strata.resolve() if args.strata else None, strata_tau=args.strata_tau,
                         strata_cap=args.strata_cap, strata_lift_below=args.strata_lift_below or None)
        device = torch.device(f"cuda:{local_rank}")
        if rank == 0:
            run_dir.mkdir(parents=True, exist_ok=True)
            ctx = RunContext(base_dir=root, run_dir=run_dir, tag="train", launch_meta={
                **{k: str(v) for k, v in vars(args).items()}, "heldout": list(spec.heldout), "cohorts": fj["cohorts"],
                "world": dist.get_world_size() if ddp else 1})
            with ctx:
                info = train_joint(spec, paths, device, ctx)
                ctx.mark_done(info | {"model": str(run_dir / "model.pt")})
        else:
            train_joint(spec, paths, device)
    finally:
        if ddp:
            dist.destroy_process_group()


def _take_embedding(argv: list[str]) -> list[str]:
    """Pull `--embedding X` / `--embedding=X` from anywhere in argv into AE_LANDUSE_EMBEDDING (inherited by torchrun
    ranks and worker processes). Returns argv without it."""
    import os

    from ae_landuse.embeddings import ENV_VAR, get

    out, i = [], 0
    while i < len(argv):
        a = argv[i]
        if a == "--embedding" and i + 1 < len(argv):
            os.environ[ENV_VAR] = get(argv[i + 1]).name
            i += 2
            continue
        if a.startswith("--embedding="):
            os.environ[ENV_VAR] = get(a.split("=", 1)[1]).name
        else:
            out.append(a)
        i += 1
    return out


def main(argv: list[str] | None = None) -> None:
    import sys

    argv = _take_embedding(list(sys.argv[1:] if argv is None else argv))
    args = build_parser().parse_args(argv)
    paths = PathsConfig().resolved()
    if args.command not in ("fetch", "fetch-embedding"):
        print(f"[embedding] {paths.embedding} (rasters {paths.ae_rasters_dir}, chips */{paths.chip_kind})", flush=True)

    if args.command == "fetch-embedding":
        from ae_landuse.embeddings.fetch import fetch_embedding, reference_paths
        from ae_landuse.fetch import chips as C

        ref = reference_paths(paths)
        if args.regions == "all":
            regs = sorted({p.stem for p in ref.ae_rasters_dir.glob("*.tif") if ".tmp" not in p.name}
                          | {p.parent.name for p in (ref.data_root / "raw" / "chips").glob("*/chips.parquet")})
        else:
            regs = _parse_regions(args.regions)
        ctx = RunContext(base_dir=paths.outputs_dir / "fetch_embedding", run_dir=args.run_dir,
                         launch_meta={"embedding": paths.embedding, "regions": ",".join(regs), "year": args.year,
                                      "band_block": args.band_block})
        with ctx:
            if args.near_cohorts and args.margin_px < 28:
                raise SystemExit("--margin-px must cover the 8 px ViT patch and 20 px rings (>= 28)")
            from ae_landuse.embeddings import get as get_embedding
            from ae_landuse.embeddings.layers import Layer

            layer = Layer(args.year or get_embedding(paths.embedding).year, args.band_block)
            info = fetch_embedding(paths, tuple(regs), ctx=ctx, region_workers=args.region_workers, threads=args.threads,
                                   near_cohorts=tuple(x for x in args.near_cohorts.split(",") if x),
                                   margin_px=args.margin_px, layer=layer)
            ctx.mark_done(info)
        return

    if args.command == "reembed":
        from ae_landuse.embeddings.reembed import reembed_dir

        d = reembed_dir(args.src, args.dst, paths, regions=_parse_regions(args.regions) if args.regions else None,
                        workers=args.workers, ring_threads=args.ring_threads)
        print(f"re-embedded ({paths.embedding}) -> {d}")
        return
    regions = _parse_regions(getattr(args, "regions", "") if args.command != "target-cohort" else "")

    if args.command == "fetch":
        sources = {s.strip().lower() for s in args.sources.split(",") if s.strip()}
        region_boxes = {r: US_REGIONS[r] for r in regions}
        ctx = RunContext(base_dir=paths.outputs_dir / "fetch")
        if "overture" in sources:
            OvertureFetcher(paths.overture_dir).fetch_all(region_boxes, ctx=ctx, force=args.force)
        if "ae" in sources:
            AlphaEarthFetcher(paths.ae_rasters_dir, paths.ae_index_path).fetch_all(region_boxes, ctx=ctx, force=args.force)
        if "s2" in sources:
            Sentinel2Fetcher(paths.s2_mosaics_dir).fetch_all(region_boxes, ctx=ctx, force=args.force)
        ctx.mark_done({"sources": sorted(sources), "regions": list(regions)})
        return

    if args.command == "preprocess":
        cfg = PipelineConfig(
            level=args.level,
            task=args.task,
            balance_strategy=args.balance_strategy,
            regions=regions,
            use_rings=not args.no_rings,
            paths=paths,
        )
        PreprocessingPipeline(cfg, run_dir=args.run_dir).run(force=args.force)
        return

    if args.command == "ghsl":
        cfg = PipelineConfig(level=args.level, task=args.task, regions=regions, paths=paths)
        GHSLPipeline(cfg, run_dir=args.run_dir).evaluate_preprocessed(args.preprocess_dir)
        return

    if args.command == "train":
        cfg = PipelineConfig(level=args.level, task=args.task, regions=regions, use_rings=not args.no_rings, paths=paths)
        tcfg = TrainConfig(epochs=args.epochs, batch_size=args.batch_size)
        devices = [d.strip() for d in args.devices.split(",") if d.strip()] if args.devices else None
        ViTTrainer(cfg, tcfg, preprocess_dir=args.preprocess_dir, run_dir=args.run_dir).train_all(devices=devices)
        return

    if args.command == "target-cohort":
        from ae_landuse.eval import target_cohort

        if args.tiles_from_prep:
            regs = tuple(sorted(US_REGIONS)) if args.regions == "USA" else _parse_regions(args.regions)
        else:
            regs = target_cohort.resolve_regions(paths, args.regions)
        name = args.name or "target_" + args.regions.replace(",", "-")
        cfg = target_cohort.TargetCohortConfig(name=name, regions=regs, version=args.version, val_frac=args.val_frac,
                                               block_m=args.block_m, paths=paths,
                                               tiles_source=str(args.tiles_from_prep.resolve()) if args.tiles_from_prep else "")
        d = target_cohort.build(cfg)
        m = target_cohort.load_meta(d)
        print(f"cohort {d}: n={m['n']:,} val={m['n_val']:,} test={m['n_test']:,} digest={m['digest'][:12]}")
        return

    if args.command == "target-features":
        from ae_landuse.eval import target_features

        cdir = _cohort_dir(paths, args.cohort)
        d = target_features.build(cdir, paths, workers=args.workers, ring_threads=args.ring_threads, seed_from=args.seed_from)
        if args.level == "footprint":
            from ae_landuse.eval import target_footprint

            d = target_footprint.build(cdir, paths, workers=args.workers,
                                       prep_dir=args.footprint_from_prep.resolve() if args.footprint_from_prep else None)
        print(f"features -> {d}")
        return

    if args.command == "train-full":
        _train_full(args, paths)
        return

    if args.command == "joint-folds":
        _joint_folds(args, paths)
        return

    if args.command == "train-joint":
        _train_joint(args, paths)
        return

    if args.command == "joint-strata":
        import json

        from ae_landuse.training.strata import build_strata

        gp = args.gdppc
        path, band = (gp.rsplit(":", 1)[0], int(gp.rsplit(":", 1)[1])) if gp.rsplit(":", 1)[-1].isdigit() else (gp, 1)
        out = args.out.resolve()
        ctx = RunContext(base_dir=out, run_dir=out, tag="strata", launch_meta={k: str(v) for k, v in vars(args).items()})
        with ctx:
            meta = build_strata(tuple(_cohort_dir(paths, c.strip()) for c in args.cohorts.split(",") if c.strip()), paths,
                                out, args.rwi_dir, (path, band), args.ghsl_dir, log=lambda m: ctx.log(m, stage="strata"))
            ctx.mark_done({"n_tiles": meta["n_tiles"], "band_counts": meta["band_counts"],
                           "strata": str(out / "strata.parquet")})
        print(json.dumps(meta["band_counts"]))
        return

    if args.command == "joint-econ":
        import json

        from ae_landuse.eval import econ_report

        def _rb(v: str) -> tuple[str, int]:
            path, _, band = v.rpartition(":") if v.rsplit(":", 1)[-1].isdigit() else (v, "", "1")
            return path, int(band)

        root = args.root.resolve()
        cohorts = json.loads((root / "folds.json").read_text())["cohorts"]
        rasters = {k: _rb(v) for k, v in (("gdppc", args.gdppc), ("hdi", args.hdi)) if v}
        res = econ_report.run(root, tuple(_cohort_dir(paths, c) for c in cohorts), paths, rwi_dir=args.rwi_dir,
                              rasters=rasters, tracts=args.acs_tracts)
        for k, v in res.items():
            print(k, json.dumps(v.get("city_spearman", {})))
        return

    if args.command == "joint-report":
        import json

        from ae_landuse.eval import joint_report

        root = args.root.resolve()
        cohorts = json.loads((root / "folds.json").read_text())["cohorts"]
        joint_report.run(root, tuple(_cohort_dir(paths, c) for c in cohorts), paths)
        return

    if args.command == "finetune-set":
        from ae_landuse.training.finetune import FinetuneSetSpec, build_finetune_set

        d = build_finetune_set(_cohort_dir(paths, args.cohort), paths,
                               FinetuneSetSpec(name=args.name, source_split=args.source, per_region_class_cap=args.per_region_class_cap,
                                               seed=args.seed, frac=args.frac, leak_safe=args.leak_safe, guard_m=args.guard_m,
                                               balance=args.balance,
                                               exclude_regions=tuple(sorted(r.strip() for r in args.exclude_regions.split(",") if r.strip()))))
        print(f"fine-tune set -> {d}")
        return

    if args.command == "finetune":
        _finetune(args, paths)
        return

    if args.command == "loro-report":
        from ae_landuse.eval import loro

        d = loro.run(args.loro_dir.resolve(), _cohort_dir(paths, args.cohort), paths,
                     zero_shot_eval_dir=args.zero_shot_eval_dir.resolve() if args.zero_shot_eval_dir else None,
                     share_calib=args.share_calib)
        print(f"loro report -> {d}")
        return

    if args.command == "register-model":
        from ae_landuse.eval.model_registry import register

        d = register(args.model.resolve(), args.name, paths, note=args.note)
        print(f"registered -> {d}")
        return

    if args.command == "target-eval":
        from ae_landuse.eval import target_eval

        d = target_eval.run(args.model.resolve(), _cohort_dir(paths, args.cohort), paths,
                            run_dir=args.run_dir.resolve() if args.run_dir else None, gpus=args.gpus,
                            tune_offset=args.tune_offset,
                            regions=tuple(r.strip() for r in args.regions.split(",") if r.strip()) or None,
                            tta_years=tuple(args.tta_years))
        print(f"target eval -> {d}")


if __name__ == "__main__":
    main()
