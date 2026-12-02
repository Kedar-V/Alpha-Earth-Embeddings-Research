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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ae-landuse", description="AlphaEarth + S2 ViT & GHSL land-use pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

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

    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    paths = PathsConfig().resolved()
    regions = _parse_regions(args.regions)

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


if __name__ == "__main__":
    main()
