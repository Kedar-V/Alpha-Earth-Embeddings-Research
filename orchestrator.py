#!/usr/bin/env python3
"""End-to-end OOP orchestrator for the ae_landuse pipeline with /submit-job observability and tqdm tracking.

Stages:
  1. fetch       (optional) Overture footprints, AlphaEarth rasters, Sentinel-2 mosaics
  2. preprocess  shared PreprocessingPipeline (footprint|tile, 2way|3way, optional rings)
  3. ghsl        GHSL baseline evaluation on the same balanced tiles
  4. train       ViT + S2 (+ rings) multi-GPU LORO training across all visible GPUs
  5. compare     per-city + pooled comparison CSV, bar plot, and /submit-job summary

Examples:
  # Footprint ViT + S2 + Rings (2-way), reusing completed feature checkpoints:
  python orchestrator.py --level footprint --task 2way --preprocess-dir outputs/week19_tile_features/latest

  # Tile ViT + Tile-S2 + Rings (3-way), end-to-end from scratch:
  python orchestrator.py --level tile --task 3way
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

from ae_landuse.config import PathsConfig, PipelineConfig, TrainConfig, US_REGIONS
from ae_landuse.fetch import AlphaEarthFetcher, OvertureFetcher, Sentinel2Fetcher
from ae_landuse.ghsl import GHSLPipeline
from ae_landuse.preprocessing import PreprocessingPipeline
from ae_landuse.run_context import RunContext
from ae_landuse.training import ViTTrainer


class EndToEndOrchestrator:
    """Runs fetch -> preprocess -> ghsl -> ViT+S2 LORO -> comparison with unified /submit-job observability."""

    def __init__(
        self,
        config: PipelineConfig,
        train_cfg: TrainConfig,
        run_fetch: bool = False,
        preprocess_dir: Path | None = None,
        train_dir: Path | None = None,
        skip_ghsl: bool = False,
        devices: list[str] | None = None,
    ) -> None:
        self.config = config
        self.train_cfg = train_cfg
        self.paths = config.paths.resolved()
        self.run_fetch = run_fetch
        self.preprocess_dir = Path(preprocess_dir).resolve() if preprocess_dir else None
        self.train_dir = Path(train_dir).resolve() if train_dir else None
        self.skip_ghsl = skip_ghsl
        self.devices = devices

        self.ctx = RunContext(
            base_dir=self.paths.outputs_dir / f"orchestrator_{config.level}_{config.task}",
            launch_meta={
                "level": config.level,
                "task": config.task,
                "use_rings": config.use_rings,
                "side_dim": len(config.side_columns),
                "epochs": train_cfg.epochs,
                "batch_size": train_cfg.batch_size,
                "preprocess_dir": str(self.preprocess_dir),
            },
        )

    def _stage_fetch(self) -> None:
        if not self.run_fetch:
            self.ctx.log("Skipping fetch (--fetch not set); using local datasets.", stage="orchestrator")
            return
        boxes = {r: US_REGIONS[r] for r in self.config.regions}
        with RunContext(base_dir=self.paths.outputs_dir / "fetch") as fctx:
            OvertureFetcher(self.paths.overture_dir).fetch_all(boxes, ctx=fctx)
            AlphaEarthFetcher(self.paths.ae_rasters_dir, self.paths.ae_index_path).fetch_all(boxes, ctx=fctx)
            Sentinel2Fetcher(self.paths.s2_mosaics_dir).fetch_all(boxes, ctx=fctx)
            fctx.mark_done({"regions": list(self.config.regions)})

    def _stage_preprocess(self) -> Path:
        if self.preprocess_dir is not None and (self.preprocess_dir / "DONE").exists():
            self.ctx.log(f"Reusing completed preprocess dir: {self.preprocess_dir}", stage="orchestrator")
            return self.preprocess_dir
        prep = PreprocessingPipeline(self.config, run_dir=self.preprocess_dir)
        return prep.run()

    def _stage_ghsl(self, prep_dir: Path) -> tuple[dict[str, Any], pd.DataFrame, Path] | None:
        if self.skip_ghsl:
            self.ctx.log("Skipping GHSL baseline (--skip-ghsl set).", stage="orchestrator")
            return None
        ghsl = GHSLPipeline(self.config)
        pooled, per_city = ghsl.evaluate_preprocessed(prep_dir)
        self.ctx.log(
            f"GHSL {self.config.task}: F1={pooled['macro_f1']:.4f} MAE={pooled['mae_mean']:.4f}",
            stage="orchestrator",
        )
        return pooled, per_city, ghsl.ctx.run_dir

    def _stage_train(self, prep_dir: Path) -> tuple[dict[str, Any], pd.DataFrame, Path]:
        trainer = ViTTrainer(self.config, self.train_cfg, preprocess_dir=prep_dir, run_dir=self.train_dir)
        pooled, per_city = trainer.train_all(devices=self.devices)
        self.ctx.log(
            f"ViT+S2 ({self.config.level}/{self.config.task}, rings={self.config.use_rings}): "
            f"F1={pooled['macro_f1']:.4f} MAE={pooled['mae_mean']:.4f}",
            stage="orchestrator",
        )
        return pooled, per_city, trainer.ctx.run_dir

    def _stage_compare(
        self,
        vit_per_city: pd.DataFrame,
        ghsl_res: tuple[dict[str, Any], pd.DataFrame, Path] | None,
    ) -> Path | None:
        if ghsl_res is None:
            return None
        _, ghsl_per_city, _ = ghsl_res
        comp = vit_per_city[["region", "macro_f1", "mae_mean"]].merge(
            ghsl_per_city[["region", "macro_f1", "mae_mean"]],
            on="region",
            suffixes=("_vit", "_ghsl"),
        )
        comp.to_csv(self.ctx.run_dir / "vit_vs_ghsl.csv", index=False)

        fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
        comp.plot.bar(
            x="region",
            y=["macro_f1_vit", "macro_f1_ghsl"],
            ax=axes[0],
            title=f"Macro-F1 ({self.config.level}/{self.config.task}, rings={self.config.use_rings})",
        )
        comp.plot.bar(
            x="region",
            y=["mae_mean_vit", "mae_mean_ghsl"],
            ax=axes[1],
            title=f"Share MAE ({self.config.level}/{self.config.task}, rings={self.config.use_rings})",
        )
        for ax in axes:
            ax.tick_params(axis="x", rotation=45)
        fig.tight_layout()
        fig_path = self.ctx.run_dir / "vit_vs_ghsl.png"
        fig.savefig(fig_path, dpi=150)
        plt.close(fig)
        self.ctx.log(f"Saved comparison table & plot -> {fig_path}", stage="orchestrator")
        return fig_path

    def run(self) -> dict[str, Any]:
        stages = ["fetch", "preprocess", "ghsl", "train", "compare"]
        with self.ctx:
            n_gpus = torch.cuda.device_count()
            gpu_names = [torch.cuda.get_device_name(i) for i in range(n_gpus)]
            self.ctx.log(
                f"Starting orchestrator: level={self.config.level} task={self.config.task} "
                f"use_rings={self.config.use_rings} side_dim={len(self.config.side_columns)} "
                f"GPUs={n_gpus} {gpu_names}",
                stage="orchestrator",
            )
            self.ctx.update_progress(stage="fetch", completed=0, total=len(stages))
            self._stage_fetch()

            self.ctx.update_progress(stage="preprocess", completed=1, total=len(stages))
            prep_dir = self._stage_preprocess()

            self.ctx.update_progress(stage="ghsl", completed=2, total=len(stages))
            ghsl_res = self._stage_ghsl(prep_dir)

            self.ctx.update_progress(stage="train", completed=3, total=len(stages))
            vit_pooled, vit_per_city, train_run_dir = self._stage_train(prep_dir)

            self.ctx.update_progress(stage="compare", completed=4, total=len(stages))
            fig_path = self._stage_compare(vit_per_city, ghsl_res)

            summary: dict[str, Any] = {
                "level": self.config.level,
                "task": self.config.task,
                "use_rings": self.config.use_rings,
                "preprocess_dir": str(prep_dir),
                "train_run_dir": str(train_run_dir),
                "vit_pooled": vit_pooled,
                "ghsl_pooled": ghsl_res[0] if ghsl_res else None,
                "ghsl_run_dir": str(ghsl_res[2]) if ghsl_res else None,
                "comparison_plot": str(fig_path) if fig_path else None,
            }
            self.ctx.update_progress(stage="done", completed=len(stages), total=len(stages), status="completed")
            self.ctx.mark_done(summary)
            self.ctx.log("Orchestrator complete.", stage="orchestrator")
            return summary


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="End-to-end orchestrator for ae_landuse")
    ap.add_argument("--level", choices=["footprint", "tile"], required=True)
    ap.add_argument("--task", choices=["2way", "3way"], required=True)
    ap.add_argument(
        "--balance-strategy",
        choices=["area_balance", "tile_balance", "country_tile_balance"],
        default="tile_balance",
        help="Sampling strategy: area_balance, tile_balance (per-city), or country_tile_balance (pooled country)",
    )
    ap.add_argument("--no-rings", action="store_true", help="Disable 384-dim AE ring features")
    ap.add_argument("--regions", default="", help="Comma-separated regions (default: all 10 US regions)")
    ap.add_argument("--fetch", action="store_true", help="Run data fetchers before preprocessing")
    ap.add_argument("--data-root", type=Path, default=None, help="Root directory for pipeline_data (default: <repo>/pipeline_data)")
    ap.add_argument("--preprocess-dir", type=Path, default=None, help="Existing preprocess dir to reuse/resume")
    ap.add_argument("--train-dir", type=Path, default=None, help="Existing train dir to resume")
    ap.add_argument("--skip-ghsl", action="store_true")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--devices", default="", help="Comma-separated devices (default: all visible GPUs)")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    regions = tuple(r.strip() for r in args.regions.split(",") if r.strip()) if args.regions else tuple(sorted(US_REGIONS))
    paths = PathsConfig(data_root=args.data_root).resolved()
    cfg = PipelineConfig(
        level=args.level,
        task=args.task,
        balance_strategy=args.balance_strategy,
        regions=regions,
        use_rings=not args.no_rings,
        paths=paths,
    )
    tcfg = TrainConfig(epochs=args.epochs, batch_size=args.batch_size)
    devices = [d.strip() for d in args.devices.split(",") if d.strip()] if args.devices else None

    orch = EndToEndOrchestrator(
        config=cfg,
        train_cfg=tcfg,
        run_fetch=args.fetch,
        preprocess_dir=args.preprocess_dir,
        train_dir=args.train_dir,
        skip_ghsl=args.skip_ghsl,
        devices=devices,
    )
    orch.run()


if __name__ == "__main__":
    main()
