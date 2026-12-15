"""Unified preprocessing pipeline shared by 2-way/3-way and footprint/tile modes with tqdm + submit-job observability."""
from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from tqdm.auto import tqdm

from ae_landuse.config import AE_BANDS, PipelineConfig, US_REGIONS
from ae_landuse.fetch.alphaearth import dequantize_aef
from ae_landuse.preprocessing.empty_sampler import EmptyTileSampler
from ae_landuse.preprocessing.labels import LabelBuilder
from ae_landuse.preprocessing.rings import RingFeatureExtractor
from ae_landuse.preprocessing.sampler import make_balance_sampler
from ae_landuse.run_context import RunContext, utc_now
from ae_landuse.s2.base import BaseS2Extractor
from ae_landuse.s2.footprint import FootprintS2Extractor
from ae_landuse.s2.tile import TileS2Extractor


class PreprocessingPipeline:
    """Shared preprocessing orchestrator parameterized by `level` (footprint|tile) and `task` (2way|3way)."""

    def __init__(self, config: PipelineConfig, run_dir: Path | None = None) -> None:
        self.config = config
        self.paths = config.paths.resolved()
        self.sampler = make_balance_sampler(config.balance_strategy, seed=config.seed)
        self.label_builder = LabelBuilder(sampler=self.sampler, seed=config.seed)
        self.ring_extractor = RingFeatureExtractor() if config.use_rings else None
        self.empty_sampler = EmptyTileSampler(seed=config.seed) if config.task == "3way" else None
        self.s2_extractor: BaseS2Extractor = (
            FootprintS2Extractor(self.paths.s2_mosaics_dir)
            if config.level == "footprint"
            else TileS2Extractor(self.paths.s2_mosaics_dir)
        )
        base_out = self.paths.outputs_dir / f"preprocess_{config.level}_{config.task}_{config.balance_strategy}"
        self.ctx = RunContext(
            base_dir=base_out,
            run_dir=run_dir,
            launch_meta={
                "level": config.level,
                "task": config.task,
                "balance_strategy": config.balance_strategy,
                "use_rings": config.use_rings,
                "regions": ",".join(config.regions),
            },
        )
        self.ckpt_dir = self.ctx.run_dir / "checkpoints"
        from ae_landuse.embeddings import DEFAULT_EMBEDDING, check_same, marker_embedding, write_marker

        if self.ckpt_dir.exists() and any(self.ckpt_dir.glob("*.parquet")):  # resuming: same embedding only
            check_same(f"preprocessing run {self.ctx.run_dir}", marker_embedding(self.ctx.run_dir), self.paths.embedding)
        elif self.paths.embedding != DEFAULT_EMBEDDING:
            write_marker(self.ctx.run_dir, self.paths.embedding)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

    def region_checkpoint(self, region: str) -> Path:
        return self.ckpt_dir / f"{region}.parquet"

    def bid_raster_path(self, region: str) -> Path:
        return self.ckpt_dir / f"{region}_bid.npy"

    def run_region(self, region: str, region_idx: int = 0, force: bool = False, emit_ctx: bool = True) -> Path:
        ckpt = self.region_checkpoint(region)
        started = utc_now()
        t0 = time.time()

        if not force and ckpt.exists():
            n_rows = len(pd.read_parquet(ckpt, columns=["region"]))
            if emit_ctx:
                self.ctx.log(f"{region}: reusing checkpoint ({n_rows:,} rows)", stage="preprocess")
                self.ctx.update_manifest(
                    region,
                    {
                        "status": "skipped_cached",
                        "rows": n_rows,
                        "size_bytes": ckpt.stat().st_size,
                        "seconds": 0.0,
                        "started_at": started,
                        "completed_at": utc_now(),
                    },
                )
            return ckpt

        ovt_path = self.paths.overture_dir / f"{region}.parquet"
        ae_path = self.paths.ae_rasters_dir / f"{region}.tif"

        tiles, buildings, bid_raster = self.label_builder.build_region(region, ovt_path, ae_path)
        tiles = tiles[tiles["bal"]].reset_index(drop=True)

        if self.config.level == "footprint":
            tmp_bid = self.bid_raster_path(region).with_suffix(".tmp.npy")
            np.save(tmp_bid, bid_raster)
            tmp_bid.replace(self.bid_raster_path(region))

        if self.empty_sampler is not None:
            need_empty = int((tiles["tc"] == "res").sum())
            taken = set(zip(tiles["utm_x"].astype(int), tiles["utm_y"].astype(int)))
            empty_df = self.empty_sampler.sample_ae_empty(
                region=region,
                bbox=US_REGIONS[region],
                need=need_empty,
                overture_parquet=ovt_path,
                ae_raster_path=ae_path,
                taken_xy=taken,
                seed_offset=region_idx,
            )
            tiles = pd.concat([tiles, empty_df], ignore_index=True)

        with rasterio.open(ae_path) as src:
            raw = src.read()
            transform = src.transform

        cols = ((tiles["utm_x"].to_numpy() - transform.c) // 10).astype(int)
        rows = ((transform.f - tiles["utm_y"].to_numpy()) // 10).astype(int)
        # Dequantize only the sampled pixels; the full float cube (~9 GB + temporaries for a
        # 60x60 km city) was the dominant per-worker memory cost.
        ae_df = pd.DataFrame(dequantize_aef(raw[:, rows, cols]).T.astype(np.float32), columns=list(AE_BANDS))

        parts = [tiles.reset_index(drop=True), ae_df]
        if self.ring_extractor is not None:
            parts.append(self.ring_extractor.extract_from_raw(raw, rows=rows, cols=cols))
        del raw
        s2_df = self.s2_extractor.extract_region(
            region=region,
            tiles=tiles,
            buildings=buildings if self.config.level == "footprint" else None,
        )
        parts.append(s2_df.reset_index(drop=True))

        out = pd.concat(parts, axis=1)
        tmp = ckpt.with_suffix(".tmp.parquet")
        out.to_parquet(tmp, index=False)
        tmp.replace(ckpt)

        elapsed = round(time.time() - t0, 1)
        if emit_ctx:
            self.ctx.update_manifest(
                region,
                {
                    "status": "done",
                    "rows": len(out),
                    "size_bytes": ckpt.stat().st_size,
                    "seconds": elapsed,
                    "started_at": started,
                    "completed_at": utc_now(),
                },
            )
            self.ctx.log(
                f"{region}: saved {len(out):,} rows ({self.config.level}/{self.config.task}, rings={self.config.use_rings}) in {elapsed}s",
                stage="preprocess",
            )
        return ckpt

    def run(self, force: bool = False, workers: int | None = None) -> Path:
        """Run preprocessing across all configured regions with tqdm tracking and resource monitoring."""
        n_regions = len(self.config.regions)
        max_workers = workers if workers is not None else min(4, n_regions, os.cpu_count() or 1)
        summary: dict[str, int] = {}
        with self.ctx:
            bar = tqdm(
                total=n_regions,
                desc=f"Preprocess ({self.config.level}/{self.config.task}/{self.config.balance_strategy})",
                unit="region",
                dynamic_ncols=True,
            )
            self.ctx.update_progress(stage="preprocess", completed=0, total=n_regions)
            if max_workers <= 1:
                for idx, region in enumerate(self.config.regions):
                    bar.set_postfix_str(region)
                    try:
                        ckpt = self.run_region(region, region_idx=idx, force=force)
                        summary[region] = len(pd.read_parquet(ckpt, columns=["region"]))
                    except Exception as exc:
                        self.ctx.record_failure(region, exc, stage="preprocess")
                        raise
                    bar.update(1)
                    self.ctx.update_progress(
                        stage="preprocess",
                        completed=idx + 1,
                        total=n_regions,
                        extra={"region": region, "level": self.config.level, "task": self.config.task},
                    )
            else:
                self.ctx.log(f"Running {n_regions} regions in parallel with {max_workers} CPU workers", stage="preprocess")
                done_count = 0
                with ProcessPoolExecutor(max_workers=max_workers) as pool:
                    fut_map = {
                        pool.submit(_run_region_worker, self.config, self.ctx.run_dir, region, idx, force): region
                        for idx, region in enumerate(self.config.regions)
                    }
                    for fut in as_completed(fut_map):
                        region = fut_map[fut]
                        try:
                            ckpt, n_rows, elapsed, status = fut.result()
                            summary[region] = n_rows
                            self.ctx.update_manifest(
                                region,
                                {
                                    "status": status,
                                    "rows": n_rows,
                                    "size_bytes": ckpt.stat().st_size,
                                    "seconds": elapsed,
                                    "completed_at": utc_now(),
                                },
                            )
                            self.ctx.log(
                                f"{region}: {status} ({n_rows:,} rows, {elapsed}s)",
                                stage="preprocess",
                            )
                        except Exception as exc:
                            self.ctx.record_failure(region, exc, stage="preprocess")
                            raise
                        done_count += 1
                        bar.set_postfix_str(region)
                        bar.update(1)
                        self.ctx.update_progress(
                            stage="preprocess",
                            completed=done_count,
                            total=n_regions,
                            extra={"region": region, "level": self.config.level, "task": self.config.task},
                        )
            bar.close()
            if self.sampler.requires_country_pass:
                self._apply_country_balance_pass(summary)
            self.ctx.mark_done(
                {
                    "level": self.config.level,
                    "task": self.config.task,
                    "balance_strategy": self.config.balance_strategy,
                    "use_rings": self.config.use_rings,
                    "regions": summary,
                    "total_rows": sum(summary.values()),
                    "manifest": str(self.ctx.run_dir / "manifest.csv"),
                }
            )
            return self.ctx.run_dir

    def _apply_country_balance_pass(self, summary: dict[str, int]) -> None:
        """Apply global 1:1 country-level balancing across all region parquets and rewrite `bal` atomically."""
        self.ctx.log("Applying country-level 1:1 tile balance across all regions", stage="preprocess")
        meta_parts: list[pd.DataFrame] = []
        offsets: dict[str, tuple[int, int]] = {}
        cursor = 0
        for region in self.config.regions:
            ckpt = self.region_checkpoint(region)
            m = pd.read_parquet(ckpt, columns=["region", "tc", "bal"])
            meta_parts.append(m)
            offsets[region] = (cursor, cursor + len(m))
            cursor += len(m)
        pooled = pd.concat(meta_parts, ignore_index=True)
        country_bal = self.sampler.balance_country_tiles(pooled)
        # Preserve empty tiles (if 3-way) while replacing res/nres `bal` flags with the country-balanced mask
        is_empty = (pooled["tc"] == "empty").to_numpy()
        final_bal = np.where(is_empty, pooled["bal"].to_numpy(dtype=bool), country_bal)

        for region in self.config.regions:
            lo, hi = offsets[region]
            ckpt = self.region_checkpoint(region)
            df = pd.read_parquet(ckpt)
            df["bal"] = final_bal[lo:hi]
            tmp = ckpt.with_suffix(".tmp.parquet")
            df.to_parquet(tmp, index=False)
            tmp.replace(ckpt)
            summary[region] = int(df["bal"].sum())
        self.ctx.log(
            f"Country balance complete: {int(country_bal.sum()):,} balanced res/nres tiles across {len(self.config.regions)} regions",
            stage="preprocess",
        )


def _run_region_worker(
    config: PipelineConfig,
    run_dir: Path,
    region: str,
    region_idx: int,
    force: bool,
) -> tuple[Path, int, float, str]:
    """Isolated worker for parallel per-region preprocessing."""
    t0 = time.time()
    pipe = PreprocessingPipeline(config, run_dir=run_dir)
    ckpt = pipe.region_checkpoint(region)
    if not force and ckpt.exists():
        n_rows = len(pd.read_parquet(ckpt, columns=["region"]))
        return ckpt, n_rows, 0.0, "skipped_cached"
    ckpt = pipe.run_region(region, region_idx=region_idx, force=force, emit_ctx=False)
    n_rows = len(pd.read_parquet(ckpt, columns=["region"]))
    return ckpt, n_rows, round(time.time() - t0, 1), "done"
