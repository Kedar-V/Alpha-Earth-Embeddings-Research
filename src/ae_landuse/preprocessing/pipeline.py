"""Unified preprocessing pipeline shared by 2-way/3-way and footprint/tile modes."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from ae_landuse.config import AE_BANDS, PipelineConfig, US_REGIONS
from ae_landuse.fetch.alphaearth import dequantize_aef
from ae_landuse.preprocessing.empty_sampler import EmptyTileSampler
from ae_landuse.preprocessing.labels import LabelBuilder
from ae_landuse.preprocessing.rings import RingFeatureExtractor
from ae_landuse.run_context import RunContext
from ae_landuse.s2.base import BaseS2Extractor
from ae_landuse.s2.footprint import FootprintS2Extractor
from ae_landuse.s2.tile import TileS2Extractor


class PreprocessingPipeline:
    """Shared preprocessing orchestrator parameterized by `level` (footprint|tile) and `task` (2way|3way)."""

    def __init__(self, config: PipelineConfig, run_dir: Path | None = None) -> None:
        self.config = config
        self.paths = config.paths.resolved()
        self.label_builder = LabelBuilder(seed=config.seed)
        self.ring_extractor = RingFeatureExtractor() if config.use_rings else None
        self.empty_sampler = EmptyTileSampler(seed=config.seed) if config.task == "3way" else None
        self.s2_extractor: BaseS2Extractor = (
            FootprintS2Extractor(self.paths.s2_mosaics_dir)
            if config.level == "footprint"
            else TileS2Extractor(self.paths.s2_mosaics_dir)
        )
        base_out = self.paths.outputs_dir / f"preprocess_{config.level}_{config.task}"
        self.ctx = RunContext(base_dir=base_out, run_dir=run_dir)
        self.ckpt_dir = self.ctx.run_dir / "checkpoints"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

    def region_checkpoint(self, region: str) -> Path:
        return self.ckpt_dir / f"{region}.parquet"

    def bid_raster_path(self, region: str) -> Path:
        return self.ckpt_dir / f"{region}_bid.npy"

    def run_region(self, region: str, region_idx: int = 0, force: bool = False) -> Path:
        ckpt = self.region_checkpoint(region)
        if not force and ckpt.exists():
            self.ctx.log(f"{region}: reusing checkpoint {ckpt.name}", stage="preprocess")
            return ckpt

        ovt_path = self.paths.overture_dir / f"{region}.parquet"
        ae_path = self.paths.ae_rasters_dir / f"{region}.tif"

        tiles, buildings, bid_raster = self.label_builder.build_region(region, ovt_path, ae_path)
        tiles = tiles[tiles["bal"]].reset_index(drop=True)

        if self.config.level == "footprint":
            np.save(self.bid_raster_path(region), bid_raster)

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
        ae_float = dequantize_aef(raw)
        ae_df = pd.DataFrame(ae_float[:, rows, cols].T.astype(np.float32), columns=list(AE_BANDS))

        parts = [tiles.reset_index(drop=True), ae_df]
        if self.ring_extractor is not None:
            parts.append(self.ring_extractor.extract(ae_float, rows=rows, cols=cols))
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
        self.ctx.log(
            f"{region}: saved {len(out):,} rows ({self.config.level}/{self.config.task}, rings={self.config.use_rings})",
            stage="preprocess",
        )
        return ckpt

    def run(self, force: bool = False) -> Path:
        """Run preprocessing across all configured regions and return the run directory."""
        summary: dict[str, int] = {}
        try:
            for idx, region in enumerate(self.config.regions):
                ckpt = self.run_region(region, region_idx=idx, force=force)
                summary[region] = len(pd.read_parquet(ckpt, columns=["region"]))
                self.ctx.update_progress(
                    stage="preprocess",
                    completed=idx + 1,
                    total=len(self.config.regions),
                    extra={"region": region, "level": self.config.level, "task": self.config.task},
                )
            self.ctx.mark_done(
                {
                    "level": self.config.level,
                    "task": self.config.task,
                    "use_rings": self.config.use_rings,
                    "regions": summary,
                    "total_rows": sum(summary.values()),
                }
            )
            return self.ctx.run_dir
        except Exception as exc:
            self.ctx.mark_failed(exc)
            raise
