"""GHSL 2-way and 3-way baseline pipeline on Mollweide 10m tiles with tqdm + submit-job observability."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyproj
import rasterio
from tqdm.auto import tqdm

from ae_landuse.config import MOLLWEIDE_CRS, PipelineConfig
from ae_landuse.run_context import RunContext
from ae_landuse.training.metrics import Evaluator


def raw_to_soft(bu_raw: np.ndarray, nres_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert raw GHS-BUILT-S (0-100, 255=nodata) + NRES (0/1, 255=nodata) to (pr, pn, valid)."""
    bu = bu_raw.astype(np.float64)
    nres = nres_raw.astype(np.float64)
    valid = (bu != 255) & (nres != 255)
    bu_frac = np.clip(bu / 100.0, 0.0, 1.0)
    is_nres = nres == 1
    pr = np.where(valid, np.where(is_nres, 0.0, bu_frac), np.nan)
    pn = np.where(valid, np.where(is_nres, bu_frac, 0.0), np.nan)
    return pr, pn, valid


@dataclass
class DualGHSLMosaic:
    """Context-managed handle over local GHS-BUILT-S and GHS-BUILT-S-NRES GeoTIFF tiles."""

    s_ds: list[Any]
    nres_ds: list[Any]

    @classmethod
    def open(cls, built_s_dir: Path, nres_dir: Path) -> "DualGHSLMosaic":
        s_paths = sorted(Path(built_s_dir).glob("GHS_BUILT_S_E2018_*.tif"))
        nres_paths = sorted(Path(nres_dir).glob("GHS_BUILT_S_NRES_E2018_*.tif"))
        if not s_paths or not nres_paths:
            raise FileNotFoundError(f"Missing GHSL tiles under {built_s_dir} / {nres_dir}")
        if len(s_paths) != len(nres_paths):
            raise RuntimeError(f"GHSL tile count mismatch: S={len(s_paths)}, NRES={len(nres_paths)}")
        return cls(
            s_ds=[rasterio.open(p) for p in s_paths],
            nres_ds=[rasterio.open(p) for p in nres_paths],
        )

    def close(self) -> None:
        for ds in self.s_ds + self.nres_ds:
            ds.close()

    def __enter__(self) -> "DualGHSLMosaic":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def sample_points(self, mx: np.ndarray, my: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sample GHSL (pr, pn, valid) at Mollweide (mx, my) coordinates."""
        pr = np.full(len(mx), np.nan, dtype=np.float64)
        pn = np.full(len(mx), np.nan, dtype=np.float64)
        valid = np.zeros(len(mx), dtype=bool)
        for ds_s, ds_n in zip(self.s_ds, self.nres_ds):
            b = ds_s.bounds
            hit = (mx >= b.left) & (mx < b.right) & (my >= b.bottom) & (my < b.top) & (~valid)
            if not hit.any():
                continue
            coords = list(zip(mx[hit], my[hit]))
            s_vals = np.array([v[0] for v in ds_s.sample(coords)])
            n_vals = np.array([v[0] for v in ds_n.sample(coords)])
            p_r, p_n, ok = raw_to_soft(s_vals, n_vals)
            idx = np.nonzero(hit)[0]
            pr[idx[ok]] = p_r[ok]
            pn[idx[ok]] = p_n[ok]
            valid[idx[ok]] = True
        return pr, pn, valid


class GHSLPipeline:
    """Evaluates GHSL baseline on preprocessed tiles (2-way or 3-way) and saves observable artifacts."""

    def __init__(self, config: PipelineConfig, run_dir: Path | None = None) -> None:
        self.config = config
        self.paths = config.paths.resolved()
        self.evaluator = Evaluator(task=config.task)
        base_out = self.paths.outputs_dir / f"ghsl_{config.task}"
        self.ctx = RunContext(
            base_dir=base_out,
            run_dir=run_dir,
            launch_meta={"task": config.task, "regions": ",".join(config.regions)},
        )

    def evaluate_preprocessed(self, preprocess_dir: Path) -> tuple[dict[str, Any], pd.DataFrame]:
        """Sample GHSL at the preprocessed tile centres and compute per-city + pooled metrics."""
        ckpt_dir = Path(preprocess_dir) / "checkpoints"
        frames: list[pd.DataFrame] = []

        with self.ctx, DualGHSLMosaic.open(self.paths.ghsl_built_s_dir, self.paths.ghsl_nres_dir) as mosaic:
            bar = tqdm(
                enumerate(self.config.regions, start=1),
                total=len(self.config.regions),
                desc=f"GHSL eval ({self.config.task})",
                unit="region",
                dynamic_ncols=True,
            )
            self.ctx.update_progress(stage="ghsl", completed=0, total=len(self.config.regions))
            for idx, region in bar:
                bar.set_postfix_str(region)
                filters = [("bal", "==", True)]
                if self.config.task == "2way":
                    filters.append(("tc", "in", ["res", "nres"]))
                tiles = pd.read_parquet(
                    ckpt_dir / f"{region}.parquet",
                    columns=["region", "utm_x", "utm_y", "tc", "tr", "tn", "bal"],
                    filters=filters,
                ).drop(columns=["bal"])
                with rasterio.open(self.paths.ae_rasters_dir / f"{region}.tif") as src:
                    crs = str(src.crs)
                tr = pyproj.Transformer.from_crs(crs, MOLLWEIDE_CRS, always_xy=True)
                mx, my = tr.transform(tiles["utm_x"].to_numpy(np.float64), tiles["utm_y"].to_numpy(np.float64))
                pr, pn, ok = mosaic.sample_points(mx, my)
                sub = tiles.loc[ok].copy()
                sub["pr"] = pr[ok].astype(np.float32)
                sub["pn"] = pn[ok].astype(np.float32)
                frames.append(sub)
                self.ctx.log(f"GHSL {region}: {int(ok.sum()):,}/{len(tiles):,} valid tiles", stage="ghsl")
                self.ctx.update_progress(stage="ghsl", completed=idx, total=len(self.config.regions), extra={"region": region})
            bar.close()
            preds = pd.concat(frames, ignore_index=True)
            return self._save_results(preds)

    def sample_frame(self, tiles: pd.DataFrame) -> pd.DataFrame:
        """GHSL 2-way shares (pr, pn) at arbitrary tile centres (region, utm_x, utm_y); NaN where GHSL has no data.

        Row order and count are preserved (no tiles dropped), so coverage can be reported on frozen cohorts.
        """
        out = tiles.copy()
        out["pr"] = np.nan
        out["pn"] = np.nan
        with DualGHSLMosaic.open(self.paths.ghsl_built_s_dir, self.paths.ghsl_nres_dir) as mosaic:
            from ae_landuse.eval.chip_source import region_crs

            for region, idx in out.groupby("region", sort=True).groups.items():
                crs = region_crs(self.paths, region)  # AE raster CRS, or the chip grid CRS for chipped regions
                tr = pyproj.Transformer.from_crs(crs, MOLLWEIDE_CRS, always_xy=True)
                mx, my = tr.transform(out.loc[idx, "utm_x"].to_numpy(np.float64), out.loc[idx, "utm_y"].to_numpy(np.float64))
                pr, pn, ok = mosaic.sample_points(mx, my)
                out.loc[idx, "pr"] = np.where(ok, pr, np.nan).astype(np.float32)
                out.loc[idx, "pn"] = np.where(ok, pn, np.nan).astype(np.float32)
        return out

    def evaluate_table(self, ghsl_tiles: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
        """Score an already-assembled GHSL DataFrame containing (region, tc, tr, tn, pr, pn)."""
        with self.ctx:
            keep_classes = set(self.evaluator.labels)
            sub = ghsl_tiles[
                ghsl_tiles["tc"].isin(keep_classes) & ghsl_tiles["pr"].notna() & ghsl_tiles["pn"].notna()
            ].copy()
            return self._save_results(sub)

    def _save_results(self, preds: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
        pooled, per_city = self.evaluator.score_frame(preds)
        tmp_p = self.ctx.run_dir / "preds.tmp.parquet"
        preds.to_parquet(tmp_p, index=False)
        tmp_p.replace(self.ctx.run_dir / "preds.parquet")
        per_city.to_csv(self.ctx.run_dir / "per_city.csv", index=False)
        self.ctx.mark_done({"pooled": pooled, "per_city": per_city.to_dict(orient="records")})
        self.ctx.log(
            f"GHSL {self.config.task} pooled: acc={pooled['acc']:.3f} F1={pooled['macro_f1']:.3f} MAE={pooled['mae_mean']:.4f}",
            stage="ghsl",
        )
        return pooled, per_city
