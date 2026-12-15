"""Model inputs (centre AE, 384 rings, 10 S2 tile features) at the tiles of a frozen target cohort.

Model-independent, so computed once per cohort and cached in
`pipeline_data/preprocessed/target_features/<cohort>/<region>.parquet` (atomic, reused on relaunch).
"""
from __future__ import annotations

import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ae_landuse.config import AE_BANDS, PathsConfig, PipelineConfig
from ae_landuse.eval import target_cohort


def features_dir(paths: PathsConfig, cohort_dir: Path, level: str = "tile") -> Path:
    """tile: target_features/<cohort>; footprint: target_features/<cohort>__footprint (see target_footprint).
    Non-default embeddings append __<embedding> (e.g. <cohort>__olmoearth): the tables hold embedding columns."""
    from ae_landuse.embeddings import DEFAULT_EMBEDDING

    name = Path(cohort_dir).name + ("" if level == "tile" else f"__{level}")
    if paths.embedding not in (None, DEFAULT_EMBEDDING):
        name += f"__{paths.embedding}"
    return paths.data_root / "preprocessed" / "target_features" / name


def feature_cfg(regions: tuple[str, ...], paths: PathsConfig, level: str = "tile", use_rings: bool = True,
                s2_level: str | None = None, use_s2: bool = True) -> PipelineConfig:
    return PipelineConfig(level=level, task="2way", balance_strategy="tile_balance", regions=regions, use_rings=use_rings,
                          paths=paths, s2_level=s2_level if s2_level != level else None, use_s2=use_s2)


def model_feature_cfg(regions: tuple[str, ...], paths: PathsConfig, payload: dict) -> PipelineConfig:
    """The side-feature config a saved model was trained with (models before an option get its default)."""
    level = payload.get("level", "tile")
    return feature_cfg(regions, paths, level, use_rings=bool(payload.get("use_rings", True)),
                       s2_level=payload.get("s2_level") or level, use_s2=bool(payload.get("use_s2", True)))


def read_region(feat_dir: Path, tile_dir: Path, region: str, columns: list[str], split: str | None = None) -> pd.DataFrame:
    """Columns of one region's feature table; columns the table lacks (tile-level S2 in a footprint table) are joined
    from the tile-level table of the same cohort on tile_id (identical tiles). Raises if any row fails to match."""
    import pyarrow.parquet as pq

    filt = [("split", "==", split)] if split else None
    have = set(pq.read_schema(Path(feat_dir) / f"{region}.parquet").names)
    missing = [c for c in columns if c not in have]
    main = list(dict.fromkeys([c for c in columns if c in have] + (["tile_id"] if missing else [])))
    df = pd.read_parquet(Path(feat_dir) / f"{region}.parquet", columns=main, filters=filt)
    if missing:
        t = pd.read_parquet(Path(tile_dir) / f"{region}.parquet", columns=["tile_id", *missing], filters=filt)
        df = df.merge(t, on="tile_id", how="left", validate="one_to_one", indicator=True)
        if (df["_merge"] != "both").any():
            raise RuntimeError(f"{region}: {int((df['_merge'] != 'both').sum())} tiles missing from {tile_dir}")
        df = df.drop(columns="_merge")
    return df[list(dict.fromkeys(columns))]


def _atomic_parquet(df: pd.DataFrame, dst: Path) -> None:
    tmp = dst.with_suffix(".tmp.parquet")
    df.to_parquet(tmp, index=False)
    tmp.replace(dst)


def compute_region(tiles: pd.DataFrame, region: str, paths: PathsConfig, ring_threads: int = 4) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Feature frame for `tiles` (one region; columns region/utm_x/utm_y/...), row order preserved."""
    import rasterio
    from pyproj import Transformer

    from ae_landuse.fetch.alphaearth import dequantize_aef
    from ae_landuse.preprocessing.rings import RingFeatureExtractor
    from ae_landuse.s2.tile import TileS2Extractor

    from ae_landuse.eval import chip_source

    if chip_source.is_chipped(paths, region):
        return compute_region_chips(tiles, region, paths)
    t0 = time.time()
    tiles = tiles.reset_index(drop=True)
    with rasterio.open(paths.ae_rasters_dir / f"{region}.tif") as src:
        ae_crs, tr = src.crs, src.transform
        raw = src.read()
    rows = ((tr.f - tiles["utm_y"].to_numpy()) // 10).astype(int)
    cols = ((tiles["utm_x"].to_numpy() - tr.c) // 10).astype(int)
    if rows.min() < 0 or cols.min() < 0 or rows.max() >= raw.shape[1] or cols.max() >= raw.shape[2]:
        raise RuntimeError(f"{region}: tiles outside the AE raster")
    ae = pd.DataFrame(dequantize_aef(raw[:, rows, cols]).T.astype(np.float32), columns=list(AE_BANDS))
    rings = RingFeatureExtractor().extract_from_raw(raw, rows, cols, threads=ring_threads)
    del raw
    t_rings = time.time()

    # S2: reproject tile centres into the mosaic's CRS when it differs (e.g. Ahmedabad: AE UTM 43, S2 UTM 42).
    s2x = TileS2Extractor(paths.s2_mosaics_dir)
    with rasterio.open(s2x.mosaic_path(region)) as ds:
        s2_raw = ds.read().astype(np.float32)
        s2_tr, s2_crs = ds.transform, ds.crs
    ux, uy = tiles["utm_x"].to_numpy(np.float64), tiles["utm_y"].to_numpy(np.float64)
    reprojected = s2_crs != ae_crs
    if reprojected:
        ux, uy = Transformer.from_crs(ae_crs, s2_crs, always_xy=True).transform(ux, uy)
    s2_cols = np.floor((ux - s2_tr.c) / 10.0).astype(int)
    s2_rows = np.floor((s2_tr.f - uy) / 10.0).astype(int)
    r = getattr(s2x, "window_radius_px", 2)
    ok = (s2_rows >= r) & (s2_rows < s2_raw.shape[1] - r) & (s2_cols >= r) & (s2_cols < s2_raw.shape[2] - r)
    if not ok.all():
        raise RuntimeError(f"{region}: {int((~ok).sum())} tiles fall outside the S2 mosaic")
    s2 = s2x.extract_from_array(s2_raw, rows=s2_rows, cols=s2_cols).reset_index(drop=True)
    del s2_raw

    feats = pd.concat([tiles, ae, s2, rings], axis=1)
    missing = [c for c in feature_cfg((region,), paths).side_columns if c not in feats.columns]
    if missing:
        raise RuntimeError(f"{region}: missing side columns {missing[:5]}")
    return feats, {"region": region, "n": len(feats), "s2_reprojected": bool(reprojected),
                   "sec_ae_rings": round(t_rings - t0, 1), "sec_total": round(time.time() - t0, 1)}


def compute_region_chips(tiles: pd.DataFrame, region: str, paths: PathsConfig) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Same features as `compute_region`, chip by chip (AE + S2 chips share the region-CRS 10 m grid).

    Rings use the chip as the image: every tile is >= 300 m inside its chip, so the 200 m rings never reach
    the chip border and match a full-raster computation exactly.
    """
    from ae_landuse.eval import chip_source
    from ae_landuse.fetch.alphaearth import dequantize_aef
    from ae_landuse.preprocessing.rings import RingFeatureExtractor
    from ae_landuse.s2.tile import TileS2Extractor

    t0 = time.time()
    tiles = tiles.reset_index(drop=True)
    meta = chip_source.chip_meta(paths, region)
    idx, rows, cols = chip_source.locate(meta, tiles, region)
    ringx = RingFeatureExtractor()
    s2x = TileS2Extractor(paths.s2_mosaics_dir)
    parts, order = [], []
    for j in np.unique(idx):
        m = np.flatnonzero(idx == j)
        cid = meta.chip_id.iloc[j]
        raw = chip_source.load_chip(paths, region, cid, paths.chip_kind)
        s2 = chip_source.load_chip(paths, region, cid, "s2").astype(np.float32)
        r, c = rows[m], cols[m]
        ae = pd.DataFrame(dequantize_aef(raw[:, r, c]).T.astype(np.float32), columns=list(AE_BANDS))
        rings = ringx.extract_from_raw(raw, r, c, threads=1)
        s2f = s2x.extract_from_array(s2, rows=r, cols=c).reset_index(drop=True)
        parts.append(pd.concat([ae, s2f, rings], axis=1))
        order.append(m)
    feats = pd.concat(parts, ignore_index=True)
    feats.index = np.concatenate(order)
    feats = pd.concat([tiles, feats.sort_index().reset_index(drop=True)], axis=1)
    missing = [c for c in feature_cfg((region,), paths).side_columns if c not in feats.columns]
    if missing:
        raise RuntimeError(f"{region}: missing side columns {missing[:5]}")
    return feats, {"region": region, "n": len(feats), "chips": int(len(np.unique(idx))), "s2_reprojected": False,
                   "sec_total": round(time.time() - t0, 1)}


def _region_job(cohort_dir: str, region: str, out_path: str, paths: PathsConfig, ring_threads: int,
                seed_from: str | None) -> dict[str, Any]:
    out = Path(out_path)
    if out.exists():
        return {"region": region, "status": "cached", "n": len(pd.read_parquet(out, columns=["region"]))}
    cohort = target_cohort.load(Path(cohort_dir))
    tiles = cohort[cohort["region"] == region].reset_index(drop=True)
    keys = ["region", "utm_x", "utm_y"]
    if seed_from:
        # Reuse an earlier feature table computed at a superset of these tiles (same extractors).
        src = pd.read_parquet(Path(seed_from) / f"{region}.parquet")
        need = [c for c in src.columns if c not in tiles.columns or c in keys]
        feats = tiles.merge(src[need], on=keys, how="left", validate="one_to_one")
        if not feats[list(AE_BANDS)].notna().all().all():
            raise RuntimeError(f"{region}: seed features at {seed_from} do not cover the cohort")
        _atomic_parquet(feats, out)
        return {"region": region, "status": "seeded", "n": len(feats), "seed_from": seed_from}
    feats, info = compute_region(tiles, region, paths, ring_threads)
    _atomic_parquet(feats, out)
    return {**info, "status": "done"}


def build(cohort_dir: Path, paths: PathsConfig, workers: int = 4, ring_threads: int = 4,
          seed_from: Path | None = None, log=print) -> Path:
    """Compute (or reuse) per-region features for every cohort tile; returns the features directory."""
    meta = target_cohort.load_meta(cohort_dir)
    regions = tuple(meta["spec"]["regions"])
    out_dir = features_dir(paths, cohort_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    from ae_landuse.embeddings import DEFAULT_EMBEDDING, check_same, marker_embedding, write_marker

    if seed_from is not None:  # never seed one embedding's table from another's
        check_same(f"seed features {seed_from}", marker_embedding(Path(seed_from)), paths.embedding)
    if paths.embedding != DEFAULT_EMBEDDING and not (out_dir / "embedding.json").exists():
        write_marker(out_dir, paths.embedding)
    todo = [r for r in regions if not (out_dir / f"{r}.parquet").exists()]
    if todo:
        with ProcessPoolExecutor(max_workers=max(1, min(workers, len(todo))), mp_context=mp.get_context("spawn")) as pool:
            futs = {pool.submit(_region_job, str(cohort_dir), r, str(out_dir / f"{r}.parquet"), paths, ring_threads,
                                str(seed_from) if seed_from else None): r for r in todo}
            for fut in as_completed(futs):
                log(f"[target_features] {futs[fut]}: {fut.result()}")
    return out_dir


def load(features_dir_: Path, regions: tuple[str, ...], split: str | None = None, columns: list[str] | None = None) -> pd.DataFrame:
    filt = [("split", "==", split)] if split else None
    return pd.concat([pd.read_parquet(Path(features_dir_) / f"{r}.parquet", columns=columns, filters=filt) for r in regions],
                     ignore_index=True)
