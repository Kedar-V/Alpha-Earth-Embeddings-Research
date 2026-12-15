"""Footprint-level model inputs at the tiles of a frozen target cohort.

Footprint level = tile level with two changes (same as `preprocess --level footprint` for the source domain):
  * S2 features are the 16 per-building chip features (S2_FOOTPRINT_COLS) of the tile's building, and
  * the ViT patch mask keeps only that building's pixels (building-ID raster == tile's `bidx`).

AE centre bands and the 384 ring features do not depend on the level, so they are copied from the cohort's
tile-level feature tables (`target_features`), which must exist. Everything here is model-independent and cached:

  pipeline_data/preprocessed/target_features/<cohort>__footprint/
      <region>.parquet          tile features + bidx + S2_FOOTPRINT_COLS (row order = tile-level table)
      <region>_bid.npy          building-ID raster on the AE grid           (raster regions)
      <region>_bidchips.npy     building-ID rasters, one per chip (N, S, S) (chipped regions; chips.parquet order)
      <region>_buildings.parquet  the labelled buildings that `bidx` indexes

Target tiles touch a labelled building with >= 15 % cover (the cohort rule), so a tile's centre is not always
inside a building. Each tile gets the building it overlaps most (`bidx`); the mask is the centre-inside
rasterisation of all labelled buildings, the same rule as the source-domain LabelBuilder.
"""
from __future__ import annotations

import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ae_landuse.config import S2_FOOTPRINT_COLS, S2_TILE_COLS, PathsConfig
from ae_landuse.eval import target_cohort

TILE_M = 10.0


def buildings_path(paths: PathsConfig, region: str) -> Path:
    return paths.data_root / "preprocessed" / "expanded_boxes" / "overture" / f"{region}.parquet"


def load_buildings(overture_parquet: Path, crs: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Labelled buildings (index = bidx) with wkt (EPSG:4326), area, compactness, y_res; plus geoms in `crs`."""
    import pyproj
    import shapely

    from ae_landuse.preprocessing.labels import map_overture_class

    ovt = pd.read_parquet(overture_parquet).drop_duplicates("id").reset_index(drop=True)
    y = np.array([map_overture_class(c)[1] for c in ovt["class"]], dtype=float)
    b = ovt.loc[~np.isnan(y), ["id", "wkt"]].reset_index(drop=True)
    b["y_res"] = y[~np.isnan(y)].astype(np.int8)
    tr = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    geoms = shapely.transform(shapely.from_wkt(b["wkt"].to_numpy()),
                              lambda xy: np.column_stack(tr.transform(xy[:, 0], xy[:, 1])))
    b["area"] = shapely.area(geoms)
    perim = shapely.length(geoms)
    b["compactness"] = np.where(perim > 0, 4.0 * np.pi * b["area"] / (perim * perim + 1e-12), np.nan)
    return b, geoms


def assign_bidx(utm_x: np.ndarray, utm_y: np.ndarray, geoms: np.ndarray) -> np.ndarray:
    """Index of the building with the largest overlap with each 10 m tile box (-1 if none)."""
    import shapely

    boxes = shapely.box(utm_x - 5.0, utm_y - 5.0, utm_x + 5.0, utm_y + 5.0)
    ti, gi = shapely.STRtree(geoms).query(boxes, predicate="intersects")
    out = np.full(len(boxes), -1, dtype=np.int64)
    if len(ti) == 0:
        return out
    area = shapely.area(shapely.intersection(boxes[ti], geoms[gi]))
    order = np.lexsort((gi, -area, ti))  # per tile: largest overlap first, then lowest building index
    ti, gi, area = ti[order], gi[order], area[order]
    first = np.r_[True, ti[1:] != ti[:-1]]
    keep = first & (area > 0)  # the first row of each tile is its largest overlap
    out[ti[keep]] = gi[keep]
    return out


def rasterize_bid(geoms: np.ndarray, transform, shape: tuple[int, int], subset: np.ndarray | None = None) -> np.ndarray:
    """Building-ID raster (int32, -1 = no building), centre-inside rule, later index wins (as LabelBuilder)."""
    import rasterio.features

    idx = np.arange(len(geoms)) if subset is None else np.sort(subset)
    if len(idx) == 0:
        return np.full(shape, -1, dtype=np.int32)
    return rasterio.features.rasterize(zip(geoms[idx], idx.tolist()), out_shape=shape, transform=transform,
                                       fill=-1, dtype="int32")


def _s2_frame(rows: dict[int, dict[str, float]], bidx: np.ndarray) -> pd.DataFrame:
    per_b = pd.DataFrame.from_dict(rows, orient="index")[list(S2_FOOTPRINT_COLS)].astype(np.float32)
    return per_b.reindex(bidx).reset_index(drop=True)


def footprint_parts(tiles: pd.DataFrame, region: str, paths: PathsConfig, out_dir: Path,
                    overture_parquet: Path | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """(frame with bidx + S2_FOOTPRINT_COLS in `tiles` row order, info). Writes the bid raster(s) + buildings."""
    import rasterio
    from rasterio.io import MemoryFile
    from rasterio.transform import from_origin
    import shapely

    from ae_landuse.eval import chip_source
    from ae_landuse.s2.footprint import building_features
    from ae_landuse.s2.tile import TileS2Extractor

    t0 = time.time()
    crs = chip_source.region_crs(paths, region)
    b, geoms = load_buildings(overture_parquet or buildings_path(paths, region), crs)
    ux, uy = tiles["utm_x"].to_numpy(np.float64), tiles["utm_y"].to_numpy(np.float64)
    bidx = assign_bidx(ux, uy, geoms)
    if (bidx < 0).any():
        raise RuntimeError(f"{region}: {int((bidx < 0).sum())} tiles touch no labelled building")
    out_dir = Path(out_dir)
    b[["id", "wkt", "y_res", "area", "compactness"]].to_parquet(out_dir / f"{region}_buildings.parquet")

    if not chip_source.is_chipped(paths, region):
        with rasterio.open(paths.ae_rasters_dir / f"{region}.tif") as src:
            bid = rasterize_bid(geoms, src.transform, (src.height, src.width))
            rows_ = ((src.transform.f - uy) // TILE_M).astype(int)
            cols_ = ((ux - src.transform.c) // TILE_M).astype(int)
        tmp = out_dir / f"{region}_bid.tmp.npy"
        np.save(tmp, bid)
        tmp.replace(out_dir / f"{region}_bid.npy")
        with rasterio.open(TileS2Extractor(paths.s2_mosaics_dir).mosaic_path(region)) as ds:
            rows = building_features(ds, b, np.unique(bidx), label=region)
        s2 = _s2_frame(rows, bidx)
        centre_in = float((bid[rows_, cols_] == bidx).mean())
        n_chips = 0
    else:
        meta = chip_source.chip_meta(paths, region)
        idx, rows_, cols_ = chip_source.locate(meta, tiles, region)
        S = int(meta["size_px"].iloc[0])
        chip_boxes = shapely.box(meta.x0, meta.y1 - S * TILE_M, meta.x0 + S * TILE_M, meta.y1)
        ci, gi = shapely.STRtree(geoms).query(chip_boxes, predicate="intersects")
        by_chip = pd.Series(gi).groupby(ci).apply(np.asarray).to_dict()
        bid_stack = np.full((len(meta), S, S), -1, dtype=np.int32)
        s2 = pd.DataFrame(index=np.arange(len(tiles)), columns=list(S2_FOOTPRINT_COLS), dtype=np.float32)
        for j in range(len(meta)):
            sub = by_chip.get(j, np.empty(0, dtype=np.int64))
            tr = from_origin(float(meta.x0.iloc[j]), float(meta.y1.iloc[j]), TILE_M, TILE_M)
            bid_stack[j] = rasterize_bid(geoms, tr, (S, S), subset=sub)
            m = np.flatnonzero(idx == j)
            if len(m) == 0:
                continue
            arr = chip_source.load_chip(paths, region, meta.chip_id.iloc[j], "s2")
            with MemoryFile() as mf, mf.open(driver="GTiff", height=S, width=S, count=arr.shape[0], dtype=arr.dtype,
                                             crs=crs, transform=tr, nodata=0) as ds:
                ds.write(arr)
                rows = building_features(ds, b, np.unique(bidx[m]))
            s2.iloc[m] = _s2_frame(rows, bidx[m]).to_numpy()
        tmp = out_dir / f"{region}_bidchips.tmp.npy"
        np.save(tmp, bid_stack)
        tmp.replace(out_dir / f"{region}_bidchips.npy")
        s2 = s2.astype(np.float32)
        centre_in = float((bid_stack[idx, rows_, cols_] == bidx).mean())
        n_chips = int(len(np.unique(idx)))
    out = pd.concat([pd.DataFrame({"bidx": bidx}), s2], axis=1)
    return out, {"region": region, "n": len(out), "buildings": int(len(np.unique(bidx))), "chips": n_chips,
                 "centre_in_own_building": round(centre_in, 4), "s2_ok": round(float(out["s2_ok"].mean()), 4),
                 "sec": round(time.time() - t0, 1)}


def _region_job(tile_feat_path: str, out_path: str, region: str, paths: PathsConfig) -> dict[str, Any]:
    out = Path(out_path)
    if out.exists():
        return {"region": region, "status": "cached"}
    tiles = pd.read_parquet(tile_feat_path)
    parts, info = footprint_parts(tiles, region, paths, out.parent)
    feats = pd.concat([tiles.drop(columns=[c for c in S2_TILE_COLS if c in tiles.columns]).reset_index(drop=True), parts],
                      axis=1)
    tmp = out.with_suffix(".tmp.parquet")
    feats.to_parquet(tmp, index=False)
    tmp.replace(out)
    return {**info, "status": "done"}


def from_prep(tile_feat_path: Path, out_path: Path, region: str, prep_dir: Path) -> dict[str, Any]:
    """Footprint features for a cohort built from SOURCE tiles (cohort spec tiles_source): bidx + per-building S2 and
    the building-ID raster are copied from the source footprint preprocessing run, i.e. exactly what training used."""
    import shutil

    out = Path(out_path)
    if out.exists():
        return {"region": region, "status": "cached"}
    tiles = pd.read_parquet(tile_feat_path)
    ck = Path(prep_dir) / "checkpoints"
    src = pd.read_parquet(ck / f"{region}.parquet", columns=["utm_x", "utm_y", "bidx", *S2_FOOTPRINT_COLS])
    src = src.drop_duplicates(["utm_x", "utm_y"])
    m = tiles[["utm_x", "utm_y"]].merge(src, on=["utm_x", "utm_y"], how="left", validate="one_to_one")
    if m["bidx"].isna().any():
        raise RuntimeError(f"{region}: {int(m['bidx'].isna().sum())} cohort tiles missing from {ck / (region + '.parquet')}")
    parts = m.drop(columns=["utm_x", "utm_y"]).astype({"bidx": np.int64})
    feats = pd.concat([tiles.drop(columns=[c for c in S2_TILE_COLS if c in tiles.columns]).reset_index(drop=True),
                       parts.reset_index(drop=True)], axis=1)
    tmp = out.with_name(f"{region}_bid.tmp.npy")
    shutil.copyfile(ck / f"{region}_bid.npy", tmp)
    tmp.replace(out.with_name(f"{region}_bid.npy"))
    tmp = out.with_suffix(".tmp.parquet")
    feats.to_parquet(tmp, index=False)
    tmp.replace(out)
    return {"region": region, "n": len(feats), "source": str(ck), "status": "done"}


def build(cohort_dir: Path, paths: PathsConfig, workers: int = 4, log=print, prep_dir: Path | None = None) -> Path:
    """prep_dir: required for cohorts built from source tiles (spec tiles_source); see `from_prep`."""
    from ae_landuse.eval import target_features

    meta = target_cohort.load_meta(cohort_dir)
    regions = tuple(meta["spec"]["regions"])
    tile_dir = target_features.features_dir(paths, cohort_dir, "tile")
    missing = [r for r in regions if not (tile_dir / f"{r}.parquet").exists()]
    if missing:
        raise RuntimeError(f"tile-level target features missing for {missing}; run target-features --level tile first")
    out_dir = target_features.features_dir(paths, cohort_dir, "footprint")
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [r for r in regions if not (out_dir / f"{r}.parquet").exists()]
    if meta["spec"].get("tiles_source"):
        if prep_dir is None:
            raise SystemExit("cohort built from source tiles: pass --footprint-from-prep <footprint preprocessing run>")
        for r in todo:
            log(f"[target_footprint] {r}: {from_prep(tile_dir / f'{r}.parquet', out_dir / f'{r}.parquet', r, prep_dir)}")
        return out_dir
    if todo:
        with ProcessPoolExecutor(max_workers=max(1, min(workers, len(todo))), mp_context=mp.get_context("spawn")) as pool:
            futs = {pool.submit(_region_job, str(tile_dir / f"{r}.parquet"), str(out_dir / f"{r}.parquet"), r, paths): r
                    for r in todo}
            for fut in as_completed(futs):
                log(f"[target_footprint] {futs[fut]}: {fut.result()}")
    return out_dir
