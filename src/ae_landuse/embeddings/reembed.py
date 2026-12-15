"""Copy a directory of per-region tables, replacing only the embedding-derived columns.

Embedding-derived = the centre-pixel bands (AE_BANDS, A00..A63) and the 384 ring statistics (RING_COLS) computed from
them. Every other column (tile ids, coordinates, labels, splits, S2, SMOD, building ids) and every row is kept as is,
so a comparison between embeddings differs in the embedding alone. Values are recomputed with the same code paths as
preprocessing / target-features (same pixel indexing, same ring extractor), from the rasters or chips of the
embedding selected in `paths` (see ae_landuse.embeddings).

Supported layouts:
  preprocessing run  <dir>/checkpoints/<region>.parquet (+ <region>_bid.npy)   -> <dst>/checkpoints/...
  feature directory  <dir>/<region>.parquet (+ <region>_bid.npy, _bidchips.npy, _buildings.parquet)
Side files are hard-linked (never modified in place by the pipeline; writes are tmp + rename). Writes
<dst>/embedding.json (marker checked by train-full / target-features) and <dst>/reembed.json (provenance).
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ae_landuse.config import AE_BANDS, RING_COLS, PathsConfig
from ae_landuse.embeddings.base import dequantize, marker_embedding, write_marker

SIDE_SUFFIXES = ("_bid.npy", "_bidchips.npy", "_buildings.parquet")


def embedding_columns(tiles: pd.DataFrame, region: str, paths: PathsConfig, rings: bool = True,
                      ring_threads: int = 4) -> tuple[pd.DataFrame, dict[str, Any]]:
    """AE_BANDS (+ RING_COLS) at the tiles' (utm_x, utm_y) from `paths`' embedding, in `tiles` row order."""
    import rasterio

    from ae_landuse.eval import chip_source
    from ae_landuse.preprocessing.rings import RingFeatureExtractor

    tiles = tiles.reset_index(drop=True)
    ringx = RingFeatureExtractor() if rings else None
    if not chip_source.is_chipped(paths, region):
        with rasterio.open(paths.ae_rasters_dir / f"{region}.tif") as src:
            raw, tr = src.read(), src.transform
        rows = ((tr.f - tiles["utm_y"].to_numpy()) // 10).astype(int)
        cols = ((tiles["utm_x"].to_numpy() - tr.c) // 10).astype(int)
        if rows.min() < 0 or cols.min() < 0 or rows.max() >= raw.shape[1] or cols.max() >= raw.shape[2]:
            raise RuntimeError(f"{region}: tiles outside the {paths.embedding} raster")
        parts = [pd.DataFrame(dequantize(raw[:, rows, cols]).T.astype(np.float32), columns=list(AE_BANDS))]
        if ringx is not None:
            parts.append(ringx.extract_from_raw(raw, rows=rows, cols=cols, threads=ring_threads).reset_index(drop=True))
        nodata = int((raw[:, rows, cols] == -128).all(0).sum())
        del raw
        return pd.concat(parts, axis=1), {"n": len(tiles), "centre_nodata": nodata, "chipped": False}
    meta = chip_source.chip_meta(paths, region)
    idx, rows, cols = chip_source.locate(meta, tiles, region)
    out, order, nodata = [], [], 0
    for j in np.unique(idx):
        m = np.flatnonzero(idx == j)
        raw = chip_source.load_chip(paths, region, meta.chip_id.iloc[j], paths.chip_kind)
        r, c = rows[m], cols[m]
        parts = [pd.DataFrame(dequantize(raw[:, r, c]).T.astype(np.float32), columns=list(AE_BANDS))]
        if ringx is not None:
            parts.append(ringx.extract_from_raw(raw, r, c, threads=1).reset_index(drop=True))
        nodata += int((raw[:, r, c] == -128).all(0).sum())
        out.append(pd.concat(parts, axis=1))
        order.append(m)
    feats = pd.concat(out, ignore_index=True)
    feats.index = np.concatenate(order)
    return feats.sort_index().reset_index(drop=True), {"n": len(tiles), "centre_nodata": nodata, "chipped": True,
                                                       "chips": int(len(np.unique(idx)))}


def reembed_table(src: Path, dst: Path, region: str, paths: PathsConfig, ring_threads: int = 4) -> dict[str, Any]:
    if dst.exists():
        return {"region": region, "status": "cached"}
    t0 = time.time()
    df = pd.read_parquet(src)
    have_ae = [c for c in AE_BANDS if c in df.columns]
    have_rings = [c for c in RING_COLS if c in df.columns]
    if len(have_ae) != len(AE_BANDS):
        raise RuntimeError(f"{src}: has {len(have_ae)}/{len(AE_BANDS)} embedding columns")
    if have_rings and len(have_rings) != len(RING_COLS):
        raise RuntimeError(f"{src}: partial ring columns ({len(have_rings)}/{len(RING_COLS)})")
    new, info = embedding_columns(df[["utm_x", "utm_y"]], region, paths, rings=bool(have_rings),
                                  ring_threads=ring_threads)
    cols = [*AE_BANDS, *(RING_COLS if have_rings else ())]
    out = df.copy()
    for c in cols:  # same column order and dtypes as the source table
        out[c] = new[c].to_numpy().astype(df[c].dtype, copy=False)
    if len(out) != len(df) or list(out.columns) != list(df.columns):
        raise RuntimeError(f"{region}: re-embedded table changed shape")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.parquet")
    out.to_parquet(tmp, index=False)
    tmp.replace(dst)
    return {"region": region, "status": "done", **info, "rings": bool(have_rings), "sec": round(time.time() - t0, 1)}


def _job(src: str, dst: str, region: str, paths: PathsConfig, ring_threads: int) -> dict[str, Any]:
    return reembed_table(Path(src), Path(dst), region, paths, ring_threads)


def layout(src_dir: Path) -> tuple[Path, str]:
    """(directory holding the region tables, sub-path relative to the run dir)."""
    return (src_dir / "checkpoints", "checkpoints") if (src_dir / "checkpoints").is_dir() else (src_dir, ".")


def reembed_dir(src_dir: Path, dst_dir: Path, paths: PathsConfig, regions: tuple[str, ...] | None = None,
                workers: int = 2, ring_threads: int = 4, log=print) -> Path:
    src_dir, dst_dir = Path(src_dir).resolve(), Path(dst_dir).resolve()
    if src_dir == dst_dir:
        raise SystemExit("destination must differ from source")
    if marker_embedding(dst_dir) != paths.embedding and (dst_dir / "embedding.json").exists():
        raise SystemExit(f"{dst_dir} already holds embedding {marker_embedding(dst_dir)!r}")
    if marker_embedding(src_dir) == paths.embedding:
        raise SystemExit(f"{src_dir} is already {paths.embedding!r}; nothing to re-embed")
    tab_dir, sub = layout(src_dir)
    out_tab = (dst_dir / sub).resolve()
    out_tab.mkdir(parents=True, exist_ok=True)
    write_marker(dst_dir, paths.embedding, reembedded_from=str(src_dir))
    tables = sorted(p for p in tab_dir.glob("*.parquet")
                    if ".tmp" not in p.name and not p.name.endswith("_buildings.parquet"))
    if regions:
        tables = [p for p in tables if p.stem in regions]
        missing = sorted(set(regions) - {p.stem for p in tables})
        if missing:
            raise SystemExit(f"no tables for {missing} in {tab_dir}")
    n_link = 0
    for p in tab_dir.iterdir():  # building ids / masks / polygons: embedding-independent, shared by hard link
        if p.name.endswith(SIDE_SUFFIXES) and ".tmp" not in p.name and (not regions or any(p.name.startswith(r + "_") for r in regions)):
            q = out_tab / p.name
            if not q.exists():
                os.link(p, q)
                n_link += 1
    log(f"[reembed] {src_dir} -> {dst_dir} ({paths.embedding}): {len(tables)} tables, {n_link} side files linked")
    results: dict[str, Any] = {}
    todo = [p for p in tables if not (out_tab / p.name).exists()]
    for p in tables:
        if p not in todo:
            results[p.stem] = {"region": p.stem, "status": "cached"}
    if todo:
        with ProcessPoolExecutor(max_workers=max(1, min(workers, len(todo))), mp_context=mp.get_context("spawn")) as pool:
            futs = {pool.submit(_job, str(p), str(out_tab / p.name), p.stem, paths, ring_threads): p.stem for p in todo}
            for k, fut in enumerate(as_completed(futs), start=1):
                r = fut.result()
                results[futs[fut]] = r
                log(f"[reembed] {k}/{len(todo)} {r}")
    (dst_dir / "reembed.json").write_text(json.dumps({"source": str(src_dir), "embedding": paths.embedding,
                                                      "tables": results}, indent=1))
    if sub == "checkpoints" and (src_dir / "DONE").exists() and not regions:
        (dst_dir / "DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S"))
    return dst_dir
