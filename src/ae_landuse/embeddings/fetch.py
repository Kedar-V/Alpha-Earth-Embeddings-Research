"""Modular embedding downloaders: build a non-AlphaEarth embedding's inputs on exactly the AlphaEarth grids.

A downloader is any class with the EmbeddingFetcher interface below, registered in FETCHERS under the embedding name
(ae_landuse.embeddings.base.EMBEDDINGS). OlmoEarth: ae_landuse.embeddings.olmoearth.OlmoEarthFetcher. Adding another
source = one module with such a class + one EMBEDDINGS entry + one FETCHERS entry; nothing else in the pipeline changes.
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Protocol

from ae_landuse.config import PathsConfig
from ae_landuse.embeddings.base import DEFAULT_EMBEDDING, get
from ae_landuse.embeddings.layers import BLOCK, Layer


class EmbeddingFetcher(Protocol):
    name: str
    stats: dict[str, int]

    def raster_like(self, ref_tif: Path, dst: Path, need_blocks=None) -> dict[str, Any]: ...
    def chips(self, meta, out_dir: Path) -> dict[str, Any]: ...


def _olmoearth(year: int, threads: int, log, band_block: int = 0) -> EmbeddingFetcher:
    from ae_landuse.embeddings.olmoearth import OlmoEarthFetcher

    return OlmoEarthFetcher(year=year, threads=threads, log=log, band_block=band_block)


FETCHERS: dict[str, Callable[..., EmbeddingFetcher]] = {"olmoearth": _olmoearth}


def make_fetcher(name: str, threads: int = 16, log=print, layer: "Layer | None" = None) -> EmbeddingFetcher:
    """Downloader for `layer` (default: the base layer = base year, band block 0)."""
    emb = get(name)
    if emb.name == DEFAULT_EMBEDDING:
        raise SystemExit("alphaearth inputs come from `fetch --sources ae`; fetch-embedding builds other embeddings on its grids")
    if emb.name not in FETCHERS:
        raise SystemExit(f"no downloader registered for embedding {emb.name!r}")
    if layer is not None and layer.block * BLOCK >= emb.max_bands:
        raise SystemExit(f"{emb.name} publishes {emb.max_bands} dims: no band block {layer.block}")
    return FETCHERS[emb.name](year=layer.year if layer else emb.year, threads=threads, log=log,
                              band_block=layer.block if layer else 0)


def reference_paths(paths: PathsConfig) -> PathsConfig:
    """The AlphaEarth layout whose grids every other embedding is resampled onto."""
    from dataclasses import replace

    return replace(paths, ae_rasters_dir=None, outputs_dir=None, embedding=DEFAULT_EMBEDDING).resolved()


def region_kind(ref: PathsConfig, region: str) -> str:
    from ae_landuse.fetch import chips as C

    if (ref.ae_rasters_dir / f"{region}.tif").exists():
        return "raster"
    if (C.chips_dir(ref.data_root, region) / "chips.parquet").exists():
        return "chips"
    raise SystemExit(f"{region}: no AlphaEarth raster or chips.parquet to take the grid from")


def near_cohort_blocks(ref: PathsConfig, region: str, cohorts: tuple[str, ...], margin_px: int) -> "np.ndarray | None":
    """Blocks of the region's AE raster within margin_px of any tile of `cohorts` (None if no cohort has the region)."""
    import numpy as np
    import pandas as pd
    import rasterio

    from ae_landuse.embeddings.olmoearth import blocks_near
    from ae_landuse.eval.target_cohort import cohorts_root

    rows, cols = [], []
    with rasterio.open(ref.ae_rasters_dir / f"{region}.tif") as s:
        tr, H, W = s.transform, s.height, s.width
    for c in cohorts:
        t = pd.read_parquet(cohorts_root(ref) / c / "cohort.parquet", columns=["region", "utm_x", "utm_y"],
                            filters=[("region", "==", region)])
        rows.append(((tr.f - t["utm_y"].to_numpy()) // 10).astype(np.int64))
        cols.append(((t["utm_x"].to_numpy() - tr.c) // 10).astype(np.int64))
    r, c = np.concatenate(rows), np.concatenate(cols)
    return None if len(r) == 0 else blocks_near(r, c, H, W, margin_px)


def fetch_embedding(paths: PathsConfig, regions: tuple[str, ...], ctx=None, region_workers: int = 2,
                    threads: int = 16, near_cohorts: tuple[str, ...] = (), margin_px: int = 32,
                    layer: Layer | None = None) -> dict[str, Any]:
    """near_cohorts: for raster regions, fetch only the 256 px blocks within margin_px of those cohorts' tiles (rest
    nodata). margin_px must cover the ViT patch (8 px) and the 200 m rings (20 px).
    layer: which (year, band block) to write (default the base layer); extra layers land in their own dirs."""
    import pandas as pd

    from ae_landuse.fetch import chips as C

    emb = get(paths.embedding)
    layer = layer or Layer(emb.year)
    log = ctx.log if ctx is not None else print
    fetcher = make_fetcher(emb.name, threads=threads, log=log, layer=layer)
    ref = reference_paths(paths)
    kinds = {r: region_kind(ref, r) for r in regions}  # fail fast before any download
    rasters_dir = layer.rasters_dir(paths)
    rasters_dir.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    done: dict[str, Any] = {}

    def progress() -> None:
        if ctx is not None:
            ctx.update_progress(stage="fetch", completed=len(done), total=len(regions),
                                extra={"http": fetcher.stats, "regions_done": sorted(done)})

    def one(region: str) -> dict[str, Any]:
        t0 = time.time()
        if kinds[region] == "raster":
            need = near_cohort_blocks(ref, region, near_cohorts, margin_px) if near_cohorts else None
            info = fetcher.raster_like(ref.ae_rasters_dir / f"{region}.tif", rasters_dir / f"{region}.tif",
                                       need_blocks=need)
        else:
            meta = pd.read_parquet(C.chips_dir(ref.data_root, region) / "chips.parquet")
            info = fetcher.chips(meta, C.chips_dir(paths.data_root, region) / layer.chip_kind(paths))
        return {"kind": kinds[region], **info, "sec": round(time.time() - t0, 1)}

    progress()
    with ThreadPoolExecutor(max_workers=max(1, region_workers)) as ex:
        futs = {ex.submit(one, r): r for r in regions}
        for fut in as_completed(futs):
            r = futs[fut]
            info = fut.result()  # a failed region fails the job; finished outputs stay and are skipped on rerun
            with lock:
                done[r] = info
                if ctx is not None:
                    ctx.update_manifest(r, {k: info.get(k, "") for k in ("kind", "status", "px", "skipped_px", "chips",
                                                                          "nodata", "from_neighbour", "sec")})
                progress()
            log(f"[fetch-embedding] {r}: {info}")
    return {"embedding": emb.name, "year": layer.year, "band_block": layer.block, "regions": done, "http": fetcher.stats}
