"""OlmoEarth v1.3 annual embeddings (Ai2) resampled onto the existing AlphaEarth grids.

Source: one Zarr v3 store per UTM zone on Source Cooperative,
  https://data.source.coop/olmoearth/olmoearth-v1-3-embeddings/embeddings.zarr/utm<NN>
  embeddings (time, band, y, x) int8, -128 = nodata; time = years 2017..2025; 128 Matryoshka dims (first 64 usable
  alone); grid EPSG:326NN at 10 m (southern-hemisphere rows have negative northings); shards (1, 128, 2048, 2048) with
  inner chunks (1, 64, 256, 256), zstd, shard index at the end.

The Python here is 3.10 (zarr 3 needs 3.11+), so shards are read directly with HTTP range requests: the 2052-byte
index at the end of a shard, then the zstd inner chunk holding bands 0..63. Every target pixel takes the value of the
source pixel containing its centre (nearest), as the AlphaEarth chip fetcher does. Target grids are on 10 m multiples
in the same UTM zone, so in practice the mapping is an exact pixel-to-pixel copy; pixels nodata in the zone store are
retried from the neighbouring zones (reprojected centres).

`band_block` selects which 64 dims are read: 0 = dims 0..63 (the base layer), 1 = dims 64..127 (an extra layer,
see ae_landuse.embeddings.layers); `year` selects the annual layer.

Writers (atomic, resumable, skip finished outputs):
  raster regions: <data_root>/raw/olmoearth/rasters/<region>.tif  same CRS/transform/shape/profile as the AE tif
  chipped regions: <data_root>/raw/chips/<region>/olmoearth/<chip_id>.npy  int8 (64, S, S) on the chip grid
"""
from __future__ import annotations

import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pyproj
import requests

BASE_URL = "https://data.source.coop/olmoearth/olmoearth-v1-3-embeddings/embeddings.zarr"
SHARD_PX = 2048
INNER_PX = 256
DIMS = 64              # dims per band-chunk; chunk 0 = the first Matryoshka prefix
N_BLOCKS = 2           # band-chunks per shard (128 dims)
N_INNER = 128          # inner chunks per shard: (1 time, 2 band, 8 y, 8 x)
INDEX_BYTES = N_INNER * 16 + 4  # (offset, nbytes) uint64 pairs + crc32c
EMPTY = np.uint64(2**64 - 1)
NODATA = -128


def zone_of_crs(crs: str) -> tuple[int, bool]:
    """(UTM zone, is_south) of an EPSG:326NN / 327NN code."""
    code = int(pyproj.CRS.from_user_input(crs).to_epsg())
    if 32601 <= code <= 32660:
        return code - 32600, False
    if 32701 <= code <= 32760:
        return code - 32700, True
    raise ValueError(f"{crs} is not a WGS84 UTM CRS")


class OlmoEarthStore:
    """Thread-safe reader of one 64-dim band block for one year, with an LRU cache of decoded inner chunks."""

    def __init__(self, year: int = 2024, base_url: str = BASE_URL, max_retries: int = 6, cache_chunks: int = 192,
                 timeout: float = 60.0, band_block: int = 0) -> None:
        import zstandard

        if not 0 <= band_block < N_BLOCKS:
            raise ValueError(f"band_block must be in [0, {N_BLOCKS}), got {band_block}")
        self.year, self.base_url, self.max_retries, self.timeout = year, base_url, max_retries, timeout
        self.band_block = band_block
        self._zstd = zstandard
        self._local = threading.local()
        self._lock = threading.Lock()
        self._meta: dict[int, dict[str, Any]] = {}
        self._index: dict[tuple, np.ndarray | None] = {}
        self._chunks: OrderedDict[tuple, np.ndarray | None] = OrderedDict()
        self.cache_chunks = cache_chunks
        self.stats = {"requests": 0, "bytes": 0, "retries": 0, "chunks_decoded": 0, "chunks_empty": 0}

    # ------------------------------------------------------------------ HTTP
    def _session(self) -> requests.Session:
        s = getattr(self._local, "s", None)
        if s is None:
            s = self._local.s = requests.Session()
        return s

    def _get(self, url: str, rng: str | None = None) -> bytes | None:
        """Body of `url` (optionally a Range); None on 404 (missing shard = all nodata)."""
        for attempt in range(self.max_retries):
            try:
                r = self._session().get(url, headers={"Range": rng} if rng else None, timeout=self.timeout)
                with self._lock:
                    self.stats["requests"] += 1
                if r.status_code == 404:
                    return None
                if r.status_code in (200, 206):
                    with self._lock:
                        self.stats["bytes"] += len(r.content)
                    return r.content
                err = f"HTTP {r.status_code}"
            except requests.RequestException as e:  # transient network error
                err = repr(e)
            with self._lock:
                self.stats["retries"] += 1
            time.sleep(min(60.0, 2.0 ** attempt) * (0.5 + np.random.rand()))
        raise RuntimeError(f"GET {url} [{rng}] failed after {self.max_retries} attempts: {err}")

    # ------------------------------------------------------------------ metadata
    def zone_meta(self, zone: int) -> dict[str, Any]:
        with self._lock:
            if zone in self._meta:
                return self._meta[zone]
        import json

        g = json.loads(self._get(f"{self.base_url}/utm{zone:02d}/zarr.json"))["attributes"]
        a = json.loads(self._get(f"{self.base_url}/utm{zone:02d}/embeddings/zarr.json"))
        times = np.frombuffer(self._zstd.ZstdDecompressor().decompress(
            self._get(f"{self.base_url}/utm{zone:02d}/time/c/0"), max_output_size=1 << 16), dtype="<i4")
        tr = g["spatial:transform"]  # [a, b, c, d, e, f] (affine; c, f = top-left corner)
        if not (tr[0] == 10 and tr[4] == -10 and tr[1] == 0 and tr[3] == 0):
            raise RuntimeError(f"utm{zone}: unexpected transform {tr}")
        if a["chunk_grid"]["configuration"]["chunk_shape"] != [1, 128, SHARD_PX, SHARD_PX]:
            raise RuntimeError(f"utm{zone}: unexpected shard shape {a['chunk_grid']}")
        inner = a["codecs"][0]["configuration"]["chunk_shape"]
        if inner != [1, DIMS, INNER_PX, INNER_PX]:
            raise RuntimeError(f"utm{zone}: unexpected inner chunk shape {inner}")
        if self.year not in times.tolist():
            raise RuntimeError(f"utm{zone}: year {self.year} not in {times.tolist()}")
        m = {"crs": g["proj:code"], "x0": float(tr[2]), "y0": float(tr[5]), "height": a["shape"][2],
             "width": a["shape"][3], "t": int(times.tolist().index(self.year))}
        if m["crs"] != f"EPSG:{32600 + zone}":
            raise RuntimeError(f"utm{zone}: unexpected CRS {m['crs']}")
        with self._lock:
            self._meta[zone] = m
        return m

    def _shard_index(self, zone: int, t: int, sy: int, sx: int) -> np.ndarray | None:
        key = (zone, t, sy, sx)
        with self._lock:
            if key in self._index:
                return self._index[key]
        raw = self._get(f"{self.base_url}/utm{zone:02d}/embeddings/c/{t}/0/{sy}/{sx}", rng=f"bytes=-{INDEX_BYTES}")
        idx = None if raw is None else np.frombuffer(raw[: N_INNER * 16], dtype="<u8").reshape(N_INNER, 2)
        with self._lock:
            self._index[key] = idx
        return idx

    def chunk(self, zone: int, cy: int, cx: int) -> np.ndarray | None:
        """Decoded int8 (64, 256, 256) inner chunk at inner-chunk coords (cy, cx); None = all nodata."""
        key = (zone, cy, cx)
        with self._lock:
            if key in self._chunks:
                self._chunks.move_to_end(key)
                return self._chunks[key]
        t = self.zone_meta(zone)["t"]
        per = SHARD_PX // INNER_PX
        idx = self._shard_index(zone, t, cy // per, cx // per)
        arr = None
        if idx is not None:
            off, nb = idx[inner_index(self.band_block, cy % per, cx % per)]
            if off != EMPTY:
                raw = self._get(f"{self.base_url}/utm{zone:02d}/embeddings/c/{t}/0/{cy // per}/{cx // per}",
                                rng=f"bytes={int(off)}-{int(off) + int(nb) - 1}")
                buf = self._zstd.ZstdDecompressor().decompress(raw, max_output_size=DIMS * INNER_PX * INNER_PX)
                arr = np.frombuffer(buf, dtype=np.int8).reshape(DIMS, INNER_PX, INNER_PX)
        with self._lock:
            self.stats["chunks_decoded" if arr is not None else "chunks_empty"] += 1
            self._chunks[key] = arr
            while len(self._chunks) > self.cache_chunks:
                self._chunks.popitem(last=False)
        return arr

    # ------------------------------------------------------------------ sampling
    def sample_zone(self, zone: int, x: np.ndarray, y: np.ndarray, threads: int = 16) -> np.ndarray:
        """int8 (64, N) at points (x, y) given in EPSG:326<zone>; out-of-store points are nodata."""
        m = self.zone_meta(zone)
        col = np.floor((x - m["x0"]) / 10.0).astype(np.int64)
        row = np.floor((m["y0"] - y) / 10.0).astype(np.int64)
        out = np.full((DIMS, len(x)), NODATA, dtype=np.int8)
        ok = (row >= 0) & (row < m["height"]) & (col >= 0) & (col < m["width"])
        if not ok.any():
            return out
        cy, cx = row // INNER_PX, col // INNER_PX
        keys = np.unique(np.stack([cy[ok], cx[ok]], 1), axis=0)
        with ThreadPoolExecutor(max_workers=max(1, min(threads, len(keys)))) as ex:
            chunks = dict(zip(map(tuple, keys), ex.map(lambda k: self.chunk(zone, int(k[0]), int(k[1])), keys)))
        for (ky, kx), arr in chunks.items():
            if arr is None:
                continue
            sel = np.flatnonzero(ok & (cy == ky) & (cx == kx))
            out[:, sel] = arr[:, row[sel] - ky * INNER_PX, col[sel] - kx * INNER_PX]
        return out

    def sample_grid(self, crs: str, x0: float, y1: float, width: int, height: int, threads: int = 16
                    ) -> tuple[np.ndarray, dict[str, int]]:
        """int8 (64, height, width) at the pixel centres of a 10 m north-up grid with top-left corner (x0, y1)."""
        zone, south = zone_of_crs(crs)
        xs = x0 + (np.arange(width) + 0.5) * 10.0
        ys = y1 - (np.arange(height) + 0.5) * 10.0
        X, Y = np.meshgrid(xs, ys)
        X, Y = X.ravel(), Y.ravel()
        # same zone, north-CRS store: southern rows are just shifted by the 10,000 km false northing (exact)
        out = self.sample_zone(zone, X, Y - 1e7 if south else Y, threads)
        info = {"px": int(X.size), "from_zone": 0, "from_neighbour": 0, "nodata": 0}
        miss = (out == NODATA).all(0)
        info["from_zone"] = int((~miss).sum())
        for nz in (zone - 1, zone + 1):
            if not miss.any() or not (1 <= nz <= 60):
                continue
            tr = pyproj.Transformer.from_crs(crs, f"EPSG:{32600 + nz}", always_xy=True)
            ii = np.flatnonzero(miss)
            nx, ny = tr.transform(X[ii], Y[ii])
            got = self.sample_zone(nz, np.asarray(nx), np.asarray(ny), threads)
            hit = ~(got == NODATA).all(0)
            out[:, ii[hit]] = got[:, hit]
            info["from_neighbour"] += int(hit.sum())
            miss[ii[hit]] = False
        info["nodata"] = int(miss.sum())
        return out.reshape(DIMS, height, width), info


def inner_index(band_block: int, iy: int, ix: int, per: int = SHARD_PX // INNER_PX) -> int:
    """Position of an inner chunk in the shard index: C order over (time=1, band block, y, x)."""
    return (band_block * per + iy) * per + ix


# ---------------------------------------------------------------------- writers
NEAR_BLOCK_PX = 256  # granularity of partial ("near points") rasters = the GeoTIFF tile size


def blocks_near(rows: np.ndarray, cols: np.ndarray, H: int, W: int, margin_px: int, block: int = NEAR_BLOCK_PX
                ) -> np.ndarray:
    """bool (nby, nbx): blocks touched by any (2 margin + 1)^2 window centred on (rows, cols). margin < block, so a
    window spans at most two blocks per axis and its four corners hit every block it touches."""
    if margin_px >= block:
        raise ValueError("margin_px must be < block")
    m = np.zeros(((H + block - 1) // block, (W + block - 1) // block), bool)
    for dr in (-margin_px, margin_px):
        for dc in (-margin_px, margin_px):
            m[np.clip((rows + dr) // block, 0, m.shape[0] - 1), np.clip((cols + dc) // block, 0, m.shape[1] - 1)] = True
    return m


def write_raster_like(store: OlmoEarthStore, ref_tif: Path, dst: Path, block: int = 1024, threads: int = 16,
                      log=print, need_blocks: np.ndarray | None = None) -> dict[str, Any]:
    """OlmoEarth GeoTIFF on exactly the grid of `ref_tif` (an AlphaEarth region raster).

    need_blocks (bool grid of NEAR_BLOCK_PX blocks, see `blocks_near`): fetch only those blocks; every other block is
    written as nodata (-128, compresses to almost nothing). Used to keep only the neighbourhood of a cohort's tiles;
    recorded in <dst>.coverage.json.
    """
    import rasterio
    from rasterio.windows import Window

    from ae_landuse.config import AE_BANDS

    if dst.exists():
        return {"status": "cached", "path": str(dst)}
    t0 = time.time()
    with rasterio.open(ref_tif) as ref:
        prof = ref.profile.copy()
        crs, tr, H, W = str(ref.crs), ref.transform, ref.height, ref.width
    if (tr.a, tr.e, tr.b, tr.d) != (10.0, -10.0, 0.0, 0.0):
        raise RuntimeError(f"{ref_tif}: not a north-up 10 m grid")
    prof.update(driver="GTiff", count=DIMS, dtype="int8", nodata=NODATA, tiled=True, blockxsize=256, blockysize=256,
                compress="deflate")
    tmp = dst.with_suffix(".tmp.tif")
    tot = {"px": 0, "from_zone": 0, "from_neighbour": 0, "nodata": 0, "skipped_px": 0}
    if need_blocks is not None:
        block = NEAR_BLOCK_PX
        if need_blocks.shape != ((H + block - 1) // block, (W + block - 1) // block):
            raise ValueError(f"need_blocks shape {need_blocks.shape} does not match {ref_tif}")
    blocks = [(r, c) for r in range(0, H, block) for c in range(0, W, block)]
    with rasterio.open(tmp, "w", **prof) as out:
        for k, (r, c) in enumerate(blocks, start=1):
            h, w = min(block, H - r), min(block, W - c)
            if need_blocks is not None and not need_blocks[r // block, c // block]:
                out.write(np.full((DIMS, h, w), NODATA, np.int8), window=Window(c, r, w, h))
                tot["skipped_px"] += h * w
                continue
            arr, info = store.sample_grid(crs, tr.c + c * 10.0, tr.f - r * 10.0, w, h, threads)
            out.write(arr, window=Window(c, r, w, h))
            for kk in info:
                tot[kk] += info[kk]
            if k % (10 if need_blocks is None else 100) == 0 or k == len(blocks):
                log(f"  {dst.stem}: block {k}/{len(blocks)} ({100 * k / len(blocks):.0f}%) "
                    f"nodata {tot['nodata'] / max(tot['px'], 1):.4%} {time.time() - t0:.0f}s")
        block = getattr(store, "band_block", 0)
        out.descriptions = tuple(AE_BANDS) if block == 0 else tuple(f"A{DIMS * block + i:02d}" for i in range(DIMS))
    if need_blocks is not None:
        import json

        cov = dst.with_suffix(".coverage.json")
        cov.write_text(json.dumps({"partial": True, "block_px": NEAR_BLOCK_PX, "blocks_fetched": int(need_blocks.sum()),
                                   "blocks_total": int(need_blocks.size), "note": "blocks outside are nodata"}))
    tmp.replace(dst)
    return {"status": "done", "path": str(dst), **tot, "sec": round(time.time() - t0, 1)}


def write_chips(store: OlmoEarthStore, meta, out_dir: Path, threads: int = 16, log=print) -> dict[str, Any]:
    """One int8 (64, S, S) .npy per chip of `meta` (chips.parquet rows), on the chip's own grid."""
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tot = {"chips": len(meta), "done": 0, "cached": 0, "px": 0, "from_zone": 0, "from_neighbour": 0, "nodata": 0}
    for k, ch in enumerate(meta.itertuples(), start=1):
        dst = out_dir / f"{ch.chip_id}.npy"
        if dst.exists():
            tot["cached"] += 1
            continue
        arr, info = store.sample_grid(ch.crs, float(ch.x0), float(ch.y1), int(ch.size_px), int(ch.size_px), threads)
        tmp = dst.with_suffix(".tmp.npy")
        np.save(tmp, arr)
        tmp.replace(dst)
        tot["done"] += 1
        for kk in ("px", "from_zone", "from_neighbour", "nodata"):
            tot[kk] += info[kk]
        if k % 25 == 0 or k == len(meta):
            log(f"  {out_dir.parent.name}: chip {k}/{len(meta)} nodata {tot['nodata'] / max(tot['px'], 1):.4%} "
                f"{time.time() - t0:.0f}s")
    return {**tot, "sec": round(time.time() - t0, 1)}


# ---------------------------------------------------------------------- downloader (plug-in for embeddings.fetch)
class OlmoEarthFetcher:
    """Modular OlmoEarth downloader. Implements the EmbeddingFetcher interface of ae_landuse.embeddings.fetch:

      raster_like(ref_tif, dst)    GeoTIFF on exactly the grid of a reference raster (used for the AE comparison)
      chips(meta, out_dir)         one int8 (64, S, S) .npy per chip row of a chips.parquet
      bbox(bbox_wgs84, dst)        standalone: GeoTIFF over a lon/lat box on the AlphaEarth fetcher's grid rule
                                   (UTM zone of the box centre, 10 m, 300 m margin, snapped to 10 m)
    All writes are atomic and existing outputs are skipped, so reruns resume.
    """

    name = "olmoearth"

    def __init__(self, year: int = 2024, threads: int = 16, log=print, band_block: int = 0, **store_kw) -> None:
        self.store = OlmoEarthStore(year=year, band_block=band_block, **store_kw)
        self.threads, self.log = threads, log

    @property
    def stats(self) -> dict[str, int]:
        return dict(self.store.stats)

    def raster_like(self, ref_tif: Path, dst: Path, need_blocks: np.ndarray | None = None) -> dict[str, Any]:
        return write_raster_like(self.store, Path(ref_tif), Path(dst), threads=self.threads, log=self.log,
                                 need_blocks=need_blocks)

    def chips(self, meta, out_dir: Path) -> dict[str, Any]:
        return write_chips(self.store, meta, Path(out_dir), threads=self.threads, log=self.log)

    def bbox(self, bbox_wgs84: tuple[float, float, float, float], dst: Path, margin_m: float = 300.0) -> dict[str, Any]:
        import rasterio
        from rasterio.transform import from_origin

        from ae_landuse.fetch.alphaearth import utm_crs_for_bbox

        dst = Path(dst)
        if dst.exists():
            return {"status": "cached", "path": str(dst)}
        crs = utm_crs_for_bbox(bbox_wgs84)
        x0, y0, x1, y1 = bbox_wgs84
        xs, ys = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform([x0, x0, x1, x1], [y0, y1, y0, y1])
        ux0, ux1 = np.floor((min(xs) - margin_m) / 10) * 10, np.ceil((max(xs) + margin_m) / 10) * 10
        uy0, uy1 = np.floor((min(ys) - margin_m) / 10) * 10, np.ceil((max(ys) + margin_m) / 10) * 10
        W, H = int((ux1 - ux0) / 10), int((uy1 - uy0) / 10)
        ref = dst.with_suffix(".grid.tif")  # 1-band grid template, removed afterwards
        with rasterio.open(ref, "w", driver="GTiff", width=W, height=H, count=1, dtype="int8", crs=crs,
                           transform=from_origin(float(ux0), float(uy1), 10.0, 10.0)) as g:
            pass
        try:
            return self.raster_like(ref, dst)
        finally:
            ref.unlink(missing_ok=True)
