"""Eval-only windowed fetch for the expanded_boxes AFRICA cities (see ae_landuse.fetch.chips).

Stages (resumable; rerun with --run-dir to continue, finished chips are skipped):
  plan  : chips.parquet per region (one chip per occupied 2 km cell of eligible labelled tiles)
  ghsl  : missing GHS-BUILT-S / -NRES 2018 10 m tiles covering the cities
  ae+s2 : AlphaEarth 2024 and Sentinel-2 2018 chips, fetched concurrently in two thread pools
Progress in <run>/progress.json; per-region rows in manifest.csv; per-chip failures in failures/.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import threading
import time
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import pyproj

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ae_landuse.config import STAC_URL, PathsConfig  # noqa: E402
from ae_landuse.fetch import chips as C  # noqa: E402
from ae_landuse.run_context import RunContext, atomic_write_json, utc_now  # noqa: E402

S2_DATETIME = "2018-01-01T00:00:00Z/2018-12-31T23:59:59Z"  # same year as US/India + GHSL 2018; lowest cloud first
# Both products live under the GHS_BUILT_S_GLOBE_R2023A directory.
GHSL_URL = ("https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/GHS_BUILT_S_GLOBE_R2023A/{prod}_E2018_GLOBE_R2023A_54009_10/"
            "V1-0/tiles/{prod}_E2018_GLOBE_R2023A_54009_10_V1_0_{tile}.zip")
S2_BIN_DEG = 0.5


def eligible_tiles(paths: PathsConfig, region: str) -> pd.DataFrame:
    t = pd.read_parquet(paths.data_root / "preprocessed/expanded_boxes/tiles" / f"{region}.parquet",
                        columns=["utm_x", "utm_y", "tc", "bal"])
    return t[t["bal"] & t["tc"].isin(["res", "nres"])]


def plan(paths: PathsConfig, regions: list[str], boxes: dict) -> dict[str, pd.DataFrame]:
    out = {}
    for r in regions:
        d = C.chips_dir(paths.data_root, r)
        p = d / "chips.parquet"
        if not p.exists():
            d.mkdir(parents=True, exist_ok=True)
            ch = C.plan_chips(r, eligible_tiles(paths, r), boxes[r]["crs"])
            ch.to_parquet(p.with_suffix(".tmp.parquet"), index=False)
            p.with_suffix(".tmp.parquet").replace(p)
        out[r] = pd.read_parquet(p)
    return out


def ghsl_needed(paths: PathsConfig, regions: list[str], boxes: dict) -> set[str]:
    need = set()
    for r in regions:
        t = eligible_tiles(paths, r)
        mx, my = pyproj.Transformer.from_crs(boxes[r]["crs"], "ESRI:54009", always_xy=True).transform(t.utm_x.values, t.utm_y.values)
        cc = np.floor((mx + 18041000) / 1e6).astype(int) + 1
        rr = np.floor((9e6 - my) / 1e6).astype(int) + 1
        need |= {f"R{a}_C{b}" for a, b in zip(rr, cc)}
    return need


def fetch_ghsl(ctx: RunContext, paths: PathsConfig, tiles: set[str]) -> None:
    for prod, d in (("GHS_BUILT_S", paths.ghsl_built_s_dir), ("GHS_BUILT_S_NRES", paths.ghsl_nres_dir)):
        for t in sorted(tiles):
            name = f"{prod}_E2018_GLOBE_R2023A_54009_10_V1_0_{t}.tif"
            if (d / name).exists():
                continue
            url = GHSL_URL.format(prod=prod, tile=t)
            z = d / (name + ".zip.part")
            t0 = time.time()
            for attempt in range(4):
                try:
                    urllib.request.urlretrieve(url, z)
                    break
                except Exception:  # noqa: BLE001
                    if attempt == 3:
                        raise
                    time.sleep(2 ** attempt)
            with zipfile.ZipFile(z) as zf:
                member = next(m for m in zf.namelist() if m.endswith(".tif"))
                tmp = d / (name + ".part")
                with zf.open(member) as src, open(tmp, "wb") as dst:
                    shutil.copyfileobj(src, dst)
            tmp.replace(d / name)
            z.unlink()
            ctx.log(f"GHSL {name}: {(d / name).stat().st_size / 1e6:.0f} MB in {time.time() - t0:.0f}s", stage="ghsl")


def africa_aef_index(paths: PathsConfig, regions: list[str], boxes: dict) -> pd.DataFrame:
    dst = paths.ae_index_path.with_name("aef_index_2024_africa.parquet")
    if not dst.exists():
        idx = pd.read_parquet(paths.ae_index_path.with_name("aef_index_global_2024.parquet"))
        idx = idx[idx.year == 2024]
        keep = pd.Series(False, index=idx.index)
        for r in regions:
            x0, y0, x1, y1 = boxes[r]["bbox"]
            keep |= (idx.wgs84_west < x1 + 0.1) & (idx.wgs84_east > x0 - 0.1) & (idx.wgs84_south < y1 + 0.1) & (idx.wgs84_north > y0 - 0.1)
        idx[keep].drop(columns=["geom"], errors="ignore").to_parquet(dst.with_suffix(".tmp"))
        dst.with_suffix(".tmp").replace(dst)
    return pd.read_parquet(dst)


class Counter:
    def __init__(self, totals: dict[str, int]) -> None:
        self.lock = threading.Lock()
        self.total = totals
        self.done = defaultdict(int)
        self.cached = defaultdict(int)
        self.failed = defaultdict(int)
        self.bytes = defaultdict(int)
        self.low_valid = defaultdict(int)
        self.t0 = time.time()
        self.last = utc_now()


def run_kind(ctx, kind, chips_by_region, worker_fn, threads, counter) -> None:
    """Fetch all chips of one kind ('ae' or 's2'); batches of neighbouring chips per task share GDAL block cache."""
    tasks = []
    for r, ch in chips_by_region.items():
        todo = [c for c in ch.itertuples() if not (C.chips_dir(ctx_paths.data_root, r) / kind / f"{c.chip_id}.npy").exists()]
        with counter.lock:
            counter.cached[kind] += len(ch) - len(todo)
        # One task per 10 km cell: AEF and S2 COGs use 1024 px (10.24 km) internal blocks, so chips in a
        # task share every block read via the GDAL block cache instead of refetching 64-band blocks.
        groups: dict[tuple, list] = defaultdict(list)
        for c in todo:
            groups[(int(c.cx * C.CELL_M // 10000), int(c.cy * C.CELL_M // 10000))].append(c)
        tasks.extend((r, g) for g in groups.values())

    def do(task):
        r, batch = task
        for c in batch:
            dst = C.chips_dir(ctx_paths.data_root, r) / kind / f"{c.chip_id}.npy"
            try:
                arr, info = worker_fn(r, c)
                C.save_chip(arr, dst)
                with counter.lock:
                    counter.done[kind] += 1
                    counter.bytes[kind] += arr.nbytes
                    counter.low_valid[kind] += int(info.get("valid_frac", 1.0) < 0.99)
                    counter.last = utc_now()
                if info.get("valid_frac", 1.0) < 0.99:
                    with open(ctx.run_dir / f"low_valid_{kind}.jsonl", "a") as fh:
                        fh.write(json.dumps({"chip_id": c.chip_id, **info}) + "\n")
            except Exception as exc:  # noqa: BLE001
                with counter.lock:
                    counter.failed[kind] += 1
                ctx.record_failure(f"{kind}:{c.chip_id}", exc, stage=kind)

    with ThreadPoolExecutor(max_workers=threads) as pool:
        list(as_completed([pool.submit(do, t) for t in tasks]))


ctx_paths: PathsConfig


def main() -> None:
    global ctx_paths
    ap = argparse.ArgumentParser()
    ap.add_argument("--regions", default="AFRICA", help="boxes.json group / ISO3 prefix / region names")
    ap.add_argument("--ae-threads", type=int, default=12)
    ap.add_argument("--s2-threads", type=int, default=8)
    ap.add_argument("--sources", default="ghsl,ae,s2")
    ap.add_argument("--run-dir", type=Path, default=None)
    a = ap.parse_args()

    import os
    os.environ.setdefault("GDAL_CACHEMAX", "6144")
    paths = ctx_paths = PathsConfig().resolved()
    boxes = json.loads((paths.data_root / "preprocessed/expanded_boxes/boxes.json").read_text())
    toks = [t.strip() for t in a.regions.split(",")]
    regions = sorted(r for r, b in boxes.items() if r in toks or b["group"] in toks or r.split("_")[0] in toks)
    srcs = {s.strip() for s in a.sources.split(",")}
    ctx = RunContext(base_dir=paths.outputs_dir / "fetch_africa_chips", run_dir=a.run_dir.resolve() if a.run_dir else None,
                     launch_meta={"regions": regions, "sources": sorted(srcs), "cell_m": C.CELL_M, "margin_m": C.MARGIN_M,
                                  "s2_datetime": S2_DATETIME, "ae_threads": a.ae_threads, "s2_threads": a.s2_threads})
    with ctx:
        ctx.update_progress(stage="plan", completed=0, total=len(regions))
        chips = plan(paths, regions, boxes)
        n_chips = {r: len(c) for r, c in chips.items()}
        ctx.log(f"Planned {sum(n_chips.values()):,} chips over {len(regions)} regions: {n_chips}", stage="plan")

        if "ghsl" in srcs:
            need = ghsl_needed(paths, regions, boxes)
            ctx.update_progress(stage="ghsl", completed=0, total=len(need))
            fetch_ghsl(ctx, paths, need)

        total = sum(n_chips.values())
        counter = Counter({"ae": total, "s2": total})
        threads = []
        if "ae" in srcs:
            ae = C.AEChipFetcher(africa_aef_index(paths, regions, boxes))
            threads.append(threading.Thread(target=run_kind, args=(ctx, "ae", chips, lambda r, c: ae.fetch(c), a.ae_threads, counter)))
        if "s2" in srcs:
            s2f = C.S2ChipFetcher()
            scene_cache: dict[tuple, list] = {}
            sc_lock = threading.Lock()

            def s2_worker(r, c):
                w, s, e, n = C.chip_wgs84_bounds(c)
                key = (int(np.floor((w + e) / 2 / S2_BIN_DEG)), int(np.floor((s + n) / 2 / S2_BIN_DEG)))
                with sc_lock:
                    scenes = scene_cache.get(key)
                if scenes is None:
                    bx0, by0 = key[0] * S2_BIN_DEG, key[1] * S2_BIN_DEG
                    scenes = C.search_s2((bx0 - 0.05, by0 - 0.05, bx0 + S2_BIN_DEG + 0.05, by0 + S2_BIN_DEG + 0.05), STAC_URL, S2_DATETIME)
                    with sc_lock:
                        scene_cache[key] = scenes
                return s2f.fetch(c, scenes)

            threads.append(threading.Thread(target=run_kind, args=(ctx, "s2", chips, s2_worker, a.s2_threads, counter)))
        for t in threads:
            t.start()
        while any(t.is_alive() for t in threads):
            for t in threads:
                t.join(timeout=30)
            el = time.time() - counter.t0
            extra = {}
            for k in ("ae", "s2"):
                if k not in srcs:
                    continue
                done, cached, failed = counter.done[k], counter.cached[k], counter.failed[k]
                rate = done / max(el, 1e-6)
                remaining = total - done - cached - failed
                extra[k] = {"done": done, "cached": cached, "failed": failed, "total": total, "remaining": remaining,
                            "chips_per_s": round(rate, 3), "eta_s": round(remaining / rate) if rate > 0 else None,
                            "gb_written": round(counter.bytes[k] / 1e9, 2), "low_valid_chips": counter.low_valid[k]}
            extra["last_progress_at"] = counter.last
            extra["disk_free_gb"] = round(shutil.disk_usage(paths.data_root).free / 1e9, 1)
            comp = sum(counter.done[k] + counter.cached[k] for k in ("ae", "s2") if k in srcs)
            ctx.update_progress(stage="fetch_chips", completed=comp, total=total * len([k for k in ("ae", "s2") if k in srcs]), extra=extra)
            if extra["disk_free_gb"] < 20:
                raise RuntimeError(f"Disk almost full ({extra['disk_free_gb']} GB free); stopping")

        for r, ch in chips.items():
            d = C.chips_dir(paths.data_root, r)
            row = {"region": r, "chips": len(ch), "tiles": int(ch.n_tiles.sum())}
            for k in ("ae", "s2"):
                row[f"{k}_have"] = sum((d / k / f"{c}.npy").exists() for c in ch.chip_id)
            ctx.update_manifest(r, row)
        failed = sum(counter.failed.values())
        summary = {"regions": regions, "chips": total, "failed": dict(counter.failed), "done": dict(counter.done),
                   "cached": dict(counter.cached), "low_valid": dict(counter.low_valid),
                   "gb_written": {k: round(v / 1e9, 2) for k, v in counter.bytes.items()}}
        if failed:
            atomic_write_json(ctx.run_dir / "summary_partial.json", summary)
            raise RuntimeError(f"{failed} chips failed; rerun with --run-dir {ctx.run_dir} to retry them")
        ctx.mark_done(summary)


if __name__ == "__main__":
    main()
