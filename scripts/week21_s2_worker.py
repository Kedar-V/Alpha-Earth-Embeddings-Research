"""Side-effect-free worker for run_week21_india_ae_s2.py: week-19 per-building S2 features for a chunk of buildings.

Lives in its own module so a 'spawn' process pool can import it without re-running the pipeline script (forking the
pipeline after GDAL/DuckDB threads exist can deadlock children on inherited locks).
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_W9 = None


def _w9():
    global _W9
    if _W9 is None:
        _W9 = sys.modules.get("w9")
        if _W9 is None:
            spec = importlib.util.spec_from_file_location("w9", ROOT / "scripts/run_week9_ae_s2_nres_loro.py")
            _W9 = importlib.util.module_from_spec(spec); sys.modules["w9"] = _W9; spec.loader.exec_module(_W9)
    return _W9


def s2_chunk(mpath, jobs):
    """jobs: list of (bidx, wkt, area_m2, compactness) -> {bidx: feature dict}; identical to build_week19_tile_features."""
    import pyproj, rasterio, shapely
    from rasterio.windows import from_bounds
    w9 = _w9(); rows = {}
    with w9.rasterio_env(), rasterio.open(mpath) as ds:
        trm = pyproj.Transformer.from_crs("EPSG:4326", ds.crs, always_xy=True)
        for i, wkt, area, compact in jobs:
            g = shapely.from_wkt(wkt); minx, miny, maxx, maxy = g.bounds
            xs, ys = trm.transform([minx, maxx, minx, maxx], [miny, miny, maxy, maxy]); rb = (min(xs), min(ys), max(xs), max(ys))
            win = from_bounds(*rb, transform=ds.transform)
            if win.width < 8 or win.height < 8:
                cx, cy = (rb[0] + rb[2]) / 2, (rb[1] + rb[3]) / 2
                pad = max(ds.res[0] * 8, (rb[2] - rb[0]) / 2, (rb[3] - rb[1]) / 2)
                win = from_bounds(cx - pad, cy - pad, cx + pad, cy + pad, transform=ds.transform)
            chip = ds.read(window=win, boundless=True, fill_value=0).astype(np.float32)
            if (chip[2] > 0).sum() >= 4:
                f = w9._features_from_chip(chip[0], chip[1], chip[2], chip[3], area_m2=area, compactness=compact)
            else:
                eq = float(2 * np.sqrt(area / np.pi))
                f = {k: np.nan for k in w9.S2_FEATS}; f.update(fp_area_m2=area, fp_equiv_diam_m=eq, fp_compactness=compact, s2_ok=0.0, s2_n_pix=0.0)
            rows[i] = f
    return rows


if __name__ == "__main__":
    # python scripts/week21_s2_worker.py <mosaic.tif> <jobs.pkl> <out.pkl> <workers>; spawn pool in a clean process
    import multiprocessing as mp, pickle, time
    from concurrent.futures import ProcessPoolExecutor, as_completed
    mpath, jp, op, nw = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    jobs = pickle.load(open(jp, "rb")); chunks = [jobs[k:k + 500] for k in range(0, len(jobs), 500)]
    rows, t0 = {}, time.time()
    with ProcessPoolExecutor(max_workers=max(1, min(nw, len(chunks))), mp_context=mp.get_context("spawn")) as ex:
        futs = [ex.submit(s2_chunk, mpath, ch) for ch in chunks]
        for k, fu in enumerate(as_completed(futs)):
            rows.update(fu.result())
            if k % 10 == 9 or k == len(futs) - 1:
                print(f"{len(rows)}/{len(jobs)} buildings {time.time() - t0:.0f}s", flush=True)
    tmp = op + ".tmp"; pickle.dump(rows, open(tmp, "wb")); Path(tmp).replace(op)
