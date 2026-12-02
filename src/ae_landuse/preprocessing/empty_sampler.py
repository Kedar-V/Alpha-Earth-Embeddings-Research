"""3-way empty tile sampler (tr + tn < 0.15 and no unknown footprint overlap)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyproj
import rasterio
import shapely
from shapely import STRtree

from ae_landuse.config import CELL_SIZE_M, EMPTY_SHARE_THRESHOLD
from ae_landuse.preprocessing.labels import map_overture_class


def compute_cell_cover(
    boxes: np.ndarray,
    fp_res: np.ndarray,
    fp_nres: np.ndarray,
    fp_other: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (tr, tn, has_unknown_overlap) per 10m cell box."""
    shares = []
    for fps in (fp_res, fp_nres):
        v = np.zeros(len(boxes), dtype=np.float64)
        if len(fps):
            ci, fi = STRtree(fps).query(boxes, predicate="intersects")
            if len(ci):
                order = np.argsort(ci, kind="stable")
                ci, fi = ci[order], fi[order]
                starts = np.r_[0, np.nonzero(np.diff(ci))[0] + 1]
                ends = np.r_[starts[1:], len(ci)]
                for a0, a1 in zip(starts, ends):
                    v[ci[a0]] = shapely.area(shapely.intersection(boxes[ci[a0]], shapely.union_all(fps[fi[a0:a1]])))
        shares.append(v / (CELL_SIZE_M * CELL_SIZE_M))

    oth = np.zeros(len(boxes), dtype=bool)
    if len(fp_other):
        ci, fi = STRtree(fp_other).query(boxes, predicate="intersects")
        if len(ci):
            areas = shapely.area(shapely.intersection(boxes[ci], fp_other[fi]))
            oth[np.unique(ci[areas > 0])] = True
    return shares[0], shares[1], oth


class EmptyTileSampler:
    """Randomly samples clean empty 10m tiles within a region box to match 1:1:1 balance."""

    def __init__(self, seed: int = 42, share_max: float = EMPTY_SHARE_THRESHOLD) -> None:
        self.seed = seed
        self.share_max = share_max

    def sample_ae_empty(
        self,
        region: str,
        bbox: tuple[float, float, float, float],
        need: int,
        overture_parquet: Path,
        ae_raster_path: Path,
        taken_xy: set[tuple[int, int]],
        seed_offset: int = 0,
    ) -> pd.DataFrame:
        with rasterio.open(ae_raster_path) as src:
            crs = str(src.crs)
            transform = src.transform
            height, width = src.height, src.width
            raw0 = src.read(1)
            nodata = src.nodata

        rr, cc = np.mgrid[0:height, 0:width]
        rr, cc = rr.ravel(), cc.ravel()
        cx = transform.c + (cc + 0.5) * CELL_SIZE_M
        cy = transform.f - (rr + 0.5) * CELL_SIZE_M
        lon, lat = pyproj.Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(cx, cy)
        x0, y0, x1, y1 = bbox
        valid = (raw0 != nodata).ravel() if nodata is not None else np.ones(height * width, dtype=bool)
        inb = np.nonzero((lon >= x0) & (lon <= x1) & (lat >= y0) & (lat <= y1) & valid)[0]

        ovt = pd.read_parquet(overture_parquet, columns=["id", "class", "wkt"]).drop_duplicates("id")
        tr = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        geoms = shapely.transform(
            shapely.from_wkt(ovt["wkt"].to_numpy()),
            lambda xy: np.column_stack(tr.transform(xy[:, 0], xy[:, 1])),
        )
        y_res = np.array([map_overture_class(c)[1] for c in ovt["class"]], dtype=object)
        fp_res = geoms[y_res == 1]
        fp_nres = geoms[y_res == 0]
        fp_other = geoms[pd.isna(y_res)]

        rng = np.random.default_rng(self.seed + seed_offset)
        order = rng.permutation(len(inb))
        acc: list[int] = []
        tr_list: list[float] = []
        tn_list: list[float] = []
        pos = 0

        while len(acc) < need and pos < len(order):
            batch = order[pos : pos + max(4 * (need - len(acc)), 2000)]
            pos += len(batch)
            cand = inb[batch]
            if taken_xy:
                keep = np.array([(int(round(cx[i])), int(round(cy[i]))) not in taken_xy for i in cand], dtype=bool)
                cand = cand[keep]
            if len(cand) == 0:
                continue
            boxes = shapely.box(cx[cand] - 5.0, cy[cand] - 5.0, cx[cand] + 5.0, cy[cand] + 5.0)
            tr_s, tn_s, oth = compute_cell_cover(boxes, fp_res, fp_nres, fp_other)
            ok = ((tr_s + tn_s) < self.share_max) & (~oth)
            hit = np.nonzero(ok)[0][: need - len(acc)]
            acc.extend(cand[hit].tolist())
            tr_list.extend(tr_s[hit].tolist())
            tn_list.extend(tn_s[hit].tolist())

        if len(acc) < need:
            raise RuntimeError(f"{region}: only {len(acc)} empty tiles found, {need} needed")

        sel = np.array(acc, dtype=int)
        return pd.DataFrame(
            {
                "region": region,
                "utm_x": np.round(cx[sel]).astype(int),
                "utm_y": np.round(cy[sel]).astype(int),
                "bidx": -1,
                "tr": np.array(tr_list, dtype=np.float32),
                "tn": np.array(tn_list, dtype=np.float32),
                "tc": "empty",
                "bal": True,
            }
        )
