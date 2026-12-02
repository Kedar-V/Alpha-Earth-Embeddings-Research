"""Ground-truth label mapping, area balancing, and 10m tile generation from Overture footprints."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyproj
import rasterio
import rasterio.features
import shapely
from shapely import STRtree

from ae_landuse.config import (
    AMBIGUOUS_CLASSES,
    CELL_SIZE_M,
    CLASS_TO_LABEL,
    EMPTY_SHARE_THRESHOLD,
    RES_LABELS,
)


def map_overture_class(raw_class: str | None) -> tuple[str | None, int | None]:
    """Map an Overture building class to (label, y_res) or (None, None) if unknown/ambiguous."""
    if raw_class is None or (isinstance(raw_class, float) and np.isnan(raw_class)):
        return None, None
    cls = str(raw_class).strip().lower()
    if not cls or cls in AMBIGUOUS_CLASSES:
        return None, None
    label = CLASS_TO_LABEL.get(cls)
    if label is None:
        return None, None
    return label, (1 if label in RES_LABELS else 0)


def classify_share_3way(
    pr: np.ndarray,
    pn: np.ndarray,
    threshold: float = EMPTY_SHARE_THRESHOLD,
) -> np.ndarray:
    """Assign 3-way class: 'empty' if pr + pn < threshold, else larger of 'res' / 'nres'."""
    pr_a = np.asarray(pr, dtype=np.float64)
    pn_a = np.asarray(pn, dtype=np.float64)
    return np.where((pr_a + pn_a) < threshold, "empty", np.where(pr_a >= pn_a, "res", "nres"))


def balance_area_one_to_one(buildings: pd.DataFrame, seed: int = 42) -> pd.Series:
    """Select 1:1 area-balanced residential vs non-residential buildings within a region."""
    rng = np.random.default_rng(seed)
    res_df = buildings[buildings["y_res"] == 1]
    nres_df = buildings[buildings["y_res"] == 0]
    res_area = float(res_df["area"].sum())
    nres_area = float(nres_df["area"].sum())

    kept = pd.Series(False, index=buildings.index)
    if res_area == 0 or nres_area == 0:
        return kept

    if res_area >= nres_area:
        major, minor, target = res_df, nres_df, nres_area
    else:
        major, minor, target = nres_df, res_df, res_area

    kept.loc[minor.index] = True
    order = rng.permutation(major.index.to_numpy())
    cum = major.loc[order, "area"].cumsum().to_numpy()
    cut = int(np.searchsorted(cum, target, side="left")) + 1
    kept.loc[order[:cut]] = True
    return kept


class LabelBuilder:
    """Builds balanced 10m AE tiles and building-index rasters for one study region."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed

    def build_region(
        self,
        region: str,
        overture_parquet: Path,
        ae_raster_path: Path,
    ) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
        """Return (tiles_df, buildings_df, bid_raster) for `region`."""
        ovt = pd.read_parquet(overture_parquet).drop_duplicates("id").reset_index(drop=True)
        mapped = [map_overture_class(c) for c in ovt["class"]]
        ovt["label"] = [m[0] for m in mapped]
        ovt["y_res"] = [m[1] for m in mapped]

        with rasterio.open(ae_raster_path) as src:
            crs = str(src.crs)
            transform = src.transform
            height, width = src.height, src.width
            raw0 = src.read(1)
            nodata = src.nodata

        tr = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        geoms = shapely.transform(
            shapely.from_wkt(ovt["wkt"].to_numpy()),
            lambda xy: np.column_stack(tr.transform(xy[:, 0], xy[:, 1])),
        )
        ovt["area"] = shapely.area(geoms)
        perim = shapely.length(geoms)
        ovt["compactness"] = np.where(perim > 0, 4.0 * np.pi * ovt["area"] / (perim * perim + 1e-12), np.nan)
        ovt["crs"] = crs
        ovt["region"] = region

        in_box_labelled = ovt["centroid_in_box"].astype(bool) & ovt["y_res"].notna()
        buildings = ovt[in_box_labelled].copy().reset_index(drop=True)
        buildings["y_res"] = buildings["y_res"].astype(int)
        buildings["kept"] = balance_area_one_to_one(buildings, seed=self.seed)

        kept_mask_ovt = ovt["id"].isin(set(buildings.loc[buildings["kept"], "id"]))
        kept_idx_map = dict(zip(buildings["id"], buildings.index))

        # Rasterize kept building indices onto the AE 10m grid
        kept_pairs = [
            (geoms[i], int(kept_idx_map[ovt.at[i, "id"]]))
            for i in np.nonzero(kept_mask_ovt.to_numpy())[0]
        ]
        bid_raster = rasterio.features.rasterize(
            kept_pairs,
            out_shape=(height, width),
            transform=transform,
            fill=-1,
            dtype="int32",
        )

        valid_ae = (raw0 != nodata) if nodata is not None else np.ones((height, width), dtype=bool)
        rr, cc = np.nonzero((bid_raster >= 0) & valid_ae)
        bidx = bid_raster[rr, cc]
        ux = transform.c + (cc + 0.5) * CELL_SIZE_M
        uy = transform.f - (rr + 0.5) * CELL_SIZE_M
        boxes = shapely.box(ux - 5.0, uy - 5.0, ux + 5.0, uy + 5.0)

        # Compute exact class footprint cover + unknown overlap
        y_ovt = ovt["y_res"].to_numpy()
        fp_res = geoms[y_ovt == 1]
        fp_nres = geoms[y_ovt == 0]
        fp_unk = geoms[pd.isna(y_ovt)]

        tr_share = self._union_share(boxes, fp_res)
        tn_share = self._union_share(boxes, fp_nres)
        unk_overlap = self._any_overlap(boxes, fp_unk)

        tc = classify_share_3way(tr_share, tn_share)
        scope = (~unk_overlap) & np.isin(tc, ["res", "nres"])

        tiles = pd.DataFrame(
            {
                "region": region,
                "utm_x": np.round(ux).astype(int),
                "utm_y": np.round(uy).astype(int),
                "bidx": bidx.astype(int),
                "tr": tr_share.astype(np.float32),
                "tn": tn_share.astype(np.float32),
                "tc": tc,
                "scope": scope,
            }
        )
        tiles = tiles[tiles["scope"]].drop(columns=["scope"]).reset_index(drop=True)
        tiles["bal"] = self._balance_tiles(tiles, seed=self.seed)
        return tiles, buildings, bid_raster

    @staticmethod
    def _union_share(boxes: np.ndarray, fps: np.ndarray) -> np.ndarray:
        out = np.zeros(len(boxes), dtype=np.float64)
        if len(fps) == 0 or len(boxes) == 0:
            return out
        ci, fi = STRtree(fps).query(boxes, predicate="intersects")
        if len(ci) == 0:
            return out
        order = np.argsort(ci, kind="stable")
        ci, fi = ci[order], fi[order]
        starts = np.r_[0, np.nonzero(np.diff(ci))[0] + 1]
        ends = np.r_[starts[1:], len(ci)]
        for a0, a1 in zip(starts, ends):
            out[ci[a0]] = shapely.area(shapely.intersection(boxes[ci[a0]], shapely.union_all(fps[fi[a0:a1]])))
        return out / (CELL_SIZE_M * CELL_SIZE_M)

    @staticmethod
    def _any_overlap(boxes: np.ndarray, fps: np.ndarray) -> np.ndarray:
        out = np.zeros(len(boxes), dtype=bool)
        if len(fps) == 0 or len(boxes) == 0:
            return out
        ci, fi = STRtree(fps).query(boxes, predicate="intersects")
        if len(ci) == 0:
            return out
        areas = shapely.area(shapely.intersection(boxes[ci], fps[fi]))
        out[np.unique(ci[areas > 0])] = True
        return out

    @staticmethod
    def _balance_tiles(tiles: pd.DataFrame, seed: int = 42) -> np.ndarray:
        rng = np.random.default_rng(seed)
        res_idx = tiles.index[tiles["tc"] == "res"].to_numpy()
        nres_idx = tiles.index[tiles["tc"] == "nres"].to_numpy()
        n = min(len(res_idx), len(nres_idx))
        bal = np.zeros(len(tiles), dtype=bool)
        if n > 0:
            bal[rng.choice(res_idx, size=n, replace=False)] = True
            bal[rng.choice(nres_idx, size=n, replace=False)] = True
        return bal
