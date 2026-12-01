#!/usr/bin/env python3
"""Degree of urbanisation (GHS-SMOD E2025 R2023A, 1 km) of the week-18 ground truth, by class, at three pipeline stages.

  usable     labelled buildings that pass step 3 (both grids), weighted by footprint area
  kept       buildings kept by area 1:1 balancing, weighted by footprint area
  scored     balanced AlphaEarth 10 m cells (what models are scored on)
plus the whole study box (all 1 km SMOD cells whose centre is inside the box), as context.

Writes outputs/week18_smod_mix/smod_mix.json and prints the tables.
  python scripts/measure_week18_smod_mix.py
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyproj
import rasterio

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_building_type_dataset as bt

R = ROOT / "outputs/week18_labels_v2_unknown/20261119_073429"
SMOD = ROOT / "data/ghsl/smod/GHS_SMOD_E2025_GLOBE_R2023A_54009_1000_V2_0.tif"
OUT = ROOT / "outputs/week18_smod_mix"; OUT.mkdir(parents=True, exist_ok=True)
L2 = {30: "urban centre", 23: "dense urban cluster", 22: "semi-dense urban cluster", 21: "suburban / peri-urban",
      13: "rural cluster", 12: "low-density rural", 11: "very low-density rural", 10: "water"}
L1 = {30: "urban centre", 23: "urban cluster", 22: "urban cluster", 21: "urban cluster", 13: "rural", 12: "rural", 11: "rural", 10: "water"}
L1_ORDER = ["urban centre", "urban cluster", "rural", "water"]

src = rasterio.open(SMOD); band = src.read(1); T = src.transform; nod = src.nodata
to_moll = pyproj.Transformer.from_crs("EPSG:4326", "ESRI:54009", always_xy=True)
def smod_at(mx, my):
    c = ((np.asarray(mx) - T.c) / T.a).astype(int); r = ((np.asarray(my) - T.f) / T.e).astype(int)
    ok = (r >= 0) & (r < band.shape[0]) & (c >= 0) & (c < band.shape[1])
    v = np.full(len(c), -1); v[ok] = band[r[ok], c[ok]]; return v

lab = pd.read_parquet(R / "artifacts/buildings.parquet", columns=["region", "crs", "lon", "lat", "y_res", "area", "ok", "kept"])
lab["smod"] = smod_at(*to_moll.transform(lab.lon.to_numpy(), lab.lat.to_numpy()))
ae = pd.read_parquet(R / "artifacts/ae_tiles.parquet", columns=["region", "utm_x", "utm_y", "tc", "bal"]); ae = ae[ae.bal].copy()
crs = lab.drop_duplicates("region").set_index("region").crs.to_dict(); ae["smod"] = -1
for reg, idx in ae.groupby("region").groups.items():
    tr = pyproj.Transformer.from_crs(crs[reg], "ESRI:54009", always_xy=True)
    ae.loc[idx, "smod"] = smod_at(*tr.transform(ae.loc[idx, "utm_x"].to_numpy(float), ae.loc[idx, "utm_y"].to_numpy(float)))
assert (lab.smod >= 0).all() and (ae.smod >= 0).all(), "points outside the SMOD raster"

def mix(codes, w=None, level=L1, order=L1_ORDER):
    s = pd.Series(np.ones(len(codes)) if w is None else np.asarray(w, float), index=pd.Series(codes).map(level).fillna("other").to_numpy())
    return (s.groupby(level=0).sum() / s.sum()).reindex(order).fillna(0)

stages = {
    "usable": {c: (lab.ok & (lab.y_res == y)) for c, y in (("res", 1), ("nres", 0))},
    "kept": {c: (lab.kept & (lab.y_res == y)) for c, y in (("res", 1), ("nres", 0))},
}
rows = []
for st, m in stages.items():
    for c, mm in m.items():
        rows.append(dict(stage=st, cls=c, **mix(lab.smod[mm], lab.area[mm]).to_dict()))
for c in ("res", "nres"):
    rows.append(dict(stage="scored", cls=c, **mix(ae.smod[ae.tc == c]).to_dict()))
pooled = pd.DataFrame(rows).set_index(["stage", "cls"])

# whole boxes as context: share of 1 km SMOD cells inside each box (by cell centre)
box_rows = []
to_ll = pyproj.Transformer.from_crs("ESRI:54009", "EPSG:4326", always_xy=True)
for reg, (x0, y0, x1, y1) in bt.US_REGIONS.items():
    lo = np.r_[x0, x1, x1, x0]; la = np.r_[y0, y0, y1, y1]; mx, my = to_moll.transform(lo, la)
    c0, c1 = int((mx.min() - T.c) / T.a) - 1, int((mx.max() - T.c) / T.a) + 2; r0, r1 = int((my.max() - T.f) / T.e) - 1, int((my.min() - T.f) / T.e) + 2
    rr, cc = np.mgrid[r0:r1, c0:c1]; cx, cy = T.c + (cc + .5) * T.a, T.f + (rr + .5) * T.e
    lon, lat = to_ll.transform(cx.ravel(), cy.ravel()); inb = (lon >= x0) & (lon <= x1) & (lat >= y0) & (lat <= y1)
    v = band[rr.ravel()[inb], cc.ravel()[inb]]
    box_rows.append(dict(box=reg, cells_1km=int(inb.sum()), **mix(v).to_dict()))
whole = pd.DataFrame(box_rows).set_index("box")

# per box, scored cells: share in urban centre and in rural by class, and the gap
pb = []
for reg, s in ae.groupby("region"):
    r_, n_ = mix(s.smod[s.tc == "res"]), mix(s.smod[s.tc == "nres"])
    pb.append(dict(box=reg, res_urban_centre=r_["urban centre"], nres_urban_centre=n_["urban centre"],
                   res_urban_cluster=r_["urban cluster"], nres_urban_cluster=n_["urban cluster"], res_rural=r_["rural"], nres_rural=n_["rural"],
                   gap_urban_centre_pts=100 * (n_["urban centre"] - r_["urban centre"]),
                   box_urban_centre=whole.loc[reg, "urban centre"]))
per_box = pd.DataFrame(pb).set_index("box")

# L2 detail, scored cells
l2 = pd.DataFrame({c: mix(ae.smod[ae.tc == c], level=L2, order=list(L2.values())) for c in ("res", "nres")})

pd.set_option("display.width", 200)
print("Pooled, ten boxes (shares; buildings weighted by footprint area):"); print((pooled * 100).round(1))
print("\nScored cells, SMOD level 2 (%):"); print((l2 * 100).round(1))
print("\nPer box, scored cells (%):"); print((per_box * 100).round(1).assign(gap_urban_centre_pts=per_box.gap_urban_centre_pts.round(1)))
print("\nWhole boxes, share of 1 km cells (%):"); print((whole.drop(columns="cells_1km") * 100).round(1))
json.dump(dict(smod=str(SMOD.relative_to(ROOT)), run=str(R.relative_to(ROOT)), pooled=pooled.reset_index().to_dict(orient="records"),
               scored_l2=l2.to_dict(), per_box=per_box.reset_index().to_dict(orient="records"), whole_box=whole.reset_index().to_dict(orient="records")),
          open(OUT / "smod_mix.json", "w"), indent=1, default=float)
print("\nwrote", OUT / "smod_mix.json")
