#!/usr/bin/env python3
"""Real model inputs for two cells in the canvas's NYC window (Greenwich Village / Chelsea). No schematic data.

  inputs_buildings.png  week-19 inputs for one kept non-residential building cell:
                        Overture labels rasterised on the AlphaEarth 10 m grid (centre-in-footprint, week-18 rule) with the
                        50 / 100 / 200 m rings, the AlphaEarth embedding (3 principal components of the 64 bands as RGB),
                        the Sentinel-2 summer-2018 mosaic with the footprint and the exact chip window the cues are read from,
                        and the per-pixel versions of the week-9 cues inside that chip. The cue values printed are the cell's
                        stored week-19 inputs; the script recomputes them from the chip and asserts they match.
  inputs_empty.png      week-20 inputs for a real empty cell (from the week-20 run) near the window: labels + rings, embedding.

Sources: datasets/aef_box_rasters/NYC_NE.tif · datasets/overture_all_buildings/NYC_NE.parquet · week-18 labels ·
outputs/week19_tile_features/latest (inputs) · outputs/week20_three_way_reg/20261120_033641 (empty cells) ·
week-9 Sentinel-2 mosaic NYC_NE_bgrn.tif. Style: data-visualization-principles (teal residential, ochre non-residential).
  python presentation/make_input_examples.py
"""
import importlib.util, json, sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyproj
import rasterio
import rasterio.features
import shapely
from matplotlib.patches import Circle, Rectangle
from rasterio.windows import from_bounds

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_building_bbox_grid_dataset as bg
spec = importlib.util.spec_from_file_location("w9", ROOT / "scripts/run_week9_ae_s2_nres_loro.py")
w9 = importlib.util.module_from_spec(spec); sys.modules["w9"] = w9; spec.loader.exec_module(w9)

OUT = ROOT / "presentation/figures/inputs"; OUT.mkdir(parents=True, exist_ok=True)
REG, CRS = "NYC_NE", "EPSG:32618"
W18 = ROOT / "outputs/week18_labels_v2_unknown/20261119_073429"
F19 = (ROOT / "outputs/week19_tile_features/latest").resolve()
W20 = ROOT / "outputs/week20_three_way_reg/20261120_033641"
MOS = ROOT / "outputs/week9_ae_s2_nres_loro/20261113_055624/artifacts/s2_mosaics/NYC_NE_bgrn.tif"
FLOW = json.loads((ROOT / "presentation/canvas/data/flow_data.json").read_text())["meta"]
INK, MUTED, GRID = "#15202b", "#5b6875", "#c5ccd3"
RES_C, NRES_C, EMPTY_C, CELL_C = "#1f8fa3", "#b8701f", "#9aa5b1", "#15202b"
RAMP = mpl.colors.LinearSegmentedColormap.from_list("ink", ["#f2f5f7", "#5b7186", "#15202b"])
plt.rcParams.update({"font.size": 15, "axes.titlesize": 16, "axes.titleweight": "bold", "axes.titlelocation": "left", "text.color": INK})
HALF = 230.0                                                              # half-width of the context patches, metres

to_utm = pyproj.Transformer.from_crs("EPSG:4326", CRS, always_xy=True)
wx0, wy0 = to_utm.transform(FLOW["window"][0], FLOW["window"][1]); wx1, wy1 = to_utm.transform(FLOW["window"][2], FLOW["window"][3])
wcx, wcy = (wx0 + wx1) / 2, (wy0 + wy1) / 2

# ---------------- data
lab = pd.read_parquet(W18 / "artifacts/buildings.parquet", columns=["id", "region", "y_res", "kept"])
lab = lab[lab.region == REG]
ov = pd.read_parquet(ROOT / f"datasets/overture_all_buildings/{REG}.parquet", columns=["id", "wkt", "lon", "lat"]).drop_duplicates("id")
x_all, y_all = to_utm.transform(ov.lon.to_numpy(), ov.lat.to_numpy())
ov = ov[(np.abs(x_all - wcx) < 1500) & (np.abs(y_all - wcy) < 1500)].copy()
ov["geom"] = shapely.transform(shapely.from_wkt(ov.wkt.to_numpy()), lambda xy: np.column_stack(to_utm.transform(xy[:, 0], xy[:, 1])))
yres = lab.set_index("id").y_res; ov["cls"] = ov.id.map(yres).map({1: 1, 0: 2}).fillna(3).astype(int)   # 1 res, 2 non-res, 3 unknown

feat = pd.read_parquet(F19 / "checkpoints" / f"{REG}.parquet")
A = [f"A{i:02d}" for i in range(64)]
src = rasterio.open(ROOT / f"datasets/aef_box_rasters/{REG}.tif"); T = src.transform

def patch(cx, cy):
    """AE + label raster on the AlphaEarth grid, +-HALF m around (cx, cy)."""
    win = from_bounds(cx - HALF, cy - HALF, cx + HALF, cy + HALF, T).round_offsets().round_lengths()
    emb = bg.dequantize(src.read(window=win)).astype(np.float32); Tw = src.window_transform(win)
    lab_r = rasterio.features.rasterize(((g, c) for g, c in sorted(zip(ov.geom, ov.cls), key=lambda t: -t[1])),
                                        out_shape=emb.shape[1:], transform=Tw, fill=0, dtype="uint8")   # labelled drawn last wins
    ext = (Tw.c, Tw.c + emb.shape[2] * 10, Tw.f - emb.shape[1] * 10, Tw.f)
    return emb, lab_r, ext

def pca_rgb(emb):
    X = emb.reshape(64, -1).T; X = X - X.mean(0); _, _, Vt = np.linalg.svd(X, full_matrices=False)
    P = X @ Vt[:3].T; lo, hi = np.percentile(P, 2, 0), np.percentile(P, 98, 0)
    return np.clip((P - lo) / (hi - lo), 0, 1).reshape(emb.shape[1], emb.shape[2], 3)

LAB_CMAP = mpl.colors.ListedColormap(["#ffffff", RES_C, NRES_C, "#dde2e7"])
def draw_labels(ax, lab_r, ext, cx, cy, rings=True):
    ax.imshow(lab_r, cmap=LAB_CMAP, vmin=0, vmax=3, extent=ext, interpolation="nearest")
    if rings:
        for r in (50, 100, 200): ax.add_patch(Circle((cx, cy), r, fill=False, ec=INK, lw=1.2, ls=(0, (4, 3)) if r > 50 else "-"))
        for r, t in ((50, "50 m"), (100, "100 m"), (200, "200 m")): ax.text(cx + r * .707 + 4, cy + r * .707 + 4, t, fontsize=13, color=INK, weight="bold")
    ax.add_patch(Rectangle((cx - 5, cy - 5), 10, 10, fc=CELL_C, ec="white", lw=1.2, zorder=5))

def frame(ax, cx, cy, half=HALF):
    ax.set_xlim(cx - half, cx + half); ax.set_ylim(cy - half, cy + half); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_color(GRID)

# ---------------- example 1: a kept non-residential building cell inside the canvas window, with valid Sentinel-2 cues
inwin = feat[(feat.utm_x.between(wx0, wx1)) & (feat.utm_y.between(wy0, wy1)) & feat.bal & (feat.tc == "nres") & (feat.s2_ok == 1)]
bid = inwin.groupby("bidx").size().idxmax()                                 # the building with most scored cells in the window
rows = inwin[inwin.bidx == bid]
bgeom = ov.set_index("id").loc[rows.building_id.iloc[0], "geom"]
c = shapely.centroid(bgeom); cell = rows.iloc[((rows.utm_x - c.x) ** 2 + (rows.utm_y - c.y) ** 2).argmin()]
cx, cy = float(cell.utm_x), float(cell.utm_y)

# Sentinel-2 chip exactly as week 19 builds it (building bounding box, padded to >= 8 x 8 pixels)
mos = rasterio.open(MOS)
minx, miny, maxx, maxy = bgeom.bounds; rb = (minx, miny, maxx, maxy)
win = from_bounds(*rb, transform=mos.transform)
if win.width < 8 or win.height < 8:
    ccx, ccy = (rb[0] + rb[2]) / 2, (rb[1] + rb[3]) / 2
    pad = max(mos.res[0] * 8, (rb[2] - rb[0]) / 2, (rb[3] - rb[1]) / 2)
    rb = (ccx - pad, ccy - pad, ccx + pad, ccy + pad); win = from_bounds(*rb, transform=mos.transform)
chip = mos.read(window=win, boundless=True, fill_value=0).astype(np.float32)
f = w9._features_from_chip(chip[0], chip[1], chip[2], chip[3], area_m2=float(cell.fp_area_m2), compactness=float(cell.fp_compactness))
for k in ["s2_blue", "s2_green", "s2_red", "s2_nir", "s2_brightness", "s2_blue_dom", "s2_ndvi", "s2_contrast_small", "s2_contrast_ratio", "s2_nres_score"]:
    assert abs(f[k] - float(cell[k])) <= 1e-4 * max(1, abs(f[k])), (k, f[k], float(cell[k]))   # same numbers the model received
cw = mos.window_transform(win); chip_ext = (cw.c, cw.c + chip.shape[2] * 10, cw.f - chip.shape[1] * 10, cw.f)

ctx = mos.read(window=from_bounds(cx - HALF, cy - HALF, cx + HALF, cy + HALF, mos.transform), boundless=True, fill_value=0).astype(np.float32)
def s2rgb(a):
    rgb = np.stack([a[2], a[1], a[0]], -1); lo, hi = np.percentile(rgb[rgb > 0], [2, 98]); return np.clip((rgb - lo) / (hi - lo), 0, 1)

DIV = mpl.colors.LinearSegmentedColormap.from_list("div", ["#3b6ea8", "#f4f6f8", "#a8553b"])
def top_row(fig, gs, cx, cy, emb, lab_r, ext, ctx, vec, fp=None, chip_ext=None, s2_title="Sentinel-2 summer 2018"):
    """Four panels: labels + rings, embedding (3 PCs as RGB) + rings, Sentinel-2 context, the cell's 64 numbers."""
    ax = fig.add_subplot(gs[0]); draw_labels(ax, lab_r, ext, cx, cy); frame(ax, cx, cy); ax.set_title("Labels, 10 m")
    ax = fig.add_subplot(gs[1]); ax.imshow(pca_rgb(emb), extent=ext, interpolation="nearest")
    for r in (50, 100, 200): ax.add_patch(Circle((cx, cy), r, fill=False, ec="white", lw=1.3, ls=(0, (4, 3)) if r > 50 else "-"))
    ax.add_patch(Rectangle((cx - 5, cy - 5), 10, 10, fc=CELL_C, ec="white", lw=1.2, zorder=5)); frame(ax, cx, cy); ax.set_title("Embedding (3 PCs)")
    ax = fig.add_subplot(gs[2]); ax.imshow(s2rgb(ctx), extent=(cx - HALF, cx + HALF, cy - HALF, cy + HALF), interpolation="nearest")
    if fp is not None: xs_, ys_ = fp.exterior.xy; ax.plot(xs_, ys_, color=NRES_C, lw=2.2)
    if chip_ext is not None: ax.add_patch(Rectangle((chip_ext[0], chip_ext[2]), chip_ext[1] - chip_ext[0], chip_ext[3] - chip_ext[2], fill=False, ec="white", lw=1.6, ls=(0, (3, 2))))
    ax.add_patch(Rectangle((cx - 5, cy - 5), 10, 10, fc=CELL_C, ec="white", lw=1.2, zorder=5)); frame(ax, cx, cy); ax.set_title(s2_title)
    ax = fig.add_subplot(gs[3]); m = float(np.abs(vec).max())
    ax.imshow(vec.reshape(8, 8), cmap=DIV, vmin=-m, vmax=m, interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_color(GRID)
    for k in range(9): ax.axhline(k - .5, color="white", lw=1); ax.axvline(k - .5, color="white", lw=1)
    ax.set_title("Its 64 numbers")
    ax.text(0, -.04, f"range {vec.min():+.2f} to {vec.max():+.2f}", transform=ax.transAxes, va="top", fontsize=14, color=MUTED)

emb, lab_r, ext = patch(cx, cy)
fig = plt.figure(figsize=(13.2, 6.6))
gs = fig.add_gridspec(2, 4, height_ratios=[1, 1], hspace=.36, wspace=.16)
top_row(fig, [gs[0, k] for k in range(4)], cx, cy, emb, lab_r, ext, ctx, cell[A].to_numpy(np.float32), fp=bgeom, chip_ext=chip_ext, s2_title="Sentinel-2 + window")
xs, ys = bgeom.exterior.xy
b, g_, r, n = [chip[i].copy() for i in range(4)]; bad = (b <= 0) & (g_ <= 0) & (r <= 0)
for a in (b, g_, r, n): a[bad] = np.nan
maps = [("Brightness", np.nanmean([b, g_, r], 0), f["s2_brightness"], "{:.0f}"), ("Blue dominance", b / (b + g_ + r), f["s2_blue_dom"], "{:.3f}"),
        ("NDVI", (n - r) / (n + r), f["s2_ndvi"], "{:.3f}"), ("Texture", .3 * r + .59 * g_ + .11 * b, f["s2_contrast_small"], "spread {:.0f}")]
for i, (nm, m_, v, fm) in enumerate(maps):
    ax = fig.add_subplot(gs[1, i]); ax.imshow(m_, cmap=RAMP, extent=chip_ext, interpolation="nearest")
    ax.plot(xs, ys, color=NRES_C, lw=1.8); ax.set_xlim(chip_ext[0], chip_ext[1]); ax.set_ylim(chip_ext[2], chip_ext[3])
    ax.set_xticks([]); ax.set_yticks([]); [sp.set_color(GRID) for sp in ax.spines.values()]
    ax.set_title(nm); ax.text(0, -.04, "input: " + fm.format(v), transform=ax.transAxes, va="top", fontsize=15, color=NRES_C, weight="bold")
fig.savefig(OUT / "inputs_buildings.png", dpi=220, bbox_inches="tight", pad_inches=.06); plt.close(fig)
print("building", rows.building_id.iloc[0], "cells in window", len(rows), "chip", chip.shape, "values ok")

# ---------------- example 2: a real week-20 empty cell, the one nearest the window centre
emp = pd.read_parquet(W20 / "checkpoints/empty_ae" / f"{REG}.parquet", columns=["utm_x", "utm_y", "tr", "tn"] + A)
e = emp.iloc[((emp.utm_x - wcx) ** 2 + (emp.utm_y - wcy) ** 2).argmin()]; ex, ey = float(e.utm_x), float(e.utm_y)
emb, lab_r, ext = patch(ex, ey)
r0, c0 = int((ext[3] - ey) // 10), int((ex - ext[0]) // 10)
assert np.allclose(emb[:, r0, c0], e[A].to_numpy(np.float32), atol=1e-6), "embedding mismatch"
ectx = mos.read(window=from_bounds(ex - HALF, ey - HALF, ex + HALF, ey + HALF, mos.transform), boundless=True, fill_value=0).astype(np.float32)
fig = plt.figure(figsize=(13.2, 3.45)); gs = fig.add_gridspec(1, 4, wspace=.14)
top_row(fig, [gs[0, k] for k in range(4)], ex, ey, emb, lab_r, ext, ectx, e[A].to_numpy(np.float32), s2_title="Sentinel-2 omitted")
fig.savefig(OUT / "inputs_empty.png", dpi=220, bbox_inches="tight", pad_inches=.06); plt.close(fig)
print("empty cell", ex, ey, "cover", e.tr + e.tn)
json.dump(dict(building_id=rows.building_id.iloc[0], cell=[cx, cy], chip_m=[chip.shape[2] * 10, chip.shape[1] * 10], area=float(cell.fp_area_m2),
               compactness=float(cell.fp_compactness), score=float(cell.s2_nres_score), cells_in_window=int(len(rows)),
               cues={k: float(cell[k]) for k in ["s2_brightness", "s2_blue_dom", "s2_ndvi", "s2_contrast_small", "s2_contrast_ratio"]},
               empty_cell=[ex, ey], empty_cover=float(e.tr + e.tn), empty_dist_m=float(np.hypot(ex - wcx, ey - wcy))),
          open(OUT / "inputs_examples.json", "w"), indent=1)
