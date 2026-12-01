#!/usr/bin/env python3
"""Data for the 'How GHSL labels non-residential' simulator (section 2 of gt_flow.html).

Every layer is a real raster or is computed from one. Nothing is synthetic.

  input image      GHS-composite-S2 L1C 2017-2018 R2020A, UTM 10 m (the 'S2CMP' that GHSL R2023 classifies),
                   band order red, green, blue, NIR (Corbane et al. 2020, Data in Brief). Read over HTTP from the JRC FTP.
  GHSL outputs     GHS-BUILT-S E2018 R2023A 10 m, GHS-BUILT-S-NRES E2018 R2023A 10 m (0/1 flag)
                   (local tiles in data/ghsl/, ESRI:54009), resampled nearest onto the composite's UTM grid.
  footprints       Overture 2026-10-21.0 NYC_NE box, labels from the week-18 run (outputs/week18_labels_v2_unknown/latest).

Method reference: Pesaresi et al. 2024, Int. J. Digital Earth 17(1), doi:10.1080/17538947.2024.2390454, sec. 4.1.1 (SML),
4.2.2 (fBU) and 4.2.3 (residential vs non-residential). Features the paper names but does not parameterise (PANTEX window,
corner detector, segmentation) are re-implemented here with the parameters written below; the page says so.
"""
import base64
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
from rasterio.windows import from_bounds
from scipy import ndimage as ndi
from shapely import wkt as swkt
from shapely.ops import transform as stransform

H = Path(__file__).resolve().parent
ROOT = H.parents[1]
S2 = ("/vsicurl/https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/GHS_composite_S2_L1C_2017-2018_GLOBE_R2020A/"
      "GHS_composite_S2_L1C_2017-2018_GLOBE_R2020A_UTM_10/V1-0/18T/18T_UTM.vrt")
TILE = "E2018_GLOBE_R2023A_54009_10_V1_0_R5_C12.tif"
GH = {"built": ROOT / f"data/ghsl/built_s_tiles/GHS_BUILT_S_{TILE}",
      "nres": ROOT / f"data/ghsl/built_s_nres_tiles/GHS_BUILT_S_NRES_{TILE}"}
RUN = (ROOT / "outputs/week18_labels_v2_unknown/latest").resolve()
UTM = "EPSG:32618"
N, PAD, PX = 250, 30, 10.0          # 250 x 250 px = 2.5 km; 300 m pad so 100 m filters see real neighbours at the edge
SCALE = 3500.0                      # TOA reflectance x 1e4 -> 0..255, same for both sites
SITES = {"wv": dict(name="West Village – Chelsea", lonlat=(-73.9962, 40.73625)),
         "lic": dict(name="Long Island City – Sunnyside Yard", lonlat=(-73.935, 40.745))}
SE = [3, 5, 10]                     # DMP scales in px: 30, 50, 100 m (the paper: 'scales from 10 to 100 m')
PANTEX_WIN = 7                      # 70 m window (not given in the paper)
SHORT = [(0, 1), (1, 0), (1, 1), (1, -1)]          # 10-14 m displacement
LONG = [(0, 3), (3, 0), (2, 2), (2, -2)]           # 28-30 m displacement

to_utm = Transformer.from_crs("EPSG:4326", UTM, always_xy=True)
utm_ll = Transformer.from_crs(UTM, "EPSG:4326", always_xy=True)


def pack(a):
    return base64.b64encode(gzip.compress(np.ascontiguousarray(a).tobytes(), 9)).decode()


def rec_open(f, size):
    """Opening by reconstruction: erosion, then geodesic dilation under f until stable."""
    m = ndi.grey_erosion(f, size=(size, size))
    while True:
        n = np.minimum(ndi.grey_dilation(m, size=(3, 3)), f)
        if np.array_equal(n, m):
            return m
        m = n


def rec_close(f, size):
    return 255 - rec_open(255 - f, size)


def contrast(L, d):
    dy, dx = d
    s = np.roll(np.roll(L, -dy, 0), -dx, 1)
    return ndi.uniform_filter((L - s) ** 2, PANTEX_WIN)


def harris(L, sigma=1.0, k=0.04):
    gy, gx = np.gradient(L)
    xx, yy, xy = (ndi.gaussian_filter(v, sigma) for v in (gx * gx, gy * gy, gx * gy))
    return xx * yy - xy * xy - k * (xx + yy) ** 2


def site(key, cfg):
    x, y = to_utm.transform(*cfg["lonlat"])
    x0 = round(x / 10) * 10 - N * PX / 2; y1 = round(y / 10) * 10 + N * PX / 2
    M = N + 2 * PAD
    src = rasterio.open(S2)
    a = src.read(window=from_bounds(x0 - PAD * PX, y1 + PAD * PX - M * PX, x0 + (N + PAD) * PX, y1 + PAD * PX, src.transform),
                 boundless=True, fill_value=0).astype(np.float64)
    assert a.shape == (4, M, M), a.shape
    assert (a[:, PAD:-PAD, PAD:-PAD] > 0).all(), "composite gap inside site"
    R, G, B, NIR = a                                   # Corbane et al. 2020: band 1 red, 2 green, 3 blue, 4 NIR
    u8 = lambda v: np.clip(np.round(v / SCALE * 255), 0, 255).astype(np.uint8)
    r8, g8, b8, n8 = u8(R), u8(G), u8(B), u8(NIR)
    L = np.maximum(np.maximum(r8, g8), b8)             # luminance = max(R,G,B): our choice; the paper uses this form only in its water index S2w

    # DMP: differences between successive openings / closings by reconstruction
    op = [L] + [rec_open(L, s) for s in SE]
    cl = [L] + [rec_close(L, s) for s in SE]
    dmp_b = [(op[i].astype(int) - op[i + 1]).clip(0, 255).astype(np.uint8) for i in range(len(SE))]
    dmp_d = [(cl[i + 1].astype(int) - cl[i]).clip(0, 255).astype(np.uint8) for i in range(len(SE))]

    # PANTEX: min over displacement vectors of GLCM contrast in a window (Pesaresi et al. 2008)
    Lf = L.astype(np.float64)
    pt_s = np.min([contrast(Lf, d) for d in SHORT], 0)
    pt_l = np.min([contrast(Lf, d) for d in LONG], 0)
    hr = harris(Lf)
    corner = np.log10(1 + np.maximum(hr, 0))           # Harris corner response, log scale

    # GHSL rasters onto the same UTM grid (nearest)
    T = from_origin(x0 - PAD * PX, y1 + PAD * PX, PX, PX)
    gh = {}
    for k, p in GH.items():
        with rasterio.open(p) as s:
            dst = np.full((M, M), 255, np.uint8)
            reproject(rasterio.band(s, 1), dst, dst_transform=T, dst_crs=UTM, resampling=Resampling.nearest, src_nodata=255, dst_nodata=255)
            gh[k] = dst
    crop = lambda v: v[PAD:-PAD, PAD:-PAD]
    built, nres = crop(gh["built"]), crop(gh["nres"])
    assert built.max() <= 100 and set(np.unique(nres)) <= {0, 1}, (built.max(), np.unique(nres))

    # 100 m generalisation kernels (25 x 25 blocks)
    blk = lambda v: crop(v).astype(np.float64).reshape(N // 10, 10, N // 10, 10).mean((1, 3))
    zone = dict(built=blk(gh["built"]) / 100, pt_s=blk(pt_s), pt_l=blk(pt_l), corner=blk(corner))
    zone["imb"] = zone["pt_l"] / (zone["pt_s"] + 1.0)

    # segments: marker watershed on the morphological gradient of luminance (paper: watershed on inverse CSL saliency)
    grad = (ndi.grey_dilation(L, size=(3, 3)).astype(int) - ndi.grey_erosion(L, size=(3, 3))).clip(0, 255).astype(np.uint8)
    flat, _ = ndi.label(grad <= 3)                       # flat zones are markers ...
    mn = (grad == ndi.minimum_filter(grad, 5)) & (flat == 0)
    m2, _ = ndi.label(mn)                                # ... plus local minima (5 x 5) where no flat zone exists
    markers = np.where(flat > 0, flat, np.where(m2 > 0, m2 + flat.max(), 0)).astype(np.int32)
    seg = ndi.watershed_ift(grad, markers)
    seg = crop(seg)
    _, seg = np.unique(seg, return_inverse=True); seg = seg.reshape(N, N).astype(np.int32) + 1
    ns = seg.max(); idx = np.arange(1, ns + 1)
    area = ndi.sum(np.ones_like(seg), seg, idx)
    edges = np.zeros(ns + 1)
    for d in (0, 1):
        A, Bn = (seg[:, :-1], seg[:, 1:]) if d else (seg[:-1, :], seg[1:, :])
        diff = A != Bn
        edges += np.bincount(A[diff], minlength=ns + 1) + np.bincount(Bn[diff], minlength=ns + 1)
    edges += np.bincount(np.r_[seg[0], seg[-1], seg[:, 0], seg[:, -1]], minlength=ns + 1)   # site border counts as edge
    perim = edges[1:] * PX
    compact = 4 * np.pi * area * PX * PX / perim ** 2
    bnd = np.zeros_like(seg, bool)
    bnd[:-1] |= seg[:-1] != seg[1:]; bnd[1:] |= seg[1:] != seg[:-1]; bnd[:, :-1] |= seg[:, :-1] != seg[:, 1:]; bnd[:, 1:] |= seg[:, 1:] != seg[:, :-1]
    bnd[0] = bnd[-1] = bnd[:, 0] = bnd[:, -1] = True
    dist = ndi.distance_transform_edt(~bnd)
    disk = (2 * ndi.maximum(dist, seg, idx) + 1) * PX       # diameter of the largest disk inside the segment, metres
    mR, mG, mB = (ndi.mean(crop(v), seg, idx) for v in (R, G, B))
    mbuilt = ndi.mean(built.astype(float), seg, idx) / 100
    segs = np.c_[area, np.round(mbuilt, 3), np.round(compact, 3), disk, np.round(mR), np.round(mG), np.round(mB)]

    # Overture footprints with week-18 labels: 1 res, 2 non-res, 3 unknown (pixel centre inside footprint)
    lon0, lat0 = utm_ll.transform(x0, y1 - N * PX); lon1, lat1 = utm_ll.transform(x0 + N * PX, y1)
    ov = pd.read_parquet(ROOT / "datasets/overture_all_buildings/NYC_NE.parquet", columns=["id", "wkt", "lon", "lat"])
    ov = ov[(ov.lon > lon0 - .005) & (ov.lon < lon1 + .005) & (ov.lat > lat0 - .005) & (ov.lat < lat1 + .005)]
    lab = pd.read_parquet(RUN / "artifacts/buildings.parquet", columns=["id", "region", "y_res"])
    lab = lab[lab.region.str.startswith("NYC")].set_index("id").y_res
    f = lambda xx, yy, z=None: to_utm.transform(xx, yy)
    shapes = []
    for i, w in zip(ov.id, ov.wkt):
        v = 3 if i not in lab.index else (1 if lab[i] == 1 else 2)
        shapes.append((stransform(f, swkt.loads(w)), v))
    shapes.sort(key=lambda s: s[1] == 3)                 # labelled last-drawn wins over unknown where footprints overlap
    fp = rasterize(shapes[::-1], out_shape=(N, N), transform=from_origin(x0, y1, PX, PX), fill=0, dtype="uint8")

    stats = dict(n_seg=int(ns),
                 built_px=int((built > 0).sum()), nres_px=int((nres > 0).sum()),
                 fp=dict(res=int((fp == 1).sum()), nres=int((fp == 2).sum()), unknown=int((fp == 3).sum())))
    print(key, stats)
    return dict(name=cfg["name"], lonlat=cfg["lonlat"], utm_origin=[x0, y1], bounds_ll=[lon0, lat0, lon1, lat1], stats=stats,
                px=dict(r=pack(crop(r8)), g=pack(crop(g8)), b=pack(crop(b8)), n=pack(crop(n8)), built=pack(built), nres=pack(nres),
                        fp=pack(fp), seg=pack(seg.astype(np.uint16)),
                        db=[pack(crop(v)) for v in dmp_b], dd=[pack(crop(v)) for v in dmp_d]),
                zone={k: np.round(v, 2).ravel().tolist() for k, v in zone.items()},
                segs=segs.ravel().tolist())


out = dict(meta=dict(n=N, px=PX, scale=SCALE, se_m=[s * PX for s in SE], pantex_win_m=PANTEX_WIN * PX,
                     short=SHORT, long=LONG, run=str(RUN.relative_to(ROOT)),
                     seg_cols=["area_px", "built", "compact", "disk_m", "R", "G", "B"]),
           sites={k: site(k, v) for k, v in SITES.items()})
p = H / "data/ghsl_sim.json"
p.write_text(json.dumps(out, separators=(",", ":"), allow_nan=False))
print("MB", round(p.stat().st_size / 1e6, 2))
