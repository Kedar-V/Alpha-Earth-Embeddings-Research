"""Economic strata for stratified joint training (GDP per capita bands x within-city RWI fifths).

build_strata() tags every cohort tile (all splits) once and writes <out>/strata.parquet + strata_meta.json:
  gdppc      gridded GDP per capita (PPP) at the tile centre (same raster and sampling as eval.econ_report)
  gdp_band   fixed GDP-per-capita band (GDP_BANDS), comparable across countries; a tile without a value takes its
             city's median band
  rwi        Meta Relative Wealth Index of the nearest RWI cell within econ_report.RWI_MAX_KM (non-US countries)
  rwi_fifth  1..5 within the tile's city; 0 = no RWI value (all US tiles, unpopulated cells). The fifth edges are
             BUILT-UP-WEIGHTED: every GHSL BUILT-S 100 m pixel inside the city's tile extent takes the RWI of its
             nearest cell, and the edges split the city's built-up area into five equal parts. So "fifth 1" is the
             poorest 20 % of the city's built-up area, and tiles spread evenly over the fifths exactly when labelled
             tiles follow buildings. (Fifths of our own tiles would be balanced by construction and say nothing.)

fold_weights() turns the strata of one fold's training tiles into per-tile sampling weights. With temperature
tau (1 = natural tile counts, 0 = fully even):
  1. within each city, RWI fifth f gets a share of the city's draws proportional to s_f**tau * 0.2**(1 - tau)
     (s_f = the city's observed share of tiles in f); the city's total weight is unchanged; fifth-0 tiles keep 1
  2. across the fold, the GDP bands below `lift_below` (default $20k) keep their combined share, which is
     redistributed among them in proportion to n_b**tau (n_b = step-1 weighted tiles in b); bands above keep their
     natural share, so rich (mostly US) bands are not lifted along with the poor ones. lift_below=None treats every
     band this way.
  3. weights are capped at `cap` x their mean, so no small stratum is repeated without bound.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ae_landuse.config import PathsConfig

GDP_BANDS = (0.0, 5_000.0, 10_000.0, 15_000.0, 20_000.0, 40_000.0, 80_000.0, float("inf"))
GDP_LABELS = ("<5k", "5-10k", "10-15k", "15-20k", "20-40k", "40-80k", "80k+")
GHSL_MAX = 10_000.0  # BUILT-S m2 per 100 m pixel; anything above is nodata


def _band(v: np.ndarray) -> np.ndarray:
    """0-based GDP band index; -1 for NaN."""
    b = np.searchsorted(np.asarray(GDP_BANDS[1:-1]), v, side="right")
    return np.where(np.isfinite(v), b, -1)


def built_rwi_edges(lon: np.ndarray, lat: np.ndarray, pts: pd.DataFrame, ghsl_files: list[Path]) -> tuple[list[float] | None, float]:
    """Built-up-weighted RWI fifth edges over the lon/lat extent of one city's tiles: (4 edges or None, built km2)."""
    import pyproj
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.merge import merge
    from scipy.spatial import cKDTree

    from ae_landuse.eval.econ_report import EARTH_KM, RWI_MAX_KM, _xyz

    fwd = pyproj.Transformer.from_crs("EPSG:4326", "ESRI:54009", always_xy=True)
    inv = pyproj.Transformer.from_crs("ESRI:54009", "EPSG:4326", always_xy=True)
    lo0, lo1, la0, la1 = np.nanmin(lon), np.nanmax(lon), np.nanmin(lat), np.nanmax(lat)
    xs, ys = fwd.transform([lo0, lo1, lo0, lo1], [la0, la0, la1, la1])
    b = (min(xs), min(ys), max(xs), max(ys))
    srcs = [rasterio.open(f) for f in ghsl_files]
    try:
        hit = [s for s in srcs if not (s.bounds.right < b[0] or s.bounds.left > b[2] or s.bounds.top < b[1]
                                       or s.bounds.bottom > b[3])]
        if not hit:
            return None, 0.0
        arr, tr = merge(hit, bounds=b, res=100, resampling=Resampling.average, nodata=0)
    finally:
        for s in srcs:
            s.close()
    a = arr[0].astype(np.float64)
    a[a > GHSL_MAX] = 0.0
    ii, jj = np.nonzero(a > 0)
    if len(ii) == 0:
        return None, 0.0
    w = a[ii, jj] * 100.0  # mean m2 per 10 m cell -> m2 per 100 m pixel
    px, py = rasterio.transform.xy(tr, ii, jj)
    plo, pla = inv.transform(np.asarray(px), np.asarray(py))
    tree = cKDTree(_xyz(pts["longitude"].to_numpy(), pts["latitude"].to_numpy()))
    chord, j = tree.query(_xyz(plo, pla), k=1)
    ok = 2 * EARTH_KM * np.arcsin(np.clip(chord / 2, 0, 1)) <= RWI_MAX_KM
    if ok.sum() < 50:
        return None, float(w.sum() / 1e6)
    rv, ww = pts["rwi"].to_numpy()[j[ok]], w[ok]
    o = np.argsort(rv, kind="stable")
    cw = np.cumsum(ww[o]) / ww.sum()
    edges = [float(rv[o][min(np.searchsorted(cw, q), len(o) - 1)]) for q in (0.2, 0.4, 0.6, 0.8)]
    return edges, float(w.sum() / 1e6)


def build_strata(cohort_dirs: tuple[Path, ...], paths: PathsConfig, out_dir: Path, rwi_dir: Path,
                 gdppc: tuple[str, int], ghsl_dir: Path | None = None, log: Any = print) -> dict[str, Any]:
    from ae_landuse.eval import target_cohort, target_features
    from ae_landuse.eval.econ_report import RWI_FILES, country_of, sample_raster, sample_rwi, tile_lonlat

    out_dir.mkdir(parents=True, exist_ok=True)
    ghsl_files = sorted(Path(ghsl_dir or paths.ghsl_built_s_dir).glob("*.tif"))
    frames = []
    for cd in cohort_dirs:
        fd = target_features.features_dir(paths, Path(cd), "tile")
        for r in target_cohort.load_meta(Path(cd))["spec"]["regions"]:
            d = pd.read_parquet(fd / f"{r}.parquet", columns=["tile_id", "region", "utm_x", "utm_y", "split"])
            d["country"] = country_of(r, Path(cd).name)
            frames.append(d)
    t = pd.concat(frames, ignore_index=True)
    if t["tile_id"].duplicated().any():
        raise RuntimeError("duplicate tile_id across cohorts")
    log(f"strata: {len(t):,} tiles over {t['region'].nunique()} regions; sampling lon/lat")
    t["lon"], t["lat"] = tile_lonlat(t, paths)
    log("strata: GDP per capita")
    t["gdppc"] = sample_raster(gdppc[0], gdppc[1], t["lon"].to_numpy(), t["lat"].to_numpy())
    band = _band(t["gdppc"].to_numpy())
    for r, idx in t.groupby("region").indices.items():  # missing GDP -> city's median band
        miss = idx[band[idx] < 0]
        if len(miss):
            ok = band[idx][band[idx] >= 0]
            band[miss] = int(np.median(ok)) if len(ok) else int(_band(np.array([np.nanmedian(t["gdppc"])]))[0])
    t["gdp_band"] = band.astype(np.int8)
    log("strata: RWI")
    t["rwi"], _ = sample_rwi(t["lon"].to_numpy(), t["lat"].to_numpy(), t["country"].to_numpy(), rwi_dir)
    t["rwi_fifth"] = np.int8(0)
    cities: dict[str, Any] = {}
    for r, idx in t.groupby("region").indices.items():
        c = t["country"].iat[idx[0]]
        if c not in RWI_FILES:
            cities[r] = {"edges": None, "note": "no RWI for this country"}
            continue
        pts = pd.read_csv(Path(rwi_dir) / RWI_FILES[c], usecols=["latitude", "longitude", "rwi"]).dropna()
        edges, km2 = built_rwi_edges(t["lon"].to_numpy()[idx], t["lat"].to_numpy()[idx], pts, ghsl_files)
        v = t["rwi"].to_numpy()[idx]
        if edges is not None:
            f = np.where(np.isfinite(v), np.digitize(v, edges, right=True) + 1, 0)
            t.loc[t.index[idx], "rwi_fifth"] = f.astype(np.int8)
            sh = np.bincount(f, minlength=6)[1:] / max((f > 0).sum(), 1)
        else:
            sh = np.full(5, np.nan)
        cities[r] = {"edges": edges, "built_km2": round(km2, 1), "tiles": int(len(idx)),
                     "with_rwi": int(np.isfinite(v).sum()), "fifth_share": [round(float(x), 4) for x in sh]}
        log(f"strata: {r} built {km2:,.0f} km2, tile share by RWI fifth {np.round(100 * sh, 1).tolist()}")
    keep = ["tile_id", "region", "country", "split", "gdppc", "gdp_band", "rwi", "rwi_fifth"]
    tmp = out_dir / "strata.tmp.parquet"
    t[keep].to_parquet(tmp, index=False)
    tmp.replace(out_dir / "strata.parquet")
    meta = {"gdp_bands": list(GDP_BANDS[:-1]), "gdp_labels": list(GDP_LABELS), "gdppc_raster": f"{gdppc[0]}:{gdppc[1]}",
            "rwi_dir": str(rwi_dir), "ghsl_files": len(ghsl_files), "n_tiles": int(len(t)),
            "band_counts": {GDP_LABELS[b]: int(n) for b, n in sorted(t["gdp_band"].value_counts().items())},
            "cities": cities}
    (out_dir / "strata_meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def fold_weights(st: pd.DataFrame, tau: float, cap: float = 10.0, lift_below: float | None = 20_000.0) -> np.ndarray:
    """Per-tile sampling weights (mean 1) for one fold's training tiles; `st` has region, gdp_band, rwi_fifth."""
    if not 0.0 <= tau <= 1.0:
        raise ValueError("tau must be in [0, 1]")
    n = len(st)
    w = np.ones(n)
    reg = st["region"].to_numpy()
    fifth = st["rwi_fifth"].to_numpy().astype(int)
    for _, idx in pd.Series(np.arange(n)).groupby(reg).indices.items():
        f = fifth[idx]
        has = f > 0
        if has.sum() == 0:
            continue
        cnt = np.bincount(f[has], minlength=6)[1:].astype(float)
        s = cnt / cnt.sum()
        target = np.where(s > 0, s ** tau * 0.2 ** (1 - tau), 0.0)
        target /= target.sum()
        g = np.divide(target, s, out=np.zeros(5), where=s > 0)  # per-tile factor so fifth f gets `target` share
        w[idx[has]] = g[f[has] - 1]
    band = st["gdp_band"].to_numpy().astype(int)
    nb = np.bincount(band, weights=w, minlength=len(GDP_LABELS))
    upper = np.asarray(GDP_BANDS[1:])
    lift = upper <= lift_below if lift_below is not None else np.ones(len(nb), bool)
    target = nb.copy()  # natural (step-1 weighted) mass per band
    if (lift & (nb > 0)).any():
        t = np.where(lift & (nb > 0), nb ** tau, 0.0)
        target[lift] = (t * nb[lift].sum() / t.sum())[lift]
    fb = np.divide(target, nb, out=np.zeros_like(nb), where=nb > 0)
    w = w * fb[band]
    w /= w.mean()
    for _ in range(20):  # cap, then renormalise (a few passes converge)
        if w.max() <= cap * (1 + 1e-9):
            break
        w = np.minimum(w, cap)
        w /= w.mean()
    return w


def describe(st: pd.DataFrame, w: np.ndarray) -> dict[str, Any]:
    """Natural vs sampled share (%) per GDP band and per RWI fifth (pooled over non-US tiles)."""
    out: dict[str, Any] = {}
    for col, labels in (("gdp_band", GDP_LABELS), ("rwi_fifth", ("none", "q1", "q2", "q3", "q4", "q5"))):
        k = st[col].to_numpy().astype(int)
        nat = np.bincount(k, minlength=len(labels)) / len(k)
        smp = np.bincount(k, weights=w, minlength=len(labels)) / w.sum()
        out[col] = {labels[i]: {"natural_pct": round(100 * nat[i], 2), "sampled_pct": round(100 * smp[i], 2)}
                    for i in range(len(labels)) if nat[i] > 0}
    out["max_repeat"] = round(float(w.max()), 2)
    return out
