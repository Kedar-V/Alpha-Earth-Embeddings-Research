"""Performance of the pooled k-fold held-out predictions (eval.joint_report) against economic indicators.

One analysis per indicator, each sampled at the tile centre (UTM -> lon/lat):
  rwi    Meta Relative Wealth Index (HDX CSV points, ~2.4 km cells; low/middle-income countries only, so no USA).
         Relative WITHIN a country -> binned by within-country quintiles only. A tile takes the nearest RWI point
         within `RWI_MAX_KM`; tiles farther away (no RWI cell, e.g. unpopulated) have no value and are counted.
  gdppc  gridded GDP per capita (PPP) raster, e.g. Kummu et al.; any GDAL-readable file + band.
  hdi    gridded Human Development Index raster, e.g. Kummu et al. 2018; any GDAL-readable file + band.
  acs_income  US Census ACS 2014-2018 median household income by census tract (USA only; tract polygons from
         scripts/fetch_acs_income.py). Relative within the US -> within-country quintiles only.
Rasters are binned by global quintiles (over all tiles with a value) and by within-country quintiles.

Scored on the TEST split (headline), model and GHSL on the same tiles. Outputs under <root>/report/econ/<indicator>/:
  values.parquet            tile_id -> indicator value (reused on rerun)
  by_quintile_global.csv    (rasters) quintile, value range, n, model / GHSL metrics
  by_quintile_country.csv   quintile within each country (pooled over countries) + per country x quintile rows
  by_quintile_city.csv      quintile within each city (pooled over cities) + per city x quintile rows
  by_city.csv               per city: median indicator, model / GHSL metrics; summary.json holds Spearman rho
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ae_landuse.config import PathsConfig
from ae_landuse.eval import scoring

RWI_MAX_KM = 2.0
RWI_FILES = {"IND": "ind_pak_relative_wealth_index.csv", "EGY": "egypt_relative_wealth_index.csv",
             "GHA": "gha_relative_wealth_index.csv", "KEN": "ken_relative_wealth_index.csv",
             "NGA": "nga_relative_wealth_index.csv", "ZAF": "zaf_relative_wealth_index.csv"}
M_COLS = ["n", "soft_mae", "macro_f1", "res_recall", "nres_recall"]
EARTH_KM = 6371.0


def country_of(region: str, cohort: str) -> str:
    return "USA" if "USA" in cohort else region.split("_")[0]


def tile_lonlat(df: pd.DataFrame, paths: PathsConfig) -> tuple[np.ndarray, np.ndarray]:
    """Tile-centre lon/lat for a frame with region, utm_x, utm_y (each region in its own UTM CRS)."""
    import pyproj

    from ae_landuse.eval.chip_source import region_crs

    lon = np.full(len(df), np.nan)
    lat = np.full(len(df), np.nan)
    for r, idx in df.groupby("region").indices.items():
        tr = pyproj.Transformer.from_crs(region_crs(paths, r), "EPSG:4326", always_xy=True)
        lon[idx], lat[idx] = tr.transform(df["utm_x"].to_numpy()[idx], df["utm_y"].to_numpy()[idx])
    return lon, lat


def _xyz(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    lo, la = np.radians(lon), np.radians(lat)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=1)


def sample_rwi(lon: np.ndarray, lat: np.ndarray, country: np.ndarray, rwi_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """(rwi, distance km) of the nearest RWI point of the tile's own country within RWI_MAX_KM; NaN otherwise."""
    from scipy.spatial import cKDTree

    val = np.full(len(lon), np.nan)
    dist = np.full(len(lon), np.nan)
    for c in np.unique(country):
        idx = np.flatnonzero(country == c)
        if c not in RWI_FILES:
            continue
        pts = pd.read_csv(Path(rwi_dir) / RWI_FILES[c], usecols=["latitude", "longitude", "rwi"]).dropna()
        tree = cKDTree(_xyz(pts["longitude"].to_numpy(), pts["latitude"].to_numpy()))
        chord, j = tree.query(_xyz(lon[idx], lat[idx]), k=1)
        km = 2 * EARTH_KM * np.arcsin(np.clip(chord / 2, 0, 1))
        ok = km <= RWI_MAX_KM
        val[idx[ok]] = pts["rwi"].to_numpy()[j[ok]]
        dist[idx] = km
    return val, dist


def sample_tracts(lon: np.ndarray, lat: np.ndarray, country: np.ndarray, tracts_path: Path) -> np.ndarray:
    """US tract value (income_usd) of the tract containing each USA tile centre; NaN elsewhere or no estimate."""
    import geopandas as gpd

    out = np.full(len(lon), np.nan)
    idx = np.flatnonzero(country == "USA")
    if len(idx) == 0:
        return out
    tr = gpd.read_parquet(tracts_path)[["income_usd", "geometry"]]
    pts = gpd.GeoDataFrame({"i": idx}, geometry=gpd.points_from_xy(lon[idx], lat[idx]), crs="EPSG:4326")
    j = gpd.sjoin(pts, tr.to_crs("EPSG:4326"), how="left", predicate="within")
    j = j[~j.index.duplicated(keep="first")]  # a point on a shared tract edge: first match
    out[j["i"].to_numpy()] = j["income_usd"].to_numpy(dtype=np.float64)
    out[out < 0] = np.nan  # ACS jam values for suppressed estimates are negative
    return out


def sample_raster(path: str, band: int, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Point values of one band of a GDAL-readable raster (NetCDF: 'NETCDF:"file.nc":var'); nodata/outside -> NaN.
    The band is read whole (5 arc-min global grids are ~40 MB)."""
    import rasterio
    from rasterio.transform import rowcol

    with rasterio.open(path) as src:
        x, y = lon, lat
        if src.crs is not None and src.crs.to_epsg() != 4326:
            import pyproj

            x, y = pyproj.Transformer.from_crs("EPSG:4326", src.crs, always_xy=True).transform(lon, lat)
        a = src.read(band, masked=True).astype(np.float64).filled(np.nan)
        r, c = rowcol(src.transform, x, y)
    r, c = np.asarray(r), np.asarray(c)
    ok = (r >= 0) & (r < a.shape[0]) & (c >= 0) & (c < a.shape[1])
    out = np.full(len(lon), np.nan)
    out[ok] = a[r[ok], c[ok]]
    out[~np.isfinite(out)] = np.nan
    out[out < 0] = np.nan  # source no-data codes (e.g. -9 in the Kummu HDI grid); GDP pc and HDI are non-negative
    return out


def _metrics(d: pd.DataFrame) -> dict[str, Any]:
    s = scoring.sums_2way((d["tc"] == "res").to_numpy(), d["tr"].to_numpy(), d["tn"].to_numpy(),
                          d["pr"].to_numpy(), d["pn"].to_numpy())
    m = scoring.metrics_from_sums(s)
    return {k: m.get(k) for k in M_COLS}


def _table(t: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Model and GHSL metrics per group of `keys` (t has pr/pn = model, g_pr/g_pn = GHSL), plus value range."""
    rows = []
    for k, d in t.groupby(keys, sort=True, observed=True):
        k = k if isinstance(k, tuple) else (k,)
        g = d.dropna(subset=["g_pr", "g_pn"]).drop(columns=["pr", "pn"]).rename(columns={"g_pr": "pr", "g_pn": "pn"})
        rows.append({**dict(zip(keys, k)), "value_min": d["value"].min(), "value_median": d["value"].median(),
                     "value_max": d["value"].max(),
                     **{f"{c}_model": v for c, v in _metrics(d).items()},
                     **{f"{c}_ghsl": v for c, v in _metrics(g).items()}})
    return pd.DataFrame(rows)


def _quintile(v: pd.Series) -> pd.Series:
    """Quintile bin 1..5 by value; equal values always share a bin (admin-level rasters are piecewise constant, so
    bins can be uneven and fewer than 5 when a group has few distinct values)."""
    if v.nunique() <= 1:  # e.g. one admin-1 HDI value for every tile of a country: a single bin
        return pd.Series(1, index=v.index)
    return pd.qcut(v, 5, labels=False, duplicates="drop").astype(int) + 1


def analyse(name: str, t: pd.DataFrame, out_dir: Path, global_bins: bool) -> dict[str, Any]:
    """t: test tiles with region, cohort, country, tc, tr, tn, pr, pn, g_pr, g_pn, value (NaN = no value)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cov = t.groupby("country")["value"].apply(lambda s: round(float(s.notna().mean()), 4)).to_dict()
    v = t.dropna(subset=["value"]).copy()
    summ: dict[str, Any] = {"indicator": name, "n_test": len(t), "n_with_value": len(v), "coverage_by_country": cov}
    if global_bins:
        v["q_global"] = _quintile(v["value"])
        tg = _table(v, ["q_global"])
        tg.round(4).to_csv(out_dir / "by_quintile_global.csv", index=False)
        summ["by_quintile_global"] = tg.round(4).to_dict(orient="records")
    v["q_country"] = v.groupby("country")["value"].transform(_quintile)
    tc = pd.concat([_table(v, ["q_country"]).assign(country="all (pooled)"),
                    _table(v, ["country", "q_country"])], ignore_index=True)
    tc = tc[["country", "q_country", *[c for c in tc.columns if c not in ("country", "q_country")]]]
    tc.round(4).to_csv(out_dir / "by_quintile_country.csv", index=False)
    v["q_city"] = v.groupby("region")["value"].transform(_quintile)
    tcy = pd.concat([_table(v, ["q_city"]).assign(region="all (pooled)"), _table(v, ["region", "q_city"])],
                    ignore_index=True)
    tcy = tcy[["region", "q_city", *[c for c in tcy.columns if c not in ("region", "q_city")]]]
    tcy.round(4).to_csv(out_dir / "by_quintile_city.csv", index=False)
    summ["by_quintile_city_pooled"] = tcy[tcy["region"] == "all (pooled)"].round(4).to_dict(orient="records")
    summ["by_quintile_country_pooled"] = tc[tc["country"] == "all (pooled)"].round(4).to_dict(orient="records")
    city = _table(v, ["region"]).merge(v.groupby("region").agg(cohort=("cohort", "first"), country=("country", "first")),
                                       left_on="region", right_index=True)
    city.round(4).to_csv(out_dir / "by_city.csv", index=False)
    if len(city) >= 4:
        from scipy.stats import spearmanr

        summ["city_spearman"] = {m: {"rho": round(float(r.statistic), 4), "p": round(float(r.pvalue), 4),
                                     "n_cities": len(city)}
                                 for m in ("soft_mae_model", "macro_f1_model", "soft_mae_ghsl", "macro_f1_ghsl")
                                 for r in [spearmanr(city["value_median"], city[m])]}
    (out_dir / "summary.json").write_text(json.dumps(summ, indent=2, default=float) + "\n")
    return summ


def build_frame(preds: pd.DataFrame, ghsl: pd.DataFrame, paths: PathsConfig) -> pd.DataFrame:
    """Test-split tiles: model preds + GHSL preds + country + lon/lat."""
    p = preds[preds["split"] == "test"]
    g = ghsl[["tile_id", "pr", "pn"]].rename(columns={"pr": "g_pr", "pn": "g_pn"})
    t = p.merge(g, on="tile_id", how="left", validate="one_to_one").reset_index(drop=True)
    t["country"] = [country_of(r, c) for r, c in zip(t["region"], t["cohort"])]
    t["lon"], t["lat"] = tile_lonlat(t, paths)
    return t


def run(root: Path, cohort_dirs: tuple[Path, ...], paths: PathsConfig, rwi_dir: Path | None = None,
        rasters: dict[str, tuple[str, int]] | None = None, tracts: Path | None = None) -> dict[str, Any]:
    """rasters: {"gdppc": (path, band), "hdi": (path, band)} (any subset)."""
    from ae_landuse.eval.joint_report import pooled

    preds, ghsl = pooled(root, cohort_dirs, paths)
    t = build_frame(preds, ghsl, paths)
    base = Path(root) / "report" / "econ"
    res: dict[str, Any] = {}
    jobs: list[tuple[str, Any, bool]] = []
    if rwi_dir is not None:
        jobs.append(("rwi", lambda: sample_rwi(t["lon"].to_numpy(), t["lat"].to_numpy(), t["country"].to_numpy(),
                                               rwi_dir)[0], False))
    if tracts is not None:
        jobs.append(("acs_income", lambda: sample_tracts(t["lon"].to_numpy(), t["lat"].to_numpy(),
                                                         t["country"].to_numpy(), tracts), False))
    for name, (path, band) in (rasters or {}).items():
        jobs.append((name, lambda path=path, band=band: sample_raster(path, band, t["lon"].to_numpy(),
                                                                      t["lat"].to_numpy()), True))
    for name, sample, global_bins in jobs:
        d = base / name
        d.mkdir(parents=True, exist_ok=True)
        cache = d / "values.parquet"
        if cache.exists() and set(pd.read_parquet(cache, columns=["tile_id"])["tile_id"]) == set(t["tile_id"]):
            vals = t[["tile_id"]].merge(pd.read_parquet(cache), on="tile_id", how="left")["value"].to_numpy()
        else:
            vals = sample()
            pd.DataFrame({"tile_id": t["tile_id"], "value": vals}).to_parquet(cache, index=False)
        res[name] = analyse(name, t.assign(value=vals), d, global_bins)
    return res
