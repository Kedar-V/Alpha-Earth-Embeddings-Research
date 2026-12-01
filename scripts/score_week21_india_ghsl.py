#!/usr/bin/env python3
"""Week 21: GHSL baseline on the India balanced tiles. GHS-BUILT-S + BUILT-S-NRES E2018 R2023A (10 m, data/ghsl) sampled at each AE tile
centre (nearest Mollweide cell), turned into two shares with week-6 raw_to_soft, then the same 3-class rule and macro F1 as the deck
trials, plus the regression scores (MAE and R² of the two shares against the tile truth tr/tn, as the deck regression trials
are scored). Per-tile GHSL shares go to <run>/ghsl_preds.parquet. Usage: python scripts/score_week21_india_ghsl.py outputs/week21_india_ae_s2/<ts> [out.json]  (default <run>/ghsl_baseline.json)
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, pyproj, rasterio
ROOT = Path.cwd(); RUN = Path(sys.argv[1]); OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else RUN / "ghsl_baseline.json"
sys.path.insert(0, str(ROOT / "scripts"))
from eval_week6_overture_polygon_mae import raw_to_soft
SHARE_MAX = 0.15
def cls3(r, n): r, n = np.nan_to_num(r), np.nan_to_num(n); return np.where(r + n < SHARE_MAX, "empty", np.where(r >= n, "res", "nres"))
def cls2(r, n): r, n = np.nan_to_num(r), np.nan_to_num(n); return np.where(r + n == 0, "none", np.where(r >= n, "res", "nres"))
def macro_f1(p, t):
    f = []
    for c in ("res", "nres"):
        tp = ((p == c) & (t == c)).sum(); fp = ((p == c) & (t != c)).sum(); fn = ((p != c) & (t == c)).sum(); f.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    return float(np.mean(f))
def reg(pr, pn, tr, tn):
    """Regression scores on the GHSL-covered tiles: MAE per share, their mean, and R²."""
    v = ~np.isnan(pr); er, en = np.abs(pr[v] - tr[v]), np.abs(pn[v] - tn[v])
    r2 = lambda p, y: float(1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    return dict(mae_res=float(er.mean()), mae_nres=float(en.mean()), mae_mean=float((er.mean() + en.mean()) / 2), r2_res=r2(pr[v], tr[v]), r2_nres=r2(pn[v], tn[v]))
cities = json.loads((RUN / "cities.json").read_text())
S = sorted((ROOT / "data/ghsl/built_s_tiles").glob("GHS_BUILT_S_E2018_*.tif")); N = sorted((ROOT / "data/ghsl/built_s_nres_tiles").glob("GHS_BUILT_S_NRES_E2018_*.tif"))
sds = [rasterio.open(p) for p in S]; nds = {p.name.split("_10_V1_0_")[1]: rasterio.open(p) for p in N}
rows, per = [], []
for c, a in sorted(cities.items()):
    t = pd.read_parquet(RUN / "features/checkpoints" / f"{c}.parquet", columns=["region", "utm_x", "utm_y", "tr", "tn", "tc", "bal"]); t = t[t.bal].reset_index(drop=True)
    mx, my = pyproj.Transformer.from_crs(a["crs"], "ESRI:54009", always_xy=True).transform(t.utm_x.to_numpy(float), t.utm_y.to_numpy(float))
    bu = np.full(len(t), 255, np.uint8); nr = np.full(len(t), 255, np.uint8)
    for ds in sds:
        b = ds.bounds; m = (mx >= b.left) & (mx < b.right) & (my > b.bottom) & (my <= b.top) & (bu == 255)
        if not m.any(): continue
        key = ds.name.split("_10_V1_0_")[1]; dn = nds[key]
        bu[m] = np.array([v[0] for v in ds.sample(zip(mx[m], my[m]))]); nr[m] = np.array([v[0] for v in dn.sample(zip(mx[m], my[m]))])
    fr, fn, valid = raw_to_soft(bu, nr)
    p3, p2, tc = cls3(fr, fn), cls2(fr, fn), t.tc.to_numpy()
    per.append(dict(city=c, n=len(t), covered=float(valid.mean()), right3=float((p3 == tc).mean()), macro_f1=macro_f1(p2, tc),
                    res_right=float((p3[tc == "res"] == "res").mean()), nres_right=float((p3[tc == "nres"] == "nres").mean()), called_empty=float((p3 == "empty").mean()),
                    **reg(fr, fn, t.tr.to_numpy(), t.tn.to_numpy())))
    rows.append(pd.DataFrame(dict(region=c, utm_x=t.utm_x, utm_y=t.utm_y, tc=tc, tr=t.tr, tn=t.tn, pr=fr, pn=fn, p3=p3, p2=p2, valid=valid)))
    print(per[-1], flush=True)
q = pd.concat(rows); pc = pd.DataFrame(per)
summ = dict(n=len(q), covered=float(q.valid.mean()), right3=float((q.p3 == q.tc).mean()), macro_f1_pooled=macro_f1(q.p2.to_numpy(), q.tc.to_numpy()),
            macro_f1_city_mean=float(pc.macro_f1.mean()), **reg(q.pr.to_numpy(), q.pn.to_numpy(), q.tr.to_numpy(), q.tn.to_numpy()),
            mae_mean_city_mean=float(pc.mae_mean.mean()), per_city=per)
q.to_parquet(RUN / "ghsl_preds.parquet", index=False)
OUT.write_text(json.dumps(summ, indent=1)); print({k: v for k, v in summ.items() if k != "per_city"})
