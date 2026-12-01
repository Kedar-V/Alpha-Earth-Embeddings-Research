#!/usr/bin/env python3
"""Data for the GT flow canvas (week 18: extended labels, unknown footprints excluded). Every number from a stored artifact.

  window geometry + imagery  data/gt_canvas_data.json (Overture 2026-10-21.0 snapshot of the window, Esri World Imagery,
                             Sentinel-2 2018; same release as datasets/overture_all_buildings)
  flow numbers               outputs/week18_labels_v2_unknown/latest (scripts/run_week18_labels_v2_unknown_tiles.py)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

H = Path(__file__).resolve().parent
ROOT = H.parents[1]
R = (ROOT / "outputs/week18_labels_v2_unknown/latest").resolve()
assert (R / "DONE").exists(), f"week-18 run not finished: {R}"
S = json.loads((R / "summary.json").read_text())
old = json.loads((H / "data/gt_canvas_data.json").read_text())
M = old["meta"]; W = M["window"]
SHARE_MAX = S["config"]["share_max"]

to_merc = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
utm_merc = Transformer.from_crs(M["utm"], "EPSG:3857", always_xy=True)
moll_merc = Transformer.from_crs("ESRI:54009", "EPSG:3857", always_xy=True)
mx0, my0 = to_merc.transform(W[0], W[3])


def square(cx, cy, tr, h=5.0):
    X, Y = tr.transform([cx - h, cx + h, cx + h, cx - h], [cy + h, cy + h, cy - h, cy - h])
    return [[round(float(x - mx0), 2), round(float(my0 - y), 2)] for x, y in zip(X, Y)]


def cls3(r, n):
    r, n = np.nan_to_num(np.asarray(r, float)), np.nan_to_num(np.asarray(n, float))
    return np.where(r + n < SHARE_MAX, "empty", np.where(r >= n, "res", "nres"))


def cls2(r, n):
    r, n = np.nan_to_num(np.asarray(r, float)), np.nan_to_num(np.asarray(n, float))
    return np.where(r + n == 0, "none", np.where(r >= n, "res", "nres"))


# ---- buildings in the window: label v2 / unknown from week 18
lab = pd.read_parquet(R / "artifacts/buildings.parquet", columns=["id", "class", "y_res", "new", "area", "ae_ok", "gh_ok", "ok", "kept"]).set_index("id")
unk = pd.read_parquet(R / "artifacts/unknown_nyc_ids.parquet").set_index("id")
blds, miss = [], 0
for b in old["buildings"]:
    i = b["id"]; o = dict(id=i, rings=b["rings"], cls=b["cls"], area=b["area"])
    if i in lab.index:
        r = lab.loc[i]
        o.update(s="res" if r.y_res == 1 else "nres", new=bool(r.new), ok=bool(r.ok), ae_ok=bool(r.ae_ok), gh_ok=bool(r.gh_ok),
                 kept=bool(r.kept), area_true=round(float(r.area), 1))
    elif i in unk.index:
        o["s"] = "unknown"
    else:
        o["s"] = "unknown"; miss += 1
    blds.append(o)


def tiles(df, tr, xc, yc, grid):
    p3, p2, tc = cls3(df.pr, df.pn), cls2(df.pr, df.pn), df.tc.to_numpy()
    out = []
    for k, r in enumerate(df.itertuples()):
        why = "unknown" if r.unknown else ("no_embedding" if grid == "ae" and r.emb_row < 0 else "nodata" if grid == "ghsl" and not r.valid else None)
        out.append(dict(ring=square(getattr(r, xc), getattr(r, yc), tr), tr=round(float(r.tr), 4), tn=round(float(r.tn), 4), tc=r.tc,
                        pr=None if pd.isna(r.pr) else round(float(r.pr), 4), pn=None if pd.isna(r.pn) else round(float(r.pn), 4),
                        pc=str(p3[k]), ok=bool(p3[k] == tc[k]), ok2=bool(p2[k] == tc[k]), bal=bool(r.bal), scope=bool(r.scope), why=why))
    return out


ae_t = tiles(pd.read_parquet(R / "artifacts/window_ae_tiles.parquet"), utm_merc, "utm_x", "utm_y", "ae")
gh_t = tiles(pd.read_parquet(R / "artifacts/window_ghsl_tiles.parquet"), moll_merc, "mx", "my", "ghsl")


def grid_block(g):
    s, sc = S[g]["score"], S[g]["scope"]
    three = dict(n=s["n"], right=s["right3"], res=dict(n=s["res"]["n"], right=s["res"]["right3"]), nres=dict(n=s["nres"]["n"], right=s["nres"]["right3"]))
    two = dict(n=s["n"], right=s["right2"], res=dict(n=s["res"]["n"], right=s["res"]["right2"]), nres=dict(n=s["nres"]["n"], right=s["nres"]["right2"]))
    scope = dict(n=sc["in_scope"], on_kept=sc["on_kept"], unknown=sc["unknown"], res=sc["res"], nres=sc["nres"], empty=sc["empty"],
                 no_embedding=S["ae"]["no_embedding"] if g == "ae" else 0, nodata=S["ghsl"]["nodata"] if g == "ghsl" else 0)
    by = {r: dict(n=v["n"], r3=v["right3"], r2=v["right2"]) for r, v in s["by_region"].items()}
    return dict(scope=scope, score=three, two=two, called_empty=s["called_empty"], by_region=by)


fp = S["footprints"]
out = dict(meta=dict(window=W, width_m=M["width_m"], height_m=M["height_m"], release=M["release"], run=str(R.relative_to(ROOT)),
                     seed=S["config"]["seed"], share_max=SHARE_MAX, extra_res=S["config"]["extra_res"], extra_nres=S["config"]["extra_nres"],
                     ambiguous=S["config"]["ambiguous"]),
           img=old["img"], buildings=blds, ae=ae_t, ghsl=gh_t,
           flow=dict(buildings=S["buildings"], footprints=dict(all=sum(v["all"] for v in fp.values()), labelled=sum(v["labelled"] for v in fp.values())),
                     ae=grid_block("ae"), ghsl=grid_block("ghsl")))
(H / "data/flow_data.json").write_text(json.dumps(out, separators=(",", ":"), allow_nan=False))
print("window buildings", pd.Series([b["s"] for b in blds]).value_counts().to_dict(), "not found in week 18:", miss,
      "| kept", sum(1 for b in blds if b.get("kept")), "| AE tiles", len(ae_t), "GHSL tiles", len(gh_t))
print("MB", round((H / "data/flow_data.json").stat().st_size / 1e6, 2))
