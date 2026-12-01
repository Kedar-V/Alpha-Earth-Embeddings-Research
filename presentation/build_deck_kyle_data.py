#!/usr/bin/env python3
"""Numbers for presentation/build_deck_kyle.js, from the week-18 run behind the ground-truth flow canvas only.

Writes presentation/deck_kyle_data.json. Every number on the Data & GT slides comes from this file.
  python presentation/build_deck_kyle_data.py
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyproj

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_building_type_dataset as bt

R = ROOT / "outputs/week18_labels_v2_unknown/20261119_073429"
S = json.loads((R / "summary.json").read_text())
EPS = 1e-3
BOX = {"Atlanta_SE": "Atlanta", "Boston_NE": "Boston", "Chicago_MW": "Chicago", "Denver_W": "Denver", "Houston_S": "Houston",
       "LA_W": "Los Angeles", "NYC_NE": "New York", "Phoenix_SW": "Phoenix", "SF_W": "San Francisco", "Seattle_NW": "Seattle"}

ae = pd.read_parquet(R / "artifacts/ae_tiles.parquet", columns=["region", "utm_x", "utm_y", "tr", "tn", "tc", "scope", "bal"])
lab = pd.read_parquet(R / "artifacts/buildings.parquet", columns=["region", "y_res", "area", "ok", "kept"])
REG = sorted(ae.region.unique())
b = ae[ae.bal]
geod = pyproj.Geod(ellps="WGS84")

boxes = []
for r in REG:
    x0, y0, x1, y1 = bt.US_REGIONS[r]
    s = b[b.region == r]
    boxes.append(dict(key=r, name=BOX[r], bbox=[x0, y0, x1, y1],
                      area_km2=round(abs(geod.polygon_area_perimeter([x0, x1, x1, x0], [y0, y0, y1, y1])[0]) / 1e6),
                      footprints=S["footprints"][r]["all"], tagged_pct=round(100 * S["footprints"][r]["labelled"] / S["footprints"][r]["all"], 2),
                      scored_cells=int(len(s)), mixed_pct=round(100 * ((s.tr > EPS) & (s.tn > EPS)).mean(), 2)))

B = S["buildings"]; tot = lambda k, f: sum(B[r][k][f] for r in REG)
funnel = dict(footprints=sum(S["footprints"][r]["all"] for r in REG),
              labelled=tot("labelled", "res") + tot("labelled", "nres"), labelled_res=tot("labelled", "res"), labelled_nres=tot("labelled", "nres"),
              usable=tot("passed", "res") + tot("passed", "nres"),
              kept=tot("kept", "res") + tot("kept", "nres"), kept_res=tot("kept", "res"), kept_nres=tot("kept", "nres"),
              kept_area_km2_each=round(tot("kept", "a_res") / 1e6, 1),
              cells_on_kept=S["ae"]["scope"]["on_kept"], cells_unknown=S["ae"]["scope"]["unknown"], cells_in_scope=S["ae"]["scope"]["in_scope"],
              cells_scored=S["ae"]["score"]["n"], cells_per_class=S["ae"]["score"]["res"]["n"],
              ghsl_cells_in_scope=S["ghsl"]["scope"]["in_scope"], ghsl_cells_scored=S["ghsl"]["score"]["n"])

te = 1 - b.tr - b.tn; hr, hn, he = b.tr > EPS, b.tn > EPS, te > EPS
comp = dict(res_full=float((hr & ~hn & ~he).mean()), res_edge=float((hr & ~hn & he).mean()), nres_full=float((~hr & hn & ~he).mean()),
            nres_edge=float((~hr & hn & he).mean()), mixed_full=float((hr & hn & ~he).mean()), mixed_edge=float((hr & hn & he).mean()))
comp["mixed"] = comp["mixed_full"] + comp["mixed_edge"]; comp["has_empty_part"] = float(he.mean())

ok = lab[lab.ok]; rng = np.random.default_rng(S["config"]["seed"]); cshare = []
for r, s in ok.groupby("region"):
    rr, nn = s[s.y_res == 1], s[s.y_res == 0]; m = min(len(rr), len(nn))
    a_r = rr.loc[rng.choice(rr.index, m, replace=False)].area.sum(); a_n = nn.loc[rng.choice(nn.index, m, replace=False)].area.sum()
    cshare.append(a_n / (a_r + a_n))
med = ok.groupby("y_res").area.median()

# cells per building among scored cells (bidx from the run's AE checkpoints)
bid = pd.concat([pd.read_parquet(f, columns=["bidx", "region", "utm_x", "utm_y"]) for f in sorted((R / "checkpoints/ae").glob("*.parquet"))])
sc = b.merge(bid, on=["region", "utm_x", "utm_y"], how="left"); per_b = sc.groupby(["tc", "bidx"]).size()
conc = {}
for c in ("res", "nres"):
    n = np.sort(per_b.loc[c].to_numpy())[::-1]
    conc[c] = dict(buildings=int(len(n)), median_cells=float(np.median(n)), max_cells=int(n.max()),
                   top10_share=float(n[: len(n) // 10].sum() / n.sum()), kish=float(n.sum() ** 2 / (n ** 2).sum()))

out = dict(run=str(R.relative_to(ROOT)), release="2026-10-21.0", seed=S["config"]["seed"], share_max=S["config"]["share_max"],
           n_extra_res=len(S["config"]["extra_res"]), n_extra_nres=len(S["config"]["extra_nres"]), ambiguous=S["config"]["ambiguous"],
           boxes=boxes, funnel=funnel, composition=comp,
           balancing=dict(count_nres_share_min=float(min(cshare)), count_nres_share_max=float(max(cshare)),
                          median_area_res=float(med[1]), median_area_nres=float(med[0])),
           concentration=conc,
           scores=dict(ae_right3=S["ae"]["score"]["right3"] / S["ae"]["score"]["n"], ghsl_right3=S["ghsl"]["score"]["right3"] / S["ghsl"]["score"]["n"],
                       ghsl_right2=S["ghsl"]["score"]["right2"] / S["ghsl"]["score"]["n"]))
# ---- week 20: the latest experimental design (3-way balanced cells, leave one box out, AlphaEarth-only regression)
import re
W20 = ROOT / "outputs/week20_three_way_reg/20261120_033641"
tc = json.loads((W20 / "tile_counts.json").read_text())
acc = {}
for line in (W20 / "job.log").read_text().splitlines():
    m = re.search(r"empty AE (\w+): ([\d,]+) accepted of ([\d,]+) tried", line)
    if m: acc[m.group(1)] = (int(m.group(2).replace(",", "")), int(m.group(3).replace(",", "")))
cfg = {t.name: json.loads((t / "config.json").read_text()) for t in sorted((W20 / "trials").iterdir()) if (t / "config.json").exists()}
out["week20"] = dict(run=str(W20.relative_to(ROOT)),
                     per_box=[dict(key=r, name=BOX[r], cells_per_class=tc["ae"][r]["res"], ghsl_cells_per_class=tc["ghsl"][r]["res"]) for r in REG],
                     cells_total=sum(sum(v.values()) for v in tc["ae"].values()), ghsl_cells_total=sum(sum(v.values()) for v in tc["ghsl"].values()),
                     cells_per_class=sum(v["res"] for v in tc["ae"].values()),
                     empty_accepted=sum(a for a, _ in acc.values()), empty_tried=sum(t for _, t in acc.values()),
                     trials={k: dict(model=v["model"], spec=v["spec"], n_features=v["n_features"]) for k, v in cfg.items()})
# ---- week 19: residential vs non-residential regression on building cells (week-18 cells), building cues allowed
W19 = ROOT / "outputs/week19_deck_rerun/20261119_081906"
r19 = pd.read_csv(W19 / "results.csv"); src19 = (ROOT / "scripts/run_week19_deck_rerun.py").read_text()
out["week19"] = dict(run=str(W19.relative_to(ROOT)), n_reg=int((r19.kind == "reg").sum()), n_clf=int((r19.kind == "clf").sum()),
                     n_deep=int(r19.trial.str.startswith("d_").sum()), n_ablation=int(r19.trial.str.startswith("ab_").sum()),
                     img=json.loads(re.search(r"IMG = (\[.*?\])", src19).group(1)), shape=json.loads(re.search(r"SHAPE = (\[.*?\])", src19).group(1)),
                     cells=int(r19.n.iloc[0]))
SPL = ROOT / "notebooks/figures/week20_kyle/split_comparison.json"
if SPL.exists(): out["splits"] = json.loads(SPL.read_text())["pooled"]
# ---- metrics: weeks 19 (residential vs non-residential) and 20 (with empty), per model, plus GHSL
SHARE = S["config"]["share_max"]
def cls3(r, n): return np.where(r + n < SHARE, "empty", np.where(r >= n, "res", "nres"))
def scores(tc, p3, pr, pn, tr, tn, classes):
    o = dict(n=int(len(tc)), right=float((p3 == tc).mean()), mae=float(((np.abs(pr - tr) + np.abs(pn - tn)) / 2).mean()),
             called_empty=float((p3 == "empty").mean()))
    for c in classes:
        tp = ((p3 == c) & (tc == c)).sum(); pc = (p3 == c).sum(); tcn = (tc == c).sum()
        rec = tp / tcn if tcn else np.nan; pre = tp / pc if pc else np.nan
        o[c] = dict(recall=float(rec), precision=float(pre) if pc else None, f1=float(2 * pre * rec / (pre + rec)) if pc and (pre + rec) else 0.0, called=float(pc / len(tc)))
    o["macro_f1"] = float(np.mean([o[c]["f1"] for c in classes]))
    return o
def f1_box(region, tc, pred, classes):
    """macro F1 over `classes` per region (a prediction outside `classes`, e.g. empty in the 2-class case, counts as wrong)."""
    out = {}
    for r in sorted(set(region)):
        m = region == r; f = []
        for c in classes:
            tp = ((pred[m] == c) & (tc[m] == c)).sum(); fp = ((pred[m] == c) & (tc[m] != c)).sum(); fn = ((pred[m] != c) & (tc[m] == c)).sum()
            f.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
        out[r] = float(np.mean(f))
    return out
def mae_box(region, pr, pn, tr, tn):
    e = (np.abs(pr - tr) + np.abs(pn - tn)) / 2
    return {r: float(e[region == r].mean()) for r in sorted(set(region))}
NAMES = {"r_ridge_ae": "Ridge", "r_pls12_ae": "PLS", "r_xgb_ae": "XGBoost, joint", "ab_ae": "XGBoost", "r_ridge_rings": "Ridge + rings",
         "r_xgb_rings": "XGBoost + rings", "r_xgb_rings_scaled": "XGBoost + rings, scaled", "r_xgb_ae_s2": "XGBoost + S2", "r_xgb_rings_s2": "XGBoost + rings + S2",
         "r_xgb_rings_s2_scaled": "XGBoost + rings + S2, scaled", "d_cnn_ae": "CNN", "d_cnn_ae_s2": "CNN + S2", "d_vit_ae": "ViT", "d_vit_ae_s2": "ViT + S2"}
# week 19: truth from the week-19 feature rows (balanced building cells)
truth19 = pd.concat([pd.read_parquet(f, columns=["region", "utm_x", "utm_y", "tr", "tn", "bal"], filters=[("bal", "==", True)])
                     for f in sorted((ROOT / "outputs/week19_tile_features/latest").resolve().joinpath("checkpoints").glob("*.parquet"))]).drop(columns="bal")
m19 = {}
for t in ["r_ridge_ae", "r_pls12_ae", "r_xgb_ae", "r_ridge_rings", "r_xgb_ae_s2", "r_xgb_rings_s2", "r_xgb_rings_s2_scaled", "d_cnn_ae", "d_cnn_ae_s2", "d_vit_ae", "d_vit_ae_s2"]:
    q = pd.concat([pd.read_parquet(f) for f in sorted((W19 / "trials" / t / "folds").glob("*/preds.parquet"))]).merge(truth19, on=["region", "utm_x", "utm_y"], how="left")
    assert q.tr.notna().all()
    m19[t] = dict(name=NAMES[t], **scores(q.tc.to_numpy(), q.pred3.to_numpy(), q.pr.to_numpy(), q.pn.to_numpy(), q.tr.to_numpy(), q.tn.to_numpy(), ("res", "nres")),
                  mae_by_box=mae_box(q.region.to_numpy(), q.pr.to_numpy(), q.pn.to_numpy(), q.tr.to_numpy(), q.tn.to_numpy()))
gh18 = pd.read_parquet(R / "artifacts/ghsl_tiles.parquet"); gh18 = gh18[gh18.bal]; gpr, gpn = gh18.pr.fillna(0).to_numpy(), gh18.pn.fillna(0).to_numpy()
g19 = scores(gh18.tc.to_numpy(), cls3(gpr, gpn), gpr, gpn, gh18.tr.to_numpy(), gh18.tn.to_numpy(), ("res", "nres"))
g19["mae_by_box"] = mae_box(gh18.region.to_numpy(), gpr, gpn, gh18.tr.to_numpy(), gh18.tn.to_numpy())
g19["f1_by_box"] = f1_box(gh18.region.to_numpy(), gh18.tc.to_numpy(), cls3(gpr, gpn), ("res", "nres"))
g19["right_res_vs_nres"] = float((np.where(gpr + gpn == 0, "none", np.where(gpr >= gpn, "res", "nres")) == gh18.tc.to_numpy()).mean())   # week-19 rule: no built-up at all = wrong
# week 20
m20, P20 = {}, {}
for t in ["r_ridge_ae", "r_pls12_ae", "r_xgb_ae", "ab_ae", "r_ridge_rings", "r_xgb_rings", "r_xgb_rings_scaled"]:
    q = pd.concat([pd.read_parquet(f) for f in sorted((W20 / "trials" / t / "folds").glob("*/preds.parquet"))]); P20[t] = q
    m20[t] = dict(name=NAMES[t], **scores(q.tc.to_numpy(), q.pred3.to_numpy(), q.pr.to_numpy(), q.pn.to_numpy(), q.tr.to_numpy(), q.tn.to_numpy(), ("res", "nres", "empty")),
                  mae_by_box=mae_box(q.region.to_numpy(), q.pr.to_numpy(), q.pn.to_numpy(), q.tr.to_numpy(), q.tn.to_numpy()),
                  f1_by_box=f1_box(q.region.to_numpy(), q.tc.to_numpy(), q.pred3.to_numpy(), ("res", "nres", "empty")))
eg = pd.concat([pd.read_parquet(f) for f in sorted((W20 / "checkpoints/empty_ghsl").glob("*.parquet"))])
g3 = pd.concat([gh18[["region", "tr", "tn", "tc", "pr", "pn"]], eg[["region", "tr", "tn", "tc", "pr", "pn"]]]); g3[["pr", "pn"]] = g3[["pr", "pn"]].fillna(0)
g3p = cls3(g3.pr.to_numpy(), g3.pn.to_numpy())
g20 = scores(g3.tc.to_numpy(), g3p, g3.pr.to_numpy(), g3.pn.to_numpy(), g3.tr.to_numpy(), g3.tn.to_numpy(), ("res", "nres", "empty"))
g20["mae_by_box"] = mae_box(g3.region.to_numpy(), g3.pr.to_numpy(), g3.pn.to_numpy(), g3.tr.to_numpy(), g3.tn.to_numpy())
g20["f1_by_box"] = f1_box(g3.region.to_numpy(), g3.tc.to_numpy(), g3p, ("res", "nres", "empty"))
best20 = max(m20, key=lambda k: m20[k]["right"])
def confusion(tc, p3):
    return {t: {p: float(((tc == t) & (p3 == p)).sum() / (tc == t).sum()) for p in ("res", "nres", "empty")} for t in ("res", "nres", "empty")}
qb = P20[best20]
EPS = 1e-3
def ttype(d):
    cov = d.tr + d.tn
    return np.select([(d.tc == "empty") & (cov == 0), d.tc == "empty", (d.tr > EPS) & (d.tn > EPS), (cov >= .85) & (d.tc == "res"), (cov >= .85) & (d.tc == "nres"), d.tc == "res"],
                     ["empty, no building", "empty, sliver", "mixed", "pure residential", "pure non-residential", "partial residential"], "partial non-residential")
def mae_by(d):
    d = d.assign(t=ttype(d), m=(np.abs(d.pr - d.tr) + np.abs(d.pn - d.tn)) / 2)
    g = d.groupby("t"); return {k: dict(mae=float(v.m.mean()), share=float(len(v) / len(d))) for k, v in g}
# the two real example cells from the inputs slides (presentation/make_input_examples.py)
EXF = ROOT / "presentation/figures/inputs/inputs_examples.json"
ex_pred = {}
if EXF.exists():
    exj = json.loads(EXF.read_text())
    for nm, (x, y) in [("building", exj["cell"]), ("empty", exj["empty_cell"])]:
        row = qb[(qb.region == "NYC_NE") & (qb.utm_x == int(x)) & (qb.utm_y == int(y))]
        if len(row): r0 = row.iloc[0]; ex_pred[nm] = dict(tr=float(r0.tr), tn=float(r0.tn), pr=float(r0.pr), pn=float(r0.pn), tc=r0.tc, pred=r0.pred3)
# classifiers (trained on the class label): week-19 run plus the week-21 S2 classification runs (finished trials only)
CLF_NAMES = {"c_lr_ae": "Logistic regression", "c_pls1_lr": "PLS-1 + logistic", "c_pls2_lr": "PLS-2 + logistic", "c_xgbclf_ae_s2": "XGBoost clf + S2",
             "c_xgbclf_ae": "XGBoost clf", "c_xgbclf_s2": "XGBoost clf, S2 only", "c_lr_ae_s2": "Logistic regression + S2",
             "c_lr_rings_s2": "Logistic regression + rings + S2", "c_xgbclf_rings_s2": "XGBoost clf + rings + S2", "c_xgbclf_rings_s2_scaled": "XGBoost clf + rings + S2, scaled"}
CLF_S2 = {"c_xgbclf_ae_s2", "c_xgbclf_s2", "c_lr_ae_s2", "c_lr_rings_s2", "c_xgbclf_rings_s2", "c_xgbclf_rings_s2_scaled"}
clf_dirs = [W19 / "trials"] + sorted((ROOT / "outputs/week21_s2_classification").glob("*/trials"))
mclf = {}
for tdir in clf_dirs:
    for t in sorted(tdir.iterdir()):
        if t.name not in CLF_NAMES or not (t / "DONE").exists(): continue
        q = pd.concat([pd.read_parquet(f) for f in sorted((t / "folds").glob("*/preds.parquet"))])
        tc, p2 = q.tc.to_numpy(), q.pred2.to_numpy(); o = dict(name=CLF_NAMES[t.name], s2=t.name in CLF_S2, run=str(t.parent.parent.relative_to(ROOT)), n=int(len(q)), right=float((p2 == tc).mean()))
        for c in ("res", "nres"):
            tp = ((p2 == c) & (tc == c)).sum(); fp = ((p2 == c) & (tc != c)).sum(); fn = ((p2 != c) & (tc == c)).sum()
            o[c] = dict(recall=float(tp / (tc == c).sum()), f1=float(2 * tp / (2 * tp + fp + fn)))
        o["macro_f1"] = float((o["res"]["f1"] + o["nres"]["f1"]) / 2); o["f1_by_box"] = f1_box(q.region.to_numpy(), tc, p2, ("res", "nres")); mclf[t.name] = o
out["metrics"] = dict(week19_clf=mclf, week19=m19, ghsl19=g19, week20=m20, ghsl20=g20, best20=best20,
                      confusion20=dict(best=confusion(qb.tc.to_numpy(), qb.pred3.to_numpy()), ghsl=confusion(g3.tc.to_numpy(), g3p)),
                      mae_by_type20=dict(best=mae_by(qb), ghsl=mae_by(g3)), examples=ex_pred)
# India (week 21): week-19 trials re-run on 10 India cities, leave one city out within India; GHSL on the same balanced tiles
# (scripts/run_week21_india_ae_s2.py, scripts/score_week21_india_ghsl.py)
IND = ROOT / "outputs/week21_india_ae_s2/20261120_155612"
IND_NAMES = {"r_xgb_ae": "AlphaEarth", "r_xgb_ae_s2": "AlphaEarth + S2", "r_xgb_rings_s2": "AlphaEarth + rings + S2",
             "c_xgbclf_ae_s2": "AlphaEarth + S2, XGBoost classifier", "ab_shape": "Footprint shape only", "ab_img": "S2 imagery only",
             "ab_score": "GHSL-style S2 score only", "ab_ae_shape": "AlphaEarth + shape", "ab_ae_img": "AlphaEarth + S2 imagery"}
ind = dict(run=str(IND.relative_to(ROOT)), cities={}, trials={})
for t, nm in IND_NAMES.items():
    sc = json.loads((IND / "deck/trials" / t / "score.json").read_text()); kind = json.loads((IND / "deck/trials" / t / "config.json").read_text())["kind"]
    per = {r[4:].title(): v["macro_f1"] for r, v in sc["by_region"].items()}
    ind["trials"][t] = dict(name=nm, kind=kind, n=sc["n"], right=sc["right3"] / sc["n"], macro_f1_pooled=sc["macro_f1"],
                            macro_f1_city_mean=float(np.mean(list(per.values()))), macro_f1_by_city=per,
                            res_right=sc["res"]["right3"] / sc["res"]["n"], nres_right=sc["nres"]["right3"] / sc["nres"]["n"])
gi = json.loads((IND / "ghsl_baseline.json").read_text())
ind["ghsl"] = dict(name="GHSL", n=gi["n"], right=gi["right3"], macro_f1_pooled=gi["macro_f1_pooled"], macro_f1_city_mean=gi["macro_f1_city_mean"],
                   macro_f1_by_city={r["city"][4:].title(): r["macro_f1"] for r in gi["per_city"]},
                   nres_right_by_city={r["city"][4:].title(): r["nres_right"] for r in gi["per_city"]})
for c in sorted(ind["ghsl"]["macro_f1_by_city"]):
    st = json.loads((IND / "features/checkpoints" / f"IND_{c.upper()}.json").read_text())
    ind["cities"][c] = dict(tiles=st["balanced"], buildings=st["buildings"])
ind["n_tiles"] = int(sum(v["tiles"] for v in ind["cities"].values()))
out["india"] = ind
p = ROOT / "presentation/deck_kyle_data.json"; p.write_text(json.dumps(out, indent=1)); print("wrote", p)
print(json.dumps(dict(funnel=funnel, composition={k: round(v, 4) for k, v in comp.items()}, conc=conc), indent=1))
