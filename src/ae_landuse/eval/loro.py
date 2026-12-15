"""Leave-one-region-out (LORO) report for fine-tuned (two-stage) models on a target cohort.

Each fold <loro_dir>/fold_<REGION>/ holds a model fine-tuned on a set that excluded REGION, and its target-eval on
REGION only (<fold>/target_eval/preds/<REGION>.parquet). Pooling every fold's held-out predictions gives one
prediction per cohort tile from a model that never saw that tile's region. This module checks every region is
covered exactly once, then scores the pool with the standard report (pooled, by country, by region, by SMOD):

  <loro_dir>/report/            cohort split as is (test = headline, comparable with zero-shot / GHSL boards)
  <loro_dir>/report_all_tiles/  every tile of each held-out region (val + test; all unseen by its fold)
  <loro_dir>/report_zero_shot/  the stage-1 model on the same tiles (if a zero-shot target-eval dir is given)
  <loro_dir>/loro_by_region.csv per held-out region: LORO vs zero-shot vs GHSL, test split

Optional label-free share calibration (`share_calib=True`): fine-tuning can shift a whole unseen city to one side of
the argmax boundary (ranking intact, threshold wrong). Per held-out region R the decision offset is set so the share
of R's tiles predicted res equals the res share of the OTHER regions' val tiles (labels the fold may use). No label
from R is used; only classes change (soft MAE is unchanged). Written to <loro_dir>/report_share_calib/ and
<loro_dir>/share_calib.csv, plus macro_f1_loro_share in loro_by_region.csv.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ae_landuse.config import PathsConfig
from ae_landuse.eval import target_cohort
from ae_landuse.eval.target_eval import ghsl_baseline, report
from ae_landuse.run_context import RunContext


def fold_dir(loro_dir: Path, region: str) -> Path:
    return Path(loro_dir) / f"fold_{region}"


def collect(loro_dir: Path, regions: tuple[str, ...]) -> pd.DataFrame:
    parts, missing = [], []
    for r in regions:
        f = fold_dir(loro_dir, r) / "target_eval" / "preds" / f"{r}.parquet"
        if not (fold_dir(loro_dir, r) / "target_eval" / "DONE").exists() or not f.exists():
            missing.append(r)
            continue
        parts.append(pd.read_parquet(f))
    if missing:
        raise SystemExit(f"LORO folds not finished for {missing}")
    preds = pd.concat(parts, ignore_index=True)
    if preds["tile_id"].duplicated().any():
        raise RuntimeError("a tile is predicted by more than one fold")
    return preds


def share_matched_deltas(preds: pd.DataFrame) -> pd.DataFrame:
    """Per region: prior = res share of the other regions' val tiles; delta = the (1 - prior) quantile of R's margin
    (pr - pn) over all of R's tiles, so `res iff margin >= delta` predicts res on a `prior` share of R. Label-free for R."""
    rows = []
    for r, d in preds.groupby("region", sort=True):
        other = preds[(preds["region"] != r) & (preds["split"] == "val")]
        prior = float((other["tc"] == "res").mean())
        margin = (d["pr"] - d["pn"]).to_numpy(np.float64)
        delta = float(np.quantile(margin, 1.0 - prior))
        rows.append({"region": r, "prior_res_share": round(prior, 6), "delta": delta,
                     "pred_res_share_argmax": round(float((margin >= 0).mean()), 6),
                     "pred_res_share_calib": round(float((margin >= delta).mean()), 6),
                     "true_res_share": round(float((d["tc"] == "res").mean()), 6)})
    return pd.DataFrame(rows)


def _region_table(sec: dict[str, Any], tag: str) -> pd.DataFrame:
    t = pd.DataFrame(sec["tables"]["region"]).set_index("region")
    return t[["n_vit", "soft_mae_vit", "macro_f1_vit", "soft_mae_ghsl", "macro_f1_ghsl"]].rename(
        columns={"n_vit": "n", "soft_mae_vit": f"soft_mae_{tag}", "macro_f1_vit": f"macro_f1_{tag}"})


def run(loro_dir: Path, cohort_dir: Path, paths: PathsConfig, zero_shot_eval_dir: Path | None = None,
        share_calib: bool = False) -> Path:
    meta = target_cohort.load_meta(cohort_dir)
    regions = tuple(meta["spec"]["regions"])
    ctx = RunContext(base_dir=Path(loro_dir), run_dir=Path(loro_dir), tag="report_share_calib" if share_calib else "report",
                     launch_meta={"cohort": str(cohort_dir), "cohort_digest": meta["digest"], "zero_shot": str(zero_shot_eval_dir),
                                  "share_calib": share_calib})
    with ctx:
        preds = collect(loro_dir, regions)
        ghsl = ghsl_baseline(cohort_dir, paths)
        if len(preds) != len(ghsl) or set(preds["tile_id"]) != set(ghsl["tile_id"]):
            raise RuntimeError(f"pooled LORO predictions cover {len(preds)} of {len(ghsl)} cohort tiles")
        out: dict[str, Any] = {}
        for name, p, g in (("report", preds, ghsl),
                           ("report_all_tiles", preds.assign(split="test"), ghsl.assign(split="test"))):
            d = Path(loro_dir) / name
            d.mkdir(exist_ok=True)
            out[name] = report(p, g, d)
            v, gg = out[name]["test"]["vit"], out[name]["test"]["ghsl"]
            ctx.log(f"[{name}] LORO fine-tuned soft_MAE={v['soft_mae']:.4f} F1={v['macro_f1']:.4f} (n={v['n']:,}) | "
                    f"GHSL soft_MAE={gg['soft_mae']:.4f} F1={gg['macro_f1']:.4f}", stage="report")
        by_region = _region_table(out["report"]["test"], "loro")
        if share_calib:
            deltas = share_matched_deltas(preds)
            deltas.to_csv(Path(loro_dir) / "share_calib.csv", index=False)
            d = Path(loro_dir) / "report_share_calib"
            d.mkdir(exist_ok=True)
            out["report_share_calib"] = report(preds.merge(deltas[["region", "delta"]], on="region"), ghsl, d)
            v = out["report_share_calib"]["test"]["vit"]
            ctx.log(f"[report_share_calib] LORO fine-tuned, label-free share-matched threshold: soft_MAE={v['soft_mae']:.4f} "
                    f"F1={v['macro_f1']:.4f}", stage="report")
            sc = pd.DataFrame(out["report_share_calib"]["test"]["tables"]["region"]).set_index("region")
            by_region = by_region.join(sc[["macro_f1_vit"]].rename(columns={"macro_f1_vit": "macro_f1_loro_share"}))
        if zero_shot_eval_dir is not None:
            zs = pd.concat([pd.read_parquet(Path(zero_shot_eval_dir) / "preds" / f"{r}.parquet") for r in regions],
                           ignore_index=True)
            zs = zs[zs["tile_id"].isin(set(preds["tile_id"]))]
            d = Path(loro_dir) / "report_zero_shot"
            d.mkdir(exist_ok=True)
            out["report_zero_shot"] = report(zs, ghsl, d)
            v = out["report_zero_shot"]["test"]["vit"]
            ctx.log(f"[report_zero_shot] stage-1 model on the same tiles soft_MAE={v['soft_mae']:.4f} F1={v['macro_f1']:.4f}",
                    stage="report")
            z = _region_table(out["report_zero_shot"]["test"], "zero_shot")[["soft_mae_zero_shot", "macro_f1_zero_shot"]]
            by_region = by_region.join(z)
        cols = [c for c in ("n", "soft_mae_loro", "soft_mae_zero_shot", "soft_mae_ghsl", "macro_f1_loro", "macro_f1_loro_share",
                            "macro_f1_zero_shot", "macro_f1_ghsl") if c in by_region.columns]
        by_region[cols].round(4).to_csv(Path(loro_dir) / "loro_by_region.csv")
        ctx.mark_done({"cohort": str(cohort_dir), "cohort_digest": meta["digest"], "regions": list(regions),
                       **{k: {"test": {"vit": v["test"]["vit"], "ghsl": v["test"]["ghsl"]}} for k, v in out.items()}})
    return Path(loro_dir)
