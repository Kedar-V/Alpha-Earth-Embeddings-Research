"""Pooled report for city-level k-fold joint training (training.joint).

Layout of a k-fold run dir: folds.json ({"k", "cohorts", "folds": [[region, ...], ...]}) and per fold
fold_<i>/model.pt plus fold_<i>/target_eval_<cohort>/preds/<region>.parquet for its held-out regions of that cohort.
Pooling every fold's held-out predictions gives one prediction per cohort tile from a model that never saw that tile's
city. Checks every cohort tile is covered exactly once, then scores with the standard target-eval report
(pooled / by country / by region / by SMOD) per cohort and over all cohorts together:

  <root>/report/<cohort>/   and   <root>/report/all/      test split = headline (val drove early stopping)
  <root>/report/by_region.csv                              per city: fold, cohort, model vs GHSL, test split
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from ae_landuse.config import PathsConfig
from ae_landuse.eval import target_cohort
from ae_landuse.eval.target_eval import ghsl_baseline, report
from ae_landuse.run_context import RunContext


def fold_dir(root: Path, i: int) -> Path:
    return Path(root) / f"fold_{i:02d}"


def eval_dir(root: Path, i: int, cohort: str) -> Path:
    return fold_dir(root, i) / f"target_eval_{cohort}"


def load_folds(root: Path) -> dict[str, Any]:
    return json.loads((Path(root) / "folds.json").read_text())


def collect(root: Path, cohort_dir: Path) -> pd.DataFrame:
    """Held-out predictions of every fold for one cohort, with the fold id."""
    folds = load_folds(root)["folds"]
    cohort = Path(cohort_dir).name
    regions = target_cohort.load_meta(cohort_dir)["spec"]["regions"]
    parts, missing = [], []
    for r in regions:
        i = next((j for j, f in enumerate(folds) if r in f), None)
        if i is None:
            raise RuntimeError(f"{r} is in no fold")
        d = eval_dir(root, i, cohort)
        f = d / "preds" / f"{r}.parquet"
        if not (d / "DONE").exists() or not f.exists():
            missing.append(r)
            continue
        parts.append(pd.read_parquet(f).assign(fold=i))
    if missing:
        raise SystemExit(f"{cohort}: folds not finished for {missing}")
    preds = pd.concat(parts, ignore_index=True)
    if preds["tile_id"].duplicated().any():
        raise RuntimeError(f"{cohort}: a tile is predicted by more than one fold")
    return preds


def pooled(root: Path, cohort_dirs: tuple[Path, ...], paths: PathsConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(predictions, GHSL) over all cohorts, each tagged with its cohort; every cohort tile covered exactly once."""
    P, G = [], []
    for cd in cohort_dirs:
        p = collect(root, cd)
        g = ghsl_baseline(cd, paths)
        if len(p) != len(g) or set(p["tile_id"]) != set(g["tile_id"]):
            raise RuntimeError(f"{Path(cd).name}: pooled predictions cover {len(p)} of {len(g)} cohort tiles")
        P.append(p.assign(cohort=Path(cd).name))
        G.append(g.assign(cohort=Path(cd).name))
    return pd.concat(P, ignore_index=True), pd.concat(G, ignore_index=True)


def run(root: Path, cohort_dirs: tuple[Path, ...], paths: PathsConfig) -> Path:
    root = Path(root)
    ctx = RunContext(base_dir=root, run_dir=root, tag="report",
                     launch_meta={"cohorts": [str(c) for c in cohort_dirs], **load_folds(root)})
    with ctx:
        preds, ghsl = pooled(root, cohort_dirs, paths)
        out: dict[str, Any] = {}
        groups = [("all", preds, ghsl)] + [(c, preds[preds["cohort"] == c], ghsl[ghsl["cohort"] == c])
                                           for c in [Path(cd).name for cd in cohort_dirs]]
        for name, p, g in groups:
            d = root / "report" / name
            d.mkdir(parents=True, exist_ok=True)
            out[name] = report(p, g, d)
            v, gg = out[name]["test"]["vit"], out[name]["test"]["ghsl"]
            ctx.log(f"[report {name}] joint k-fold soft_MAE={v['soft_mae']:.4f} F1={v['macro_f1']:.4f} (n={v['n']:,}) | "
                    f"GHSL soft_MAE={gg['soft_mae']:.4f} F1={gg['macro_f1']:.4f}", stage="report")
        t = pd.DataFrame(out["all"]["test"]["tables"]["region"])
        meta = preds.groupby("region").agg(cohort=("cohort", "first"), fold=("fold", "first")).reset_index()
        t = meta.merge(t, on="region")[["region", "cohort", "fold", "n_vit", "soft_mae_vit", "macro_f1_vit",
                                        "soft_mae_ghsl", "macro_f1_ghsl"]]
        t.round(4).to_csv(root / "report" / "by_region.csv", index=False)
        ctx.mark_done({k: {"test": {"vit": v["test"]["vit"], "ghsl": v["test"]["ghsl"]}} for k, v in out.items()})
    return root
