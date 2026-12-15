"""Why do US-trained ViT models lose to GHSL on soft MAE (mostly in urban tiles)?

Reads saved target-eval predictions (no inference) and the frozen GHSL baseline on the same tile IDs, then on test:
  1. error split by SMOD L1 x true class: MAE_res / MAE_nres and signed bias (pred - true), for the ViT and GHSL;
  2. total vs mix: total cover T = tr + tn vs P = pr + pn (clipped), and mix s = tr / T vs pr / (pr + pn);
  3. swaps that isolate amount vs mix: our mix x true total (mix-only error), true mix x our total (amount-only
     error), our mix x GHSL total, GHSL mix x our total;
  4. calibration fitted on the cohort's val split, scored on test (both headline metrics):
     total-scale (one factor), isotonic per output (pooled), isotonic per output per SMOD L1.

Usage: python scripts/diag_urban_mae.py [out_dir]
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ae_landuse.eval import scoring  # noqa: E402

TT = ROOT / "outputs/clean_pipeline/target_transfer"
MODELS = {
    "fp_rings_bldS2": TT / "US_footprint_ES_IND_v1_bs256_20261202_211053",
    "fp_norings_centre": TT / "chain_fp_norings_20261202_222348/fp_norings_aecentre",
    "fp_norings_aemean": TT / "chain_fp_norings_20261202_222348/fp_norings_aemaskedmean",
    "tile_v2": TT / "US_tile_v2_s2fix_ES_IND_v1_bs256_20261202_213754",
}
COHORTS = {"IND": ("target_IND_v1", "target_eval"), "AFR": ("target_AFRICA_v1", "target_eval_AFRICA_v1")}
KEY = ["tile_id", "split", "tc", "tr", "tn", "smod_l1"]


def score(df: pd.DataFrame, pr, pn) -> dict:
    s = scoring.sums_2way((df["tc"] == "res").to_numpy(), df["tr"], df["tn"], pr, pn)
    m = scoring.metrics_from_sums(s)
    return {"soft_mae": round(m["soft_mae"], 4), "mae_res": round(m["mae_res"], 4), "mae_nres": round(m["mae_nres"], 4),
            "macro_f1": round(m["macro_f1"], 4)}


def describe(df: pd.DataFrame, pr: np.ndarray, pn: np.ndarray) -> dict:
    pr, pn = np.clip(pr, 0, 1), np.clip(pn, 0, 1)
    tr, tn = df["tr"].to_numpy(np.float64), df["tn"].to_numpy(np.float64)
    T, P = tr + tn, pr + pn
    return {"n": len(df), "mae_res": np.abs(pr - tr).mean(), "mae_nres": np.abs(pn - tn).mean(),
            "bias_res": (pr - tr).mean(), "bias_nres": (pn - tn).mean(),
            "true_total": T.mean(), "pred_total": P.mean(), "bias_total": (P - T).mean(), "mae_total": np.abs(P - T).mean(),
            "true_mix_res": (tr / np.maximum(T, 1e-9)).mean(), "pred_mix_res": (pr / np.maximum(P, 1e-9)).mean()}


def swaps(df: pd.DataFrame, pr, pn, gr, gn) -> dict:
    pr, pn, gr, gn = (np.clip(np.asarray(a, np.float64), 0, 1) for a in (pr, pn, gr, gn))
    tr, tn = df["tr"].to_numpy(np.float64), df["tn"].to_numpy(np.float64)
    T, P, G = tr + tn, pr + pn, gr + gn
    s_true = np.where(T > 0, tr / np.maximum(T, 1e-9), 0.5)
    s_ours = np.where(P > 0, pr / np.maximum(P, 1e-9), 0.5)
    s_ghsl = np.where(G > 0, gr / np.maximum(G, 1e-9), 0.5)
    out = {}
    for name, s, tot in [("as_is", s_ours, P), ("our_mix_x_true_total", s_ours, T), ("true_mix_x_our_total", s_true, P),
                         ("our_mix_x_ghsl_total", s_ours, G), ("ghsl_mix_x_our_total", s_ghsl, P),
                         ("ghsl_as_is", s_ghsl, G)]:
        out[name] = score(df, s * tot, (1 - s) * tot)["soft_mae"]
    return out


def calibrations(val: pd.DataFrame, test: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    vr, vn = val["pr"].to_numpy(np.float64), val["pn"].to_numpy(np.float64)
    tr_, tn_ = test["pr"].to_numpy(np.float64), test["pn"].to_numpy(np.float64)
    out = {"raw": (tr_, tn_)}
    # one total-scale factor k minimising val soft MAE (grid)
    ks = np.arange(0.3, 1.501, 0.01)
    maes = [score(val, k * vr, k * vn)["soft_mae"] for k in ks]
    k = float(ks[int(np.argmin(maes))])
    out[f"total_scale(k={k:.2f})"] = (k * tr_, k * tn_)
    iso = {}
    for col, tgt in (("pr", "tr"), ("pn", "tn")):
        iso[col] = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(val[col], val[tgt])
    out["isotonic"] = (iso["pr"].predict(test["pr"]), iso["pn"].predict(test["pn"]))
    cr, cn = np.empty(len(test)), np.empty(len(test))
    for lvl, vi in val.groupby("smod_l1").groups.items():
        ti = np.flatnonzero(test["smod_l1"].to_numpy() == lvl)
        if len(ti) == 0:
            continue
        v = val.loc[vi]
        for col, tgt, dst in (("pr", "tr", cr), ("pn", "tn", cn)):
            dst[ti] = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(v[col], v[tgt]).predict(test[col].iloc[ti])
    # SMOD levels present in test but not val (e.g. a single water tile) keep raw preds
    seen = test["smod_l1"].isin(val["smod_l1"].unique()).to_numpy()
    cr[~seen], cn[~seen] = tr_[~seen], tn_[~seen]
    out["isotonic_by_smod"] = (cr, cn)
    return out


FILES = ("error_by_smod_class.csv", "amount_vs_mix_swaps.csv", "calibration_val_fit_test_score.csv")


def unit(coh: str, name: str, ghsl: pd.DataFrame, sub: str) -> tuple[list, list, list]:
    """All three tables for one (cohort, model)."""
    rows_desc, rows_swap, rows_cal = [], [], []
    run = MODELS[name]
    p = pd.concat([pd.read_parquet(f) for f in sorted((run / sub / "preds").glob("*.parquet"))], ignore_index=True)
    df = p[KEY + ["pr", "pn"]].merge(ghsl[["tile_id", "gr", "gn"]], on="tile_id", how="left", validate="one_to_one")
    assert len(df) == len(ghsl), (coh, name, len(df), len(ghsl))
    df = df.dropna(subset=["gr", "gn"])
    val, test = df[df["split"] == "val"].reset_index(drop=True), df[df["split"] == "test"].reset_index(drop=True)
    for lvl, g in [("all", test), *test.groupby("smod_l1")]:
        if len(g) < 100:
            continue
        for tc, gg in [("all", g), *g.groupby("tc")]:
            for src, (a, b) in (("vit", ("pr", "pn")), ("ghsl", ("gr", "gn"))):
                if src == "ghsl" and name != next(iter(MODELS)):
                    continue  # GHSL rows once per cohort
                rows_desc.append({"cohort": coh, "model": name if src == "vit" else "GHSL", "smod_l1": lvl, "tc": tc,
                                  **describe(gg, gg[a].to_numpy(np.float64), gg[b].to_numpy(np.float64))})
        rows_swap.append({"cohort": coh, "model": name, "smod_l1": lvl, **swaps(g, g["pr"], g["pn"], g["gr"], g["gn"])})
    for cal, (cr, cn) in calibrations(val, test).items():
        for lvl, idx in [("all", test.index), *test.groupby("smod_l1").groups.items()]:
            if len(idx) < 100:
                continue
            t = test.loc[idx]
            rows_cal.append({"cohort": coh, "model": name, "calibration": cal, "smod_l1": lvl,
                             **score(t, cr[idx], cn[idx])})
    return rows_desc, rows_swap, rows_cal


def main() -> None:
    from ae_landuse.run_context import RunContext

    run_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    units = [(c, m) for c in COHORTS for m in MODELS]
    ctx = RunContext(base_dir=TT / "diagnostics" / "urban_mae", run_dir=run_dir,
                     launch_meta={"units": [f"{c}__{m}" for c, m in units], "models": {k: str(v) for k, v in MODELS.items()}})
    out = ctx.run_dir
    parts = out / "parts"
    parts.mkdir(exist_ok=True)
    with ctx:
        t0, done = time.time(), 0
        for coh in COHORTS:
            cohort, sub = COHORTS[coh]
            ghsl = None
            for name in MODELS:
                uid = f"{coh}__{name}"
                if all((parts / f"{uid}__{fn}").exists() for fn in FILES):  # resume: unit already written
                    ctx.update_manifest(uid, {"status": "cached"})
                else:
                    ctx.update_manifest(uid, {"status": "running"})
                    if ghsl is None:
                        ghsl = pd.read_parquet(ROOT / "pipeline_data/eval_cohorts" / cohort / "baseline_ghsl_2way.parquet")
                        ghsl = ghsl[KEY + ["pr", "pn"]].rename(columns={"pr": "gr", "pn": "gn"})
                    tu = time.time()
                    try:
                        for fn, rows in zip(FILES, unit(coh, name, ghsl, sub)):
                            tmp = parts / f"{uid}__{fn}.tmp"
                            pd.DataFrame(rows).round(4).to_csv(tmp, index=False)
                            tmp.replace(parts / f"{uid}__{fn}")
                    except Exception as exc:  # keep going; the unit can be rerun alone later
                        ctx.record_failure(uid, exc, stage="diag")
                        ctx.update_manifest(uid, {"status": "failed"})
                        continue
                    ctx.update_manifest(uid, {"status": "done", "sec": round(time.time() - tu, 1)})
                    ctx.log(f"{uid} done in {time.time() - tu:.0f}s", stage="diag")
                done += 1
                rate = done / max(time.time() - t0, 1e-9)
                ctx.update_progress(stage="diag", completed=done, total=len(units),
                                    extra={"eta_seconds": round((len(units) - done) / rate, 0)})
        if ctx.failed_count:
            raise RuntimeError(f"{ctx.failed_count} units failed; rerun with the same run dir to retry them")
        for fn in FILES:
            pd.concat([pd.read_csv(parts / f"{c}__{m}__{fn}") for c, m in units], ignore_index=True).to_csv(out / fn, index=False)
        ctx.mark_done({"outputs": [str(out / fn) for fn in FILES], "units": len(units)})


if __name__ == "__main__":
    main()
