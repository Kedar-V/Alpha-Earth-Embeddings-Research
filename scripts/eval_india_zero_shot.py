"""Eval-only zero-shot USA -> India (tile / 2-way / tile_balance) on the expanded_boxes India eval tiles.

India is never trained on, so instead of full preprocessing this job:
  1. features  (CPU, one process per city): takes the labelled, balanced India tiles from
     pipeline_data/preprocessed/expanded_boxes/tiles (tr/tn/tc/bal + GHSL SMOD already attached),
     keeps res/nres tiles inside our 60x60 km AE raster, and computes only the model inputs at those
     tiles: 64 centre AE values, 384 ring features (prefix-sum extractor), 10 S2 tile features.
  2. inference (GPU, one process per city, spread over GPUs): US-trained ViT fusion model -> pr, pn.
  3. ghsl      : GHSL 2-way baseline sampled at the exact same tiles.
  4. report    : overall / by-city / by-SMOD, for all 10 cities and for the 6 cities whose eval box
                 is fully inside our rasters.

Every per-city output is written atomically and reused on relaunch (--run-dir <existing run>).
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from ae_landuse.config import AE_BANDS, PathsConfig, PipelineConfig, TrainConfig  # noqa: E402
from ae_landuse.run_context import RunContext, utc_now  # noqa: E402

INDIA_REGIONS = (
    "IND_AHMEDABAD", "IND_BENGALURU", "IND_CHENNAI", "IND_DELHI", "IND_HYDERABAD",
    "IND_JAIPUR", "IND_KOLKATA", "IND_LUCKNOW", "IND_MUMBAI", "IND_PUNE",
)
# Cities whose expanded_boxes eval box is larger than our 60x60 km rasters (only the inside subset is scored).
PARTIAL_BOX = ("IND_CHENNAI", "IND_JAIPUR", "IND_KOLKATA", "IND_LUCKNOW")
EXPANDED_TILES = ROOT / "pipeline_data/preprocessed/expanded_boxes/tiles"
DEFAULT_MODEL = ROOT / "outputs/clean_pipeline/loco_us_to_india_tile_2way_tile_balance/20261202_225833/us_full_model.pt"
MARGIN_M = 250.0  # keep tiles >= 250 m inside the AE raster (ring radius 200 m + patch half-width 80 m)
LABEL_COLS = ["region", "utm_x", "utm_y", "tc", "tr", "tn", "bal", "smod_code", "smod_l1", "smod_l2"]


def _ind_cfg() -> PipelineConfig:
    return PipelineConfig(level="tile", task="2way", balance_strategy="tile_balance", regions=INDIA_REGIONS,
                          use_rings=True, paths=PathsConfig(outputs_dir=(ROOT / "outputs/clean_pipeline")).resolved())


def _atomic_parquet(df: pd.DataFrame, dst: Path) -> None:
    tmp = dst.with_suffix(".tmp.parquet")
    df.to_parquet(tmp, index=False)
    tmp.replace(dst)


# --------------------------------------------------------------------------- stage 1: features
def features_city(city: str, out_path: str, ring_threads: int) -> dict[str, Any]:
    import rasterio
    from pyproj import Transformer

    from ae_landuse.fetch.alphaearth import dequantize_aef
    from ae_landuse.preprocessing.rings import RingFeatureExtractor
    from ae_landuse.s2.tile import TileS2Extractor

    out = Path(out_path)
    if out.exists():
        return {"city": city, "status": "cached", "n": len(pd.read_parquet(out, columns=["region"]))}
    t0 = time.time()
    paths = _ind_cfg().paths
    tiles = pd.read_parquet(EXPANDED_TILES / f"{city}.parquet", columns=LABEL_COLS)
    n_expanded = int((tiles["bal"] & tiles["tc"].isin(["res", "nres"])).sum())
    tiles = tiles[tiles["bal"] & tiles["tc"].isin(["res", "nres"])]

    with rasterio.open(paths.ae_rasters_dir / f"{city}.tif") as src:
        b, ae_crs, tr = src.bounds, src.crs, src.transform
        inside = (
            (tiles["utm_x"] > b.left + MARGIN_M) & (tiles["utm_x"] < b.right - MARGIN_M)
            & (tiles["utm_y"] > b.bottom + MARGIN_M) & (tiles["utm_y"] < b.top - MARGIN_M)
        )
        tiles = tiles[inside].reset_index(drop=True)
        raw = src.read()
    rows = ((tr.f - tiles["utm_y"].to_numpy()) // 10).astype(int)
    cols = ((tiles["utm_x"].to_numpy() - tr.c) // 10).astype(int)
    ae = pd.DataFrame(dequantize_aef(raw[:, rows, cols]).T.astype(np.float32), columns=list(AE_BANDS))
    t_ae = time.time()
    rings = RingFeatureExtractor().extract_from_raw(raw, rows, cols, threads=ring_threads)
    del raw
    t_rings = time.time()

    # S2: reproject tile centres into the mosaic's own CRS (Ahmedabad's mosaic is UTM 42, its AE raster UTM 43).
    s2x = TileS2Extractor(paths.s2_mosaics_dir)
    with rasterio.open(s2x.mosaic_path(city)) as ds:
        s2_raw = ds.read().astype(np.float32)
        s2_tr, s2_crs = ds.transform, ds.crs
    ux, uy = tiles["utm_x"].to_numpy(np.float64), tiles["utm_y"].to_numpy(np.float64)
    reprojected = s2_crs != ae_crs
    if reprojected:
        ux, uy = Transformer.from_crs(ae_crs, s2_crs, always_xy=True).transform(ux, uy)
    s2_cols = np.floor((ux - s2_tr.c) / 10.0).astype(int)
    s2_rows = np.floor((s2_tr.f - uy) / 10.0).astype(int)
    r = s2x.window_radius_px if hasattr(s2x, "window_radius_px") else 2
    ok = (s2_rows >= r) & (s2_rows < s2_raw.shape[1] - r) & (s2_cols >= r) & (s2_cols < s2_raw.shape[2] - r)
    if not ok.all():
        raise RuntimeError(f"{city}: {int((~ok).sum())} tiles fall outside the S2 mosaic")
    s2 = s2x.extract_from_array(s2_raw, rows=s2_rows, cols=s2_cols).reset_index(drop=True)
    del s2_raw

    feats = pd.concat([tiles, ae, s2, rings], axis=1)
    missing = [c for c in _ind_cfg().side_columns if c not in feats.columns]
    if missing:
        raise RuntimeError(f"{city}: missing side columns {missing[:5]}")
    _atomic_parquet(feats, out)
    return {
        "city": city, "status": "done", "n": len(feats), "n_expanded_eval": n_expanded,
        "res": int((feats["tc"] == "res").sum()), "nres": int((feats["tc"] == "nres").sum()),
        "s2_reprojected": bool(reprojected), "sec_ae": round(t_ae - t0, 1), "sec_rings": round(t_rings - t_ae, 1),
        "sec_total": round(time.time() - t0, 1),
    }


# --------------------------------------------------------------------------- stage 2: inference
def infer_city(city: str, feat_path: str, model_path: str, device_str: str, out_path: str) -> dict[str, Any]:
    import torch

    from ae_landuse.training.dataset import RasterPatchCache
    from ae_landuse.training.model import FootprintViTFusion

    out = Path(out_path)
    if out.exists():
        return {"city": city, "status": "cached", "n": len(pd.read_parquet(out, columns=["region"]))}
    t0 = time.time()
    tcfg = TrainConfig()
    cfg = _ind_cfg()
    device = torch.device(device_str)
    torch.cuda.set_device(device)
    ck = torch.load(model_path, map_location="cpu", weights_only=False)
    df = pd.read_parquet(feat_path)
    cache = RasterPatchCache(regions=(city,), ae_rasters_dir=cfg.paths.ae_rasters_dir, level="tile",
                             device=device, bid_dir=None, pad_px=tcfg.pad_px)
    d_r, d_c, d_b, regs_np = cache.build_geo_index(df)
    side_ae = df[list(AE_BANDS)].to_numpy(np.float32)
    side_extra = np.nan_to_num(df[list(cfg.side_columns)].to_numpy(np.float32))
    if side_extra.shape[1] != ck["side_dim"]:
        raise RuntimeError(f"{city}: side_dim {side_extra.shape[1]} != model side_dim {ck['side_dim']}")
    sa = torch.from_numpy((side_ae - ck["mu_a"]) / ck["sd_a"]).to(device)
    ss = torch.from_numpy((side_extra - ck["mu_s"]) / ck["sd_s"]).to(device)
    net = FootprintViTFusion(side_dim=ck["side_dim"], emb_dim=tcfg.emb_dim, patch_size=tcfg.patch_size,
                             depth=tcfg.depth, heads=tcfg.heads, dropout=tcfg.dropout).to(device)
    net.load_state_dict({k: v.to(device) for k, v in ck["model"].items()})
    net.eval()
    n = len(df)
    idx_all = torch.arange(n, device=device)
    pr = np.full(n, np.nan, dtype=np.float32)
    pn = np.full(n, np.nan, dtype=np.float32)
    with torch.no_grad():
        for b in range(0, n, tcfg.eval_batch_size):
            ii, x = cache.gather(idx_all[b : b + tcfg.eval_batch_size], d_r, d_c, d_b, regs_np)
            o = net(x, sa[ii], ss[ii]).float().cpu().numpy()
            ii_np = ii.cpu().numpy()
            pr[ii_np], pn[ii_np] = o[:, 0], o[:, 1]
    if np.isnan(pr).any() or np.isnan(pn).any():
        raise RuntimeError(f"{city}: {int(np.isnan(pr).sum())} tiles without a prediction")
    preds = df[["region", "utm_x", "utm_y", "tc", "tr", "tn", "smod_code", "smod_l1", "smod_l2"]].copy()
    preds["pr"], preds["pn"] = pr, pn
    _atomic_parquet(preds, out)
    return {"city": city, "status": "done", "n": n, "device": device_str, "sec": round(time.time() - t0, 1)}


# --------------------------------------------------------------------------- orchestration
def _mem_available_gb() -> float:
    with open("/proc/meminfo") as fh:
        for line in fh:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1e6
    return 0.0


def _run_stage(ctx: RunContext, stage: str, jobs: dict[str, tuple], fn, workers: int) -> dict[str, dict]:
    """Run per-city jobs in a spawn process pool; progress/manifest per city; failures recorded, not fatal mid-stage."""
    results: dict[str, dict] = {}
    total = len(jobs)
    ctx.update_progress(stage=stage, completed=0, total=total, extra={"workers": workers})
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        futs = {pool.submit(fn, *args): city for city, args in jobs.items()}
        for fut in as_completed(futs):
            city = futs[fut]
            try:
                res = fut.result()
                results[city] = res
                ctx.update_manifest(f"{stage}:{city}", {**res, "completed_at": utc_now()})
                ctx.log(f"{stage} {city}: {res}", stage=stage)
            except Exception as exc:  # noqa: BLE001
                ctx.record_failure(f"{stage}:{city}", exc, stage=stage)
                ctx.update_manifest(f"{stage}:{city}", {"city": city, "status": "failed", "error": repr(exc)[:300],
                                                       "completed_at": utc_now()})
                ctx.log(f"{stage} {city}: FAILED {exc!r}\n{traceback.format_exc()}", stage=stage)
            done = len(results)
            rate = done / max(time.time() - t0, 1e-6)
            ctx.update_progress(stage=stage, completed=done, total=total, extra={
                "workers": workers, "failed_cities": sorted(futs[f] for f in futs if f.done() and futs[f] not in results),
                "stage_eta_seconds": round((total - done) / rate, 1) if done else None,
                "cities_done": sorted(results),
            })
    failed = sorted(set(jobs) - set(results))
    if failed:
        raise RuntimeError(f"stage {stage} failed for {failed}; see failures/ and job.log, then relaunch with --run-dir")
    return results


def _report(ctx: RunContext, preds: pd.DataFrame, ghsl: pd.DataFrame, feat_meta: dict[str, dict]) -> dict[str, Any]:
    from ae_landuse.training.metrics import Evaluator
    from loco_us_to_india import _plot_smod

    ev = Evaluator(task="2way")
    ghsl = ghsl.merge(preds[["region", "utm_x", "utm_y", "smod_l1"]], on=["region", "utm_x", "utm_y"], how="left")
    out: dict[str, Any] = {}
    subsets = {"all10": list(INDIA_REGIONS), "full_box6": [c for c in INDIA_REGIONS if c not in PARTIAL_BOX]}
    for name, cities in subsets.items():
        pv, pg = preds[preds.region.isin(cities)], ghsl[ghsl.region.isin(cities)]
        v_all, v_city = ev.score_frame(pv)
        g_all, g_city = ev.score_frame(pg)
        city_cmp = v_city[["region", "n", "acc", "macro_f1", "mae_mean"]].merge(
            g_city[["region", "n", "acc", "macro_f1", "mae_mean"]], on="region", suffixes=("_vit", "_ghsl"))
        city_cmp.to_csv(ctx.run_dir / f"india_by_city_{name}.csv", index=False)
        smod_rows = []
        for grp in ["urban", "semi_urban", "rural"]:
            sv, sg = pv[pv.smod_l1 == grp], pg[pg.smod_l1 == grp]
            if len(sv) == 0:
                continue
            mv, _ = ev.score_frame(sv)
            mg, _ = ev.score_frame(sg)
            smod_rows.append({"smod_l1": grp, "n": mv["n"], "pct": round(100.0 * mv["n"] / len(pv), 1),
                              "acc_vit": mv["acc"], "macro_f1_vit": mv["macro_f1"], "mae_mean_vit": mv["mae_mean"],
                              "res_recall_vit": mv["res_recall"], "nres_recall_vit": mv["nres_recall"],
                              "n_ghsl": mg["n"], "acc_ghsl": mg["acc"], "macro_f1_ghsl": mg["macro_f1"],
                              "mae_mean_ghsl": mg["mae_mean"]})
        smod_df = pd.DataFrame(smod_rows)
        smod_df.to_csv(ctx.run_dir / f"india_by_smod_{name}.csv", index=False)
        if len(smod_df):
            _plot_smod(smod_df.rename(columns={"pct": "pct_of_india"}), ctx.run_dir / f"us_to_india_smod_{name}.png")
        out[name] = {"vit": v_all, "ghsl": g_all, "by_city": city_cmp.to_dict(orient="records"),
                     "by_smod": smod_df.to_dict(orient="records")}
        ctx.log(f"[{name}] ViT acc={v_all['acc']:.4f} F1={v_all['macro_f1']:.4f} MAE={v_all['mae_mean']:.4f} (n={v_all['n']:,}) | "
                f"GHSL acc={g_all['acc']:.4f} F1={g_all['macro_f1']:.4f} MAE={g_all['mae_mean']:.4f} (n={g_all['n']:,})", stage="report")
    out["tiles_per_city"] = {c: {k: m.get(k) for k in ("n", "n_expanded_eval", "res", "nres", "s2_reprojected")}
                             for c, m in feat_meta.items()}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--run-dir", type=Path, default=None, help="Existing run dir to resume (per-city outputs reused)")
    ap.add_argument("--cpu-workers", type=int, default=0, help="0 = auto from free RAM (~14 GB per city worker)")
    ap.add_argument("--ring-threads", type=int, default=4)
    ap.add_argument("--gpus", type=int, default=0, help="0 = all visible GPUs")
    ap.add_argument("--reuse-from", type=Path, default=None,
                    help="Earlier eval run dir: link its model-independent features + GHSL preds instead of recomputing")
    args = ap.parse_args()

    import torch

    ctx = RunContext(base_dir=ROOT / "outputs/clean_pipeline/india_zero_shot_eval",
                     run_dir=args.run_dir.resolve() if args.run_dir else None,
                     launch_meta={"model": str(args.model), "tiles": str(EXPANDED_TILES), "mode": "eval_only",
                                  "reuse_from": str(args.reuse_from) if args.reuse_from else ""})
    with ctx:
        feat_dir = ctx.run_dir / "features" / "checkpoints"
        pred_dir = ctx.run_dir / "preds"
        feat_dir.mkdir(parents=True, exist_ok=True)
        pred_dir.mkdir(parents=True, exist_ok=True)
        if args.reuse_from:
            src = args.reuse_from.resolve()
            for c in INDIA_REGIONS:
                dst = feat_dir / f"{c}.parquet"
                if not dst.exists():
                    dst.symlink_to(src / "features" / "checkpoints" / f"{c}.parquet")
            if not (ctx.run_dir / "ghsl_preds.parquet").exists():
                (ctx.run_dir / "ghsl_preds.parquet").symlink_to(src / "ghsl_preds.parquet")
            ctx.log(f"Reusing model-independent features + GHSL preds from {src}", stage="features")

        avail = _mem_available_gb()
        cpu_workers = args.cpu_workers or max(1, min(len(INDIA_REGIONS), int((avail - 40) // 14), (os.cpu_count() or 8) // args.ring_threads))
        ctx.log(f"Stage features: {cpu_workers} city workers x {args.ring_threads} ring threads (MemAvailable {avail:.0f} GB)", stage="features")
        feat_meta = _run_stage(ctx, "features",
                               {c: (c, str(feat_dir / f"{c}.parquet"), args.ring_threads) for c in INDIA_REGIONS},
                               features_city, cpu_workers)

        n_gpu = args.gpus or torch.cuda.device_count()
        # Biggest cities first so they don't share a GPU queue tail.
        order = sorted(INDIA_REGIONS, key=lambda c: -feat_meta[c]["n"])
        jobs = {c: (c, str(feat_dir / f"{c}.parquet"), str(args.model), f"cuda:{i % n_gpu}", str(pred_dir / f"{c}.parquet"))
                for i, c in enumerate(order)}
        ctx.log(f"Stage inference: {len(jobs)} cities over {n_gpu} GPUs", stage="inference")
        _run_stage(ctx, "inference", jobs, infer_city, min(n_gpu, len(jobs)))
        preds = pd.concat([pd.read_parquet(pred_dir / f"{c}.parquet") for c in INDIA_REGIONS], ignore_index=True)

        ctx.update_progress(stage="ghsl", completed=0, total=len(INDIA_REGIONS))
        ghsl_path = ctx.run_dir / "ghsl_preds.parquet"
        if not ghsl_path.exists():
            from ae_landuse.ghsl import GHSLPipeline

            gp = GHSLPipeline(_ind_cfg())
            gp.evaluate_preprocessed(ctx.run_dir / "features")
            _atomic_parquet(pd.read_parquet(gp.ctx.run_dir / "preds.parquet"), ghsl_path)
            ctx.log(f"GHSL baseline done ({gp.ctx.run_dir})", stage="ghsl")
        ghsl = pd.read_parquet(ghsl_path)

        ctx.update_progress(stage="report", completed=0, total=1)
        summary = _report(ctx, preds, ghsl, feat_meta)
        ctx.mark_done({"model": str(args.model), "n_tiles": len(preds), **summary})


if __name__ == "__main__":
    main()
