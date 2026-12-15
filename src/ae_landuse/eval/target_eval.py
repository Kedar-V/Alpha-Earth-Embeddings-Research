"""Score a trained tile- or footprint-level model on a frozen target cohort (headline = test split), with the GHSL baseline
re-scored on the same IDs. Outputs per-region predictions, pooled / by-region / by-SMOD tables, summary.json."""
from __future__ import annotations

import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd

from ae_landuse.config import AE_BANDS, PathsConfig, TrainConfig
from ae_landuse.eval import scoring, target_cohort, target_features
from ae_landuse.run_context import RunContext

PRED_COLS = ["tile_id", "region", "utm_x", "utm_y", "split", "tc", "tr", "tn", "smod_code", "smod_l1", "smod_l2"]


def _atomic_parquet(df: pd.DataFrame, dst: Path) -> None:
    tmp = dst.with_suffix(".tmp.parquet")
    df.to_parquet(tmp, index=False)
    tmp.replace(dst)


def infer_region(region: str, feat_dir: str, model_path: str, device_str: str, out_path: str, paths: PathsConfig,
                 tta_years: tuple[int, ...] = ()) -> dict[str, Any]:
    import numpy as np
    import torch

    from ae_landuse.eval.predict import TilePredictor, load_net
    from ae_landuse.training.inputs import InputSpec

    out = Path(out_path)
    if out.exists():
        return {"region": region, "status": "cached"}
    t0 = time.time()
    device = torch.device(device_str)
    torch.cuda.set_device(device)
    ck = torch.load(model_path, map_location="cpu", weights_only=False)
    tcfg = TrainConfig(**{k: v for k, v in ck.get("tcfg", {}).items() if k in TrainConfig.__dataclass_fields__})
    level = ck.get("level", "tile")
    cfg = target_features.model_feature_cfg((region,), paths, ck)
    extra = ["bidx"] if level == "footprint" else []
    # tile-level table of the same cohort and embedding: <cohort>[__footprint][__<embedding>] -> <cohort>[__<embedding>]
    tile_dir = Path(feat_dir).with_name(Path(feat_dir).name.replace("__footprint", ""))
    df = target_features.read_region(Path(feat_dir), tile_dir, region, [*PRED_COLS, *extra, *AE_BANDS, *cfg.side_columns])
    norm = {k: np.asarray(ck[k]) for k in ("mu_a", "sd_a", "mu_s", "sd_s")}
    pred = TilePredictor(df, cfg.side_columns, norm, paths.ae_rasters_dir, device, pad_px=tcfg.pad_px,
                         level=level, bid_dir=Path(feat_dir) if level == "footprint" else None,
                         ae_mode=ck.get("ae_mode", "centre"),
                         ae_stats=(ck["mu_m"], ck["sd_m"]) if ck.get("ae_mode", "centre") != "centre" else None,
                         input_spec=InputSpec.from_payload(ck), years=tuple(tta_years), tta=bool(tta_years))
    pr, pn = pred.predict(load_net(ck, tcfg, device), tcfg.eval_batch_size)
    res = df[PRED_COLS].copy()
    res["pr"], res["pn"] = pr.cpu().numpy(), pn.cpu().numpy()
    _atomic_parquet(res, out)
    return {"region": region, "status": "done", "n": len(res), "device": device_str, "sec": round(time.time() - t0, 1)}


def ghsl_baseline(cohort_dir: Path, paths: PathsConfig) -> pd.DataFrame:
    """GHSL 2-way shares at every cohort tile, frozen next to the cohort IDs (computed once)."""
    from ae_landuse.ghsl import GHSLPipeline

    dst = Path(cohort_dir) / "baseline_ghsl_2way.parquet"
    if not dst.exists():
        cohort = target_cohort.load(cohort_dir)
        cfg = target_features.feature_cfg(tuple(sorted(cohort["region"].unique())), paths)
        g = GHSLPipeline(cfg).sample_frame(cohort[PRED_COLS])
        _atomic_parquet(g, dst)
    return pd.read_parquet(dst)


def report(preds: pd.DataFrame, ghsl: pd.DataFrame, out_dir: Path, method: str = "vit", delta: float = 0.0,
           suffix: str = "") -> dict[str, Any]:
    """Both headline metrics (soft MAE clipped, macro F1) per split: pooled, by region, by SMOD L1.

    `delta` is the ViT decision offset (res iff pr - pn >= delta); GHSL is always scored at its own argmax.
    """
    out: dict[str, Any] = {}
    preds = preds.assign(country=preds["region"].str.split("_").str[0])
    ghsl = ghsl.assign(country=ghsl["region"].str.split("_").str[0])
    m_cols = ["n", "soft_mae", "macro_f1", "selection_score", "acc", "mae_res", "mae_nres", "res_recall", "nres_recall"]
    for split in ("test", "val"):
        pv = preds[preds["split"] == split]
        pg_all = ghsl[ghsl["split"] == split]
        pg = pg_all.dropna(subset=["pr", "pn"])
        if pv.empty:
            continue
        sec: dict[str, Any] = {"coverage": {method: round(len(pv) / len(pg_all), 6) if len(pg_all) else None,
                                            "ghsl": round(len(pg) / len(pg_all), 6) if len(pg_all) else None}}
        tables = {}
        for grp in (None, "country", "region", "smod_l1"):
            v_all, v_rows = scoring.score_frame(pv, grp, delta=delta)
            g_all, g_rows = scoring.score_frame(pg, grp)
            if grp is None:
                sec[method] = v_all
                sec["ghsl"] = g_all
                continue
            vt = pd.DataFrame(v_rows)[[grp, *m_cols]]
            gt = pd.DataFrame(g_rows)[[grp, *m_cols]]
            t = vt.merge(gt, on=grp, how="outer", suffixes=(f"_{method}", "_ghsl"))
            t.to_csv(out_dir / f"{split}_by_{grp}{suffix}.csv", index=False)
            tables[grp] = t.to_dict(orient="records")
        sec["tables"] = tables
        out[split] = sec
    return out


def run(model_path: Path, cohort_dir: Path, paths: PathsConfig, run_dir: Path | None = None, gpus: int = 0,
        base_dir: Path | None = None, launch_meta: dict | None = None, tune_offset: bool = False,
        regions: tuple[str, ...] | None = None, tta_years: tuple[int, ...] = ()) -> Path:
    """Score `model_path` on a frozen cohort (all its regions, or only `regions`, e.g. the held-out region of a
    leave-one-region-out fold). Test = headline; GHSL is scored on the same tiles. `tta_years`: average the
    predictions over the base year and these extra annual layers (they must be fetched for the cohort's regions)."""
    import torch

    ck = torch.load(model_path, map_location="cpu", weights_only=False)
    from ae_landuse.embeddings import check_same

    check_same(f"model {model_path}", ck.get("embedding"), paths.embedding)  # models before the option: alphaearth
    level = ck.get("level", "tile")
    feat_dir = target_features.features_dir(paths, cohort_dir, level)
    meta = target_cohort.load_meta(cohort_dir)
    all_regions = tuple(meta["spec"]["regions"])
    if regions:
        unknown = sorted(set(regions) - set(all_regions))
        if unknown:
            raise SystemExit(f"regions {unknown} are not in cohort {Path(cohort_dir).name}")
    regions = tuple(r for r in all_regions if not regions or r in regions)
    # Two-stage models (training.finetune): fine-tune tiles of this cohort in the scored regions are in-sample.
    # A leave-one-region-out fold scored on its held-out region is not (the set excluded that region).
    ft = ck.get("finetune") or {}
    val_in_sample = bool(ft) and ft.get("cohort_digest") == meta["digest"] and bool(set(ft.get("regions", [])) & set(regions))
    ft_summary = {k: ft.get(k) for k in ("base_model", "base_sha256", "set_dir", "set_digest", "set_spec", "n_tiles", "epochs",
                                         "lr", "freeze", "in_sample_split")} if ft else None
    if val_in_sample and tune_offset:
        raise SystemExit(f"{model_path} was fine-tuned on the val split of {Path(cohort_dir).name}; "
                         "a decision offset tuned there would be in-sample. Drop --tune-offset.")
    del ck
    ctx = RunContext(base_dir=base_dir or (paths.outputs_dir / "target_eval" / Path(cohort_dir).name), run_dir=run_dir,
                     launch_meta={"model": str(model_path), "level": level, "cohort": str(cohort_dir), "cohort_digest": meta["digest"],
                                  "regions": list(regions), "tta_years": list(tta_years), **(launch_meta or {})})
    with ctx:
        pred_dir = ctx.run_dir / "preds"
        pred_dir.mkdir(parents=True, exist_ok=True)
        n_gpu = gpus or torch.cuda.device_count()
        jobs = {r: (r, str(feat_dir), str(model_path), f"cuda:{i % n_gpu}", str(pred_dir / f"{r}.parquet"), paths,
                    tuple(tta_years)) for i, r in enumerate(regions)}
        ctx.update_progress(stage="inference", completed=0, total=len(jobs))
        done = 0
        with ProcessPoolExecutor(max_workers=min(n_gpu, len(jobs)), mp_context=mp.get_context("spawn")) as pool:
            futs = {pool.submit(infer_region, *a): r for r, a in jobs.items()}
            for fut in as_completed(futs):
                res = fut.result()
                done += 1
                ctx.log(f"inference {futs[fut]}: {res}", stage="inference")
                ctx.update_progress(stage="inference", completed=done, total=len(jobs))
        preds = pd.concat([pd.read_parquet(pred_dir / f"{r}.parquet") for r in regions], ignore_index=True)
        ghsl = ghsl_baseline(cohort_dir, paths)
        ghsl = ghsl[ghsl["region"].isin(regions)].reset_index(drop=True)
        if len(preds) != len(ghsl):
            raise RuntimeError(f"predictions cover {len(preds)} of {len(ghsl)} cohort tiles in {len(regions)} regions")
        ctx.update_progress(stage="ghsl", completed=1, total=1)
        split_counts = None
        if val_in_sample:
            # Pooled fine-tune sets carry their own holdout: score it as "test", fine-tune tiles as "val" (in-sample);
            # guard-band tiles get "guard" and drop out of every table. Val-split sets keep the cohort split.
            from ae_landuse.training.finetune import scoring_splits

            lab = scoring_splits(Path(ft["set_dir"]), preds["tile_id"])
            if lab is not None:
                preds = preds.assign(split=lab)
                ghsl = ghsl.drop(columns="split").merge(preds[["tile_id", "split"]], on="tile_id", how="left",
                                                        validate="one_to_one")
                split_counts = preds["split"].value_counts().to_dict()
                ctx.log(f"pooled fine-tune set: scoring splits {split_counts} (test = holdout)", stage="report")
        ctx.update_progress(stage="report", completed=0, total=1)
        summary = report(preds, ghsl, ctx.run_dir)
        for split, sec in summary.items():
            v, g = sec["vit"], sec["ghsl"]
            if split == "val" and val_in_sample:
                sec["in_sample"] = True  # fine-tune set came from this split: not a held-out score
            ctx.log(f"[{split}{' (IN-SAMPLE: fine-tuned on it)' if split == 'val' and val_in_sample else ''}] ViT soft_MAE={v['soft_mae']:.4f} F1={v['macro_f1']:.4f} (n={v['n']:,}) | "
                    f"GHSL soft_MAE={g['soft_mae']:.4f} F1={g['macro_f1']:.4f} (n={g['n']:,})", stage="report")
        extra: dict[str, Any] = {}
        if tune_offset:
            # Decision offset tuned on the cohort's val split only, then applied unchanged to test.
            off = scoring.tune_offset(preds[preds["split"] == "val"])
            extra["decision_offset"] = off
            extra["with_offset"] = report(preds, ghsl, ctx.run_dir, delta=off["delta"], suffix="_offset")
            v = extra["with_offset"]["test"]["vit"]
            ctx.log(f"[test, offset delta={off['delta']:+.3f} tuned on val] ViT soft_MAE={v['soft_mae']:.4f} "
                    f"F1={v['macro_f1']:.4f} res_recall={v['res_recall']:.3f} nres_recall={v['nres_recall']:.3f}", stage="report")
        ctx.mark_done({"model": str(model_path), "level": level, "features": str(feat_dir), "cohort": str(cohort_dir), "cohort_digest": meta["digest"],
                       "regions": list(regions), "tta_years": list(tta_years),
                       "headline_split": "test", "finetune": ft_summary, "val_in_sample": val_in_sample, "split_counts": split_counts,
                       **summary, **extra})
        return ctx.run_dir
