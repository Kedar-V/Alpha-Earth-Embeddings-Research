"""Out-of-domain input ablation for registered ViT models on frozen target cohorts (test split).

Same interventions as the in-sample NYC "ViT attention check", plus S2 and rings removed separately:
  * token masking through the model's own mask channel / key-padding path (mask = 0 on those pixels),
  * vector inputs (ViT output, AE centre, S2 block, ring block) replaced by their mean over the sample,
  * footprint models only: building mask replaced by all ones (tile-style mask).
Both headline metrics (soft MAE clipped, macro F1) at the default decision rule (res iff pr >= pn).

Usage: python scripts/ablate_vit_target.py --models us_tile_2way_tile_balance_v2,us_footprint_2way_tile_balance \
           --cohorts target_IND_v1,target_AFRICA_v1 --n-sample 200000 [--run-dir DIR]
One job per (model, cohort) on its own GPU; results.csv + summary.json + job.log in the run dir.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# 16 x 16 px patch, patch_size 4 -> 4 x 4 tokens, index = row * 4 + col. The tile pixel (7, 7) sits at the
# corner of token 5, so the central 2 x 2 tokens (5, 6, 9, 10) all touch it.
CENTRAL = (5, 6, 9, 10)
OUTER = tuple(t for t in range(16) if t not in CENTRAL)


def _token_pixels(tokens) -> np.ndarray:
    m = np.zeros((16, 16), dtype=bool)
    for t in tokens:
        r, c = divmod(t, 4)
        m[4 * r : 4 * r + 4, 4 * c : 4 * c + 4] = True
    return m


TOKEN_VARIANTS = {
    "full": (),
    "outer_12_tokens_masked": OUTER,
    "central_2x2_tokens_masked": CENTRAL,
    "only_tile_token_kept": tuple(t for t in range(16) if t != 5),
}


def run_job(model_name: str, cohort: str, n_sample: int, device_str: str, out_dir: str, seed: int = 0) -> dict:
    import sys

    sys.path.insert(0, str(ROOT / "src"))
    import torch

    from ae_landuse.config import AE_BANDS, PathsConfig, TrainConfig
    from ae_landuse.eval import scoring, target_features
    from ae_landuse.eval.predict import TilePredictor, load_net
    from ae_landuse.eval.target_cohort import cohorts_root, load_meta

    t0 = time.time()
    log_path = Path(out_dir) / f"{model_name}__{cohort}.log"

    prog_path = Path(out_dir) / f"{model_name}__{cohort}.progress.json"

    def log(msg):
        with open(log_path, "a") as fh:
            fh.write(f"{datetime.now().isoformat(timespec='seconds')} {msg}\n")

    def progress(done_regions, n_regions, tiles, stage):
        tmp = prog_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"stage": stage, "regions_done": done_regions, "regions_total": n_regions,
                                   "tiles_encoded": tiles, "elapsed_s": round(time.time() - t0, 1),
                                   "updated_at": datetime.now().isoformat(timespec="seconds")}))
        tmp.replace(prog_path)

    paths = PathsConfig().resolved()
    device = torch.device(device_str)
    torch.cuda.set_device(device)
    ck = torch.load(paths.data_root / "models" / model_name / "model.pt", map_location="cpu", weights_only=False)
    level = ck.get("level", "tile")
    tcfg = TrainConfig(**{k: v for k, v in ck.get("tcfg", {}).items() if k in TrainConfig.__dataclass_fields__})
    net = load_net(ck, tcfg, device)
    norm = {k: np.asarray(ck[k]) for k in ("mu_a", "sd_a", "mu_s", "sd_s")}
    cdir = cohorts_root(paths) / cohort
    regions = tuple(load_meta(cdir)["spec"]["regions"])
    fdir = target_features.features_dir(paths, cdir, level)
    cfg = target_features.feature_cfg(regions, paths, level)
    n_s2 = len(cfg.s2_columns)
    cols = ["region", "utm_x", "utm_y", "split", "tc", "tr", "tn", "smod_l1", *(["bidx"] if level == "footprint" else []),
            *AE_BANDS, *cfg.side_columns]

    # Seeded test-split sample, drawn over the pooled cohort (so regions keep their share).
    sizes = {r: len(pd.read_parquet(fdir / f"{r}.parquet", columns=["split"], filters=[("split", "==", "test")])) for r in regions}
    total = sum(sizes.values())
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(total, size=min(n_sample, total), replace=False))
    offs = np.cumsum([0, *sizes.values()])

    tok_masks = {k: torch.from_numpy(~_token_pixels(v)).to(device).float() for k, v in TOKEN_VARIANTS.items()}
    variants_z = list(TOKEN_VARIANTS) + (["footprint_mask_all_ones"] if level == "footprint" else [])
    Z = {k: [] for k in variants_z}
    SA, SS, META = [], [], []
    n_enc = 0
    progress(0, len(regions), 0, "encode")
    for i, r in enumerate(regions):
        sel = pick[(pick >= offs[i]) & (pick < offs[i + 1])] - offs[i]
        if len(sel) == 0:
            progress(i + 1, len(regions), n_enc, "encode")
            continue
        df = pd.read_parquet(fdir / f"{r}.parquet", columns=cols, filters=[("split", "==", "test")]).iloc[sel].reset_index(drop=True)
        pred = TilePredictor(df, cfg.side_columns, norm, paths.ae_rasters_dir, device, pad_px=tcfg.pad_px,
                             level=level, bid_dir=fdir if level == "footprint" else None)
        idx_all = torch.arange(len(df), device=device)
        with torch.no_grad():
            for b in range(0, len(df), tcfg.eval_batch_size):
                ii, x = pred.cache.gather(idx_all[b : b + tcfg.eval_batch_size], pred.d_r, pred.d_c, pred.d_b, pred.regs_np)
                for k in TOKEN_VARIANTS:
                    xv = x.clone()
                    xv[:, 64] = xv[:, 64] * tok_masks[k]
                    Z[k].append(net.encode_grid(xv).float().cpu())
                if level == "footprint":
                    xv = x.clone()
                    xv[:, 64] = 1.0
                    Z["footprint_mask_all_ones"].append(net.encode_grid(xv).float().cpu())
                SA.append(pred.sa[ii].cpu())
                SS.append(pred.ss[ii].cpu())
        META.append(df[["region", "tc", "tr", "tn", "smod_l1"]])
        n_enc += len(df)
        log(f"{r}: {len(df):,} tiles encoded ({time.time() - t0:.0f}s)")
        progress(i + 1, len(regions), n_enc, "encode")
        del pred
        torch.cuda.empty_cache()

    Z = {k: torch.cat(v).to(device) for k, v in Z.items()}
    sa, ss = torch.cat(SA).to(device), torch.cat(SS).to(device)
    meta = pd.concat(META, ignore_index=True)
    is_res = (meta["tc"] == "res").to_numpy()
    tr, tn = meta["tr"].to_numpy(), meta["tn"].to_numpy()

    def head(z, a, s):
        with torch.no_grad():
            o = torch.cat([net.head(torch.cat([z[j : j + 65536], a[j : j + 65536], s[j : j + 65536]], 1)).float()
                           for j in range(0, len(z), 65536)])
        return o[:, 0].cpu().numpy(), o[:, 1].cpu().numpy()

    def mean_rep(t, cols=None):
        out = t.clone()
        if cols is None:
            out[:] = t.mean(0, keepdim=True)
        else:
            out[:, cols] = t[:, cols].mean(0, keepdim=True)
        return out

    s2_cols, ring_cols = list(range(n_s2)), list(range(n_s2, ss.shape[1]))
    zf = Z["full"]
    cases = {
        "full_model": (zf, sa, ss),
        **{k: (Z[k], sa, ss) for k in variants_z if k != "full"},
        "vit_output_mean": (mean_rep(zf), sa, ss),
        "ae_centre_mean": (zf, mean_rep(sa), ss),
        "s2_mean": (zf, sa, mean_rep(ss, s2_cols)),
        "rings_mean": (zf, sa, mean_rep(ss, ring_cols)),
        "side_s2_and_rings_mean": (zf, sa, mean_rep(ss)),
        "vit_alone": (zf, mean_rep(sa), mean_rep(ss)),
    }
    rows, base = [], None
    for name, (z, a, s) in cases.items():
        pr, pn = head(z, a, s)
        if base is None:
            base = (pr, pn)
        m = scoring.metrics_from_sums(scoring.sums_2way(is_res, tr, tn, pr, pn))
        shift = float(0.5 * (np.abs(pr - base[0]).mean() + np.abs(pn - base[1]).mean()))
        row = {"model": model_name, "level": level, "cohort": cohort, "change": name, "n": int(m["n"]),
               "macro_f1": m["macro_f1"], "soft_mae": m["soft_mae"], "res_recall": m["res_recall"],
               "nres_recall": m["nres_recall"], "mean_abs_pred_shift": shift}
        for smod in ("urban", "semi_urban", "rural"):
            k = (meta["smod_l1"] == smod).to_numpy()
            ms = scoring.metrics_from_sums(scoring.sums_2way(is_res[k], tr[k], tn[k], pr[k], pn[k]))
            row[f"f1_{smod}"], row[f"mae_{smod}"] = ms["macro_f1"], ms["soft_mae"]
        rows.append(row)
    dst = Path(out_dir) / f"{model_name}__{cohort}.csv"
    pd.DataFrame(rows).to_csv(dst.with_suffix(".tmp.csv"), index=False)
    dst.with_suffix(".tmp.csv").replace(dst)  # the per-job checkpoint: a relaunch skips jobs whose CSV exists
    progress(len(regions), len(regions), n_enc, "done")
    log(f"done in {time.time() - t0:.0f}s")
    return {"model": model_name, "cohort": cohort, "n": len(meta), "sec": round(time.time() - t0, 1)}


def main() -> None:
    import sys

    sys.path.insert(0, str(ROOT / "src"))
    from concurrent.futures import FIRST_COMPLETED, wait

    from ae_landuse.config import PathsConfig
    from ae_landuse.eval.target_cohort import cohorts_root, load_meta
    from ae_landuse.run_context import RunContext

    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="us_tile_2way_tile_balance_v2,us_footprint_2way_tile_balance")
    ap.add_argument("--cohorts", default="target_IND_v1,target_AFRICA_v1")
    ap.add_argument("--n-sample", type=int, default=200_000)
    ap.add_argument("--gpus", type=int, default=4)
    ap.add_argument("--run-dir", type=Path, default=None)
    a = ap.parse_args()
    paths = PathsConfig().resolved()
    jobs = [(m, c) for m in a.models.split(",") for c in a.cohorts.split(",")]
    n_regions = {c: len(load_meta(cohorts_root(paths) / c)["spec"]["regions"]) for c in a.cohorts.split(",")}
    total = sum(n_regions[c] for _, c in jobs)
    ctx = RunContext(base_dir=ROOT / "outputs/clean_pipeline/vit_ablation_target", run_dir=a.run_dir,
                     launch_meta=vars(a) | {"jobs": jobs, "units": "region x (model, cohort)"})
    out = ctx.run_dir
    with ctx:
        todo = [j for j in jobs if not (out / f"{j[0]}__{j[1]}.csv").exists()]
        for m, c in jobs:
            ctx.update_manifest(f"{m}__{c}", {"status": "cached" if (m, c) not in todo else "pending", "gpu": ""})
        ctx.log(f"{len(jobs)} jobs ({len(todo)} to run), {total} region units, n_sample={a.n_sample}", stage="ablation")

        def refresh(stage="encode"):
            done, per = 0, {}
            for m, c in jobs:
                pp = out / f"{m}__{c}.progress.json"
                if (out / f"{m}__{c}.csv").exists():
                    d = n_regions[c]
                elif pp.exists():
                    d = json.loads(pp.read_text())["regions_done"]
                else:
                    d = 0
                done += d
                per[f"{m}__{c}"] = f"{d}/{n_regions[c]}"
            ctx.update_progress(stage=stage, completed=done, total=total, extra={"jobs": per})

        refresh()
        with ProcessPoolExecutor(max_workers=min(a.gpus, len(todo) or 1), mp_context=mp.get_context("spawn")) as pool:
            futs = {}
            for i, (m, c) in enumerate(todo):
                futs[pool.submit(run_job, m, c, a.n_sample, f"cuda:{i % a.gpus}", str(out))] = (m, c)
                ctx.update_manifest(f"{m}__{c}", {"status": "running", "gpu": f"cuda:{i % a.gpus}"})
            pending = set(futs)
            while pending:
                finished, pending = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
                for f in finished:
                    m, c = futs[f]
                    try:
                        res = f.result()
                        ctx.update_manifest(f"{m}__{c}", {"status": "done", "gpu": "", **res})
                        ctx.log(f"{m} on {c}: done {res}", stage="ablation")
                    except Exception as exc:
                        ctx.record_failure(f"{m}__{c}", exc, stage="ablation")
                        ctx.update_manifest(f"{m}__{c}", {"status": "failed", "gpu": ""})
                        raise
                refresh()
        res = pd.concat([pd.read_csv(out / f"{m}__{c}.csv") for m, c in jobs], ignore_index=True)
        res.to_csv(out / "results.csv", index=False)
        refresh("done")
        ctx.mark_done({"results": str(out / "results.csv"), "n_sample": a.n_sample, "jobs": [f"{m}__{c}" for m, c in jobs],
                       "table": res[["model", "cohort", "change", "macro_f1", "soft_mae", "mean_abs_pred_shift"]]
                       .round(4).to_dict(orient="records")})
        print(res[["model", "cohort", "change", "macro_f1", "soft_mae", "mean_abs_pred_shift"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
