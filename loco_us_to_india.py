"""Zero-shot USA -> India LOCO (2-way, tile_balance, Tile ViT + Tile-S2 + Rings) with GHSL SMOD breakdown."""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn as nn
from tqdm.auto import tqdm

from ae_landuse.config import AE_BANDS, PathsConfig, PipelineConfig, TrainConfig, US_REGIONS
from ae_landuse.ghsl import GHSLPipeline, SMODTagger
from ae_landuse.preprocessing import PreprocessingPipeline
from ae_landuse.run_context import RunContext
from ae_landuse.training.dataset import RasterPatchCache
from ae_landuse.training.metrics import Evaluator
from ae_landuse.training.model import FootprintViTFusion

INDIA_REGIONS = (
    "IND_AHMEDABAD",
    "IND_BENGALURU",
    "IND_CHENNAI",
    "IND_DELHI",
    "IND_HYDERABAD",
    "IND_JAIPUR",
    "IND_KOLKATA",
    "IND_LUCKNOW",
    "IND_MUMBAI",
    "IND_PUNE",
)


def _preprocess_india(ind_prep_dir: Path | None) -> Path:
    """Run PreprocessingPipeline (tile/2way/tile_balance) on all 10 India cities in parallel."""
    ind_base = Path("outputs/week21_india_ae_s2/latest/checkpoints").resolve()
    paths = PathsConfig(
        overture_dir=ind_base / "overture",
        ae_rasters_dir=ind_base / "aef",
        s2_mosaics_dir=ind_base / "s2",
        ghsl_built_s_dir=Path("data/ghsl/built_s_tiles").resolve(),
        ghsl_nres_dir=Path("data/ghsl/built_s_nres_tiles").resolve(),
        outputs_dir=Path("outputs/clean_pipeline").resolve(),
    ).resolved()
    cfg = PipelineConfig(
        level="tile",
        task="2way",
        balance_strategy="tile_balance",
        regions=INDIA_REGIONS,
        use_rings=True,
        paths=paths,
    )
    pipe = PreprocessingPipeline(cfg, run_dir=ind_prep_dir)
    return pipe.run(force=False, workers=4)


def _train_us_full(
    us_prep_dir: Path,
    us_cfg: PipelineConfig,
    tcfg: TrainConfig,
    ckpt_path: Path,
    device_str: str = "cuda:0",
) -> dict[str, Any]:
    """Train FootprintViTFusion (tile/2way/tile_balance) on ALL 10 US cities."""
    device = torch.device(device_str)
    cols = ["region", "utm_x", "utm_y", "bidx", "tc", "tr", "tn", "bal", *AE_BANDS, *us_cfg.side_columns]
    ckpt_dir = us_prep_dir / "checkpoints"
    parts = [
        pd.read_parquet(
            ckpt_dir / f"{reg}.parquet",
            columns=cols,
            filters=[("bal", "==", True), ("tc", "in", ["res", "nres"])],
        )
        for reg in us_cfg.regions
    ]
    df = pd.concat(parts, ignore_index=True).drop(columns=["bal"])
    print(f"[US train] Loaded {len(df):,} balanced US 2-way tiles on {device_str}", flush=True)

    cache = RasterPatchCache(
        regions=us_cfg.regions,
        ae_rasters_dir=us_cfg.paths.ae_rasters_dir,
        level="tile",
        device=device,
        bid_dir=None,
        pad_px=tcfg.pad_px,
    )
    d_r, d_c, d_b, regs_np = cache.build_geo_index(df)
    side_ae = df[list(AE_BANDS)].to_numpy(np.float32)
    side_extra = np.nan_to_num(df[list(us_cfg.side_columns)].to_numpy(np.float32))
    targets = df[["tr", "tn"]].to_numpy(np.float32)

    mu_a, sd_a = side_ae.mean(0), side_ae.std(0) + 1e-6
    mu_s, sd_s = side_extra.mean(0), side_extra.std(0) + 1e-6
    sa = torch.from_numpy((side_ae - mu_a) / sd_a).to(device)
    ss = torch.from_numpy((side_extra - mu_s) / sd_s).to(device)
    y_t = torch.from_numpy(targets).to(device)

    torch.manual_seed(tcfg.seed)
    np.random.seed(tcfg.seed)
    net = FootprintViTFusion(
        side_dim=side_extra.shape[1],
        emb_dim=tcfg.emb_dim,
        patch_size=tcfg.patch_size,
        depth=tcfg.depth,
        heads=tcfg.heads,
        dropout=tcfg.dropout,
    ).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=tcfg.lr, weight_decay=tcfg.weight_decay)
    loss_fn = nn.MSELoss()

    n = len(df)
    all_idx = torch.arange(n, device=device)
    gen = torch.Generator(device="cpu").manual_seed(tcfg.seed)
    history = []

    for ep in range(tcfg.epochs):
        net.train()
        perm = all_idx[torch.randperm(n, generator=gen).to(device)]
        tot_loss, nb, t_ep = 0.0, 0, time.time()
        bar = tqdm(range(0, n, tcfg.batch_size), desc=f"US train ep {ep + 1}/{tcfg.epochs}", unit="batch", dynamic_ncols=True)
        for b in bar:
            ii, x = cache.gather(perm[b : b + tcfg.batch_size], d_r, d_c, d_b, regs_np)
            opt.zero_grad(set_to_none=True)
            pred = net(x, sa[ii], ss[ii])
            loss = loss_fn(pred, y_t[ii])
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss in US train epoch {ep + 1}: {loss.item()}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss.item())
            nb += 1
            if nb % 200 == 0:
                bar.set_postfix(mse=f"{tot_loss / nb:.5f}")
        ep_mse = tot_loss / max(nb, 1)
        ep_s = round(time.time() - t_ep, 1)
        history.append({"epoch": ep + 1, "train_mse": ep_mse, "seconds": ep_s})
        print(f"[US train] epoch {ep + 1}/{tcfg.epochs}: mse={ep_mse:.5f} ({ep_s}s)", flush=True)

    payload = {
        "model": {k: v.cpu() for k, v in net.state_dict().items()},
        "mu_a": mu_a,
        "sd_a": sd_a,
        "mu_s": mu_s,
        "sd_s": sd_s,
        "side_dim": int(side_extra.shape[1]),
        "level": "tile",
        "task": "2way",
        "balance_strategy": "tile_balance",
        "use_rings": True,
        "train_n": n,
        "history": history,
    }
    tmp = ckpt_path.with_suffix(".tmp.pt")
    torch.save(payload, tmp)
    tmp.replace(ckpt_path)
    return {"train_n": n, "history": history, "ckpt": str(ckpt_path)}


def _eval_india_zero_shot(
    ind_prep_dir: Path,
    ckpt_path: Path,
    tcfg: TrainConfig,
    device_str: str = "cuda:0",
) -> pd.DataFrame:
    """Evaluate US-trained model zero-shot on all 10 India cities + tag GHSL SMOD."""
    device = torch.device(device_str)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ind_base = Path("outputs/week21_india_ae_s2/latest/checkpoints").resolve()
    ind_cfg = PipelineConfig(
        level="tile",
        task="2way",
        balance_strategy="tile_balance",
        regions=INDIA_REGIONS,
        use_rings=True,
    )
    cols = ["region", "utm_x", "utm_y", "bidx", "tc", "tr", "tn", "bal", *AE_BANDS, *ind_cfg.side_columns]
    parts = [
        pd.read_parquet(
            ind_prep_dir / "checkpoints" / f"{reg}.parquet",
            columns=cols,
            filters=[("bal", "==", True), ("tc", "in", ["res", "nres"])],
        )
        for reg in INDIA_REGIONS
    ]
    df = pd.concat(parts, ignore_index=True).drop(columns=["bal"])
    print(f"[India eval] Loaded {len(df):,} balanced India 2-way tiles", flush=True)

    cache = RasterPatchCache(
        regions=INDIA_REGIONS,
        ae_rasters_dir=ind_base / "aef",
        level="tile",
        device=device,
        bid_dir=None,
        pad_px=tcfg.pad_px,
    )
    d_r, d_c, d_b, regs_np = cache.build_geo_index(df)
    side_ae = df[list(AE_BANDS)].to_numpy(np.float32)
    side_extra = np.nan_to_num(df[list(ind_cfg.side_columns)].to_numpy(np.float32))
    sa = torch.from_numpy((side_ae - ckpt["mu_a"]) / ckpt["sd_a"]).to(device)
    ss = torch.from_numpy((side_extra - ckpt["mu_s"]) / ckpt["sd_s"]).to(device)

    net = FootprintViTFusion(
        side_dim=ckpt["side_dim"],
        emb_dim=tcfg.emb_dim,
        patch_size=tcfg.patch_size,
        depth=tcfg.depth,
        heads=tcfg.heads,
        dropout=tcfg.dropout,
    ).to(device)
    net.load_state_dict({k: v.to(device) for k, v in ckpt["model"].items()})
    net.eval()

    n = len(df)
    idx_all = torch.arange(n, device=device)
    pr = np.zeros(n, dtype=np.float32)
    pn = np.zeros(n, dtype=np.float32)
    with torch.no_grad():
        for b in tqdm(range(0, n, tcfg.eval_batch_size), desc="India zero-shot eval", unit="batch", dynamic_ncols=True):
            ii, x = cache.gather(idx_all[b : b + tcfg.eval_batch_size], d_r, d_c, d_b, regs_np)
            out = net(x, sa[ii], ss[ii]).cpu().numpy()
            ii_np = ii.cpu().numpy()
            pr[ii_np] = out[:, 0]
            pn[ii_np] = out[:, 1]

    preds = df[["region", "utm_x", "utm_y", "tc", "tr", "tn"]].copy()
    preds["pr"] = pr
    preds["pn"] = pn

    # Tag every India tile with GHSL SMOD (urban / semi_urban / rural)
    tagger = SMODTagger()
    smod_code = np.zeros(n, dtype=np.int16)
    smod_l1 = np.empty(n, dtype=object)
    smod_l2 = np.empty(n, dtype=object)
    for reg in INDIA_REGIONS:
        m = (preds["region"] == reg).to_numpy()
        with rasterio.open(ind_base / "aef" / f"{reg}.tif") as src:
            crs = str(src.crs)
        c, l1, l2 = tagger.tag_points(preds.loc[m, "utm_x"].to_numpy(), preds.loc[m, "utm_y"].to_numpy(), src_crs=crs)
        smod_code[m] = c
        smod_l1[m] = l1
        smod_l2[m] = l2
    preds["smod_code"] = smod_code
    preds["smod_l1"] = smod_l1
    preds["smod_l2"] = smod_l2
    return preds


def _plot_smod(smod_df: pd.DataFrame, out_png: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    x = np.arange(len(smod_df))
    w = 0.36
    labels = [f"{r['smod_l1']}\n(n={int(r['n']):,})" for _, r in smod_df.iterrows()]

    axes[0].bar(x - w / 2, smod_df["macro_f1_vit"], w, label="US→India ViT (tile_balance)", color="#1f77b4")
    axes[0].bar(x + w / 2, smod_df["macro_f1_ghsl"], w, label="GHSL 2-way", color="#ff7f0e")
    axes[0].set_xticks(x, labels)
    axes[0].set_ylim(0, 1.0)
    axes[0].set_ylabel("Macro-F1 (higher is better)")
    axes[0].set_title("US→India Zero-Shot Macro-F1 by SMOD")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend()

    axes[1].bar(x - w / 2, smod_df["mae_mean_vit"], w, label="US→India ViT (tile_balance)", color="#1f77b4")
    axes[1].bar(x + w / 2, smod_df["mae_mean_ghsl"], w, label="GHSL 2-way", color="#ff7f0e")
    axes[1].set_xticks(x, labels)
    axes[1].set_ylabel("Share MAE (lower is better)")
    axes[1].set_title("US→India Zero-Shot Share MAE by SMOD")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse-ckpt", type=Path, default=None, help="Reuse an already-trained US full model checkpoint")
    args = ap.parse_args()

    us_prep_dir = Path("outputs/clean_pipeline/preprocess_tile_3way_tile_balance/latest").resolve()
    us_cfg = PipelineConfig(
        level="tile",
        task="2way",
        balance_strategy="tile_balance",
        regions=tuple(sorted(US_REGIONS)),
        use_rings=True,
        paths=PathsConfig().resolved(),
    )
    tcfg = TrainConfig(epochs=3, batch_size=256)

    ctx = RunContext(
        base_dir=Path("outputs/clean_pipeline/loco_us_to_india_tile_2way_tile_balance").resolve(),
        launch_meta={"direction": "USA->IND", "level": "tile", "task": "2way", "balance_strategy": "tile_balance"},
    )
    with ctx:
        ckpt_path = args.reuse_ckpt.resolve() if args.reuse_ckpt else (ctx.run_dir / "us_full_model.pt")
        if args.reuse_ckpt and ckpt_path.exists():
            ctx.log(f"Reusing trained US model checkpoint -> {ckpt_path}", stage="loco")
            train_info = {"train_n": int(torch.load(ckpt_path, map_location="cpu", weights_only=False)["train_n"])}
            ind_prep_dir = _preprocess_india(None)
        else:
            ctx.log("Launching parallel Stage 1: India tile_balance preprocessing (4 CPUs) + US full ViT training (cuda:0)", stage="loco")
            with ThreadPoolExecutor(max_workers=1) as pool:
                ind_fut = pool.submit(_preprocess_india, None)
                train_info = _train_us_full(us_prep_dir, us_cfg, tcfg, ckpt_path, device_str="cuda:0")
                ctx.log(f"US full training done ({train_info['train_n']:,} tiles). Waiting for India preprocessing...", stage="loco")
                ind_prep_dir = ind_fut.result()
        ctx.log(f"India preprocessing complete -> {ind_prep_dir}", stage="loco")

        # Stage 2: Zero-shot India ViT evaluation + SMOD tagging
        preds = _eval_india_zero_shot(ind_prep_dir, ckpt_path, tcfg, device_str="cuda:0")
        preds_path = ctx.run_dir / "india_oof_preds.parquet"
        preds.to_parquet(preds_path, index=False)

        # Stage 3: GHSL 2-way baseline on the exact same India tiles
        ind_base = Path("outputs/week21_india_ae_s2/latest/checkpoints").resolve()
        ind_paths = PathsConfig(
            overture_dir=ind_base / "overture",
            ae_rasters_dir=ind_base / "aef",
            s2_mosaics_dir=ind_base / "s2",
            ghsl_built_s_dir=Path("data/ghsl/built_s_tiles").resolve(),
            ghsl_nres_dir=Path("data/ghsl/built_s_nres_tiles").resolve(),
            outputs_dir=Path("outputs/clean_pipeline").resolve(),
        ).resolved()
        ind_ghsl_cfg = PipelineConfig(level="tile", task="2way", balance_strategy="tile_balance", regions=INDIA_REGIONS, paths=ind_paths)
        ghsl_dir = GHSLPipeline(ind_ghsl_cfg).evaluate_preprocessed(ind_prep_dir)
        ghsl_preds = pd.read_parquet(ghsl_dir / "preds.parquet")
        # Attach SMOD to GHSL preds via exact merge on (region, utm_x, utm_y)
        ghsl_preds = ghsl_preds.merge(
            preds[["region", "utm_x", "utm_y", "smod_code", "smod_l1", "smod_l2"]],
            on=["region", "utm_x", "utm_y"],
            how="left",
        )

        # Stage 4: Score overall, per-city, and per-SMOD (urban / semi_urban / rural)
        ev = Evaluator(task="2way")
        vit_overall, vit_by_city = ev.score_frame(preds)
        ghsl_overall, ghsl_by_city = ev.score_frame(ghsl_preds)

        city_cmp = vit_by_city[["region", "n", "acc", "macro_f1", "mae_mean"]].merge(
            ghsl_by_city[["region", "acc", "macro_f1", "mae_mean"]],
            on="region",
            suffixes=("_vit", "_ghsl"),
        )
        city_cmp.to_csv(ctx.run_dir / "india_by_city.csv", index=False)

        smod_rows = []
        for grp in ["urban", "semi_urban", "rural"]:
            sv = preds[preds["smod_l1"] == grp]
            sg = ghsl_preds[ghsl_preds["smod_l1"] == grp]
            if len(sv) == 0:
                continue
            mv = ev.score_arrays(sv["tc"].to_numpy(), sv["tr"].to_numpy(), sv["tn"].to_numpy(), sv["pr"].to_numpy(), sv["pn"].to_numpy())
            mg = ev.score_arrays(sg["tc"].to_numpy(), sg["tr"].to_numpy(), sg["tn"].to_numpy(), sg["pr"].to_numpy(), sg["pn"].to_numpy())
            smod_rows.append({
                "smod_l1": grp,
                "n": mv["n"],
                "pct_of_india": round(100.0 * mv["n"] / len(preds), 1),
                "acc_vit": mv["acc"],
                "macro_f1_vit": mv["macro_f1"],
                "mae_mean_vit": mv["mae_mean"],
                "res_recall_vit": mv["res_recall"],
                "nres_recall_vit": mv["nres_recall"],
                "acc_ghsl": mg["acc"],
                "macro_f1_ghsl": mg["macro_f1"],
                "mae_mean_ghsl": mg["mae_mean"],
            })
        smod_df = pd.DataFrame(smod_rows)
        smod_df.to_csv(ctx.run_dir / "india_by_smod.csv", index=False)
        plot_path = ctx.run_dir / "us_to_india_smod_comparison.png"
        _plot_smod(smod_df, plot_path)

        ctx.mark_done({
            "direction": "USA->IND",
            "us_train_n": train_info["train_n"],
            "india_eval_n": len(preds),
            "india_prep_dir": str(ind_prep_dir),
            "ghsl_run_dir": str(ghsl_dir),
            "vit_overall": vit_overall,
            "ghsl_overall": ghsl_overall,
            "by_smod": smod_rows,
            "plot": str(plot_path),
        })
        print("\n=== OVERALL ZERO-SHOT US -> INDIA (tile_balance, 2-way) ===", flush=True)
        print(f"ViT : acc={vit_overall['acc']:.4f} F1={vit_overall['macro_f1']:.4f} MAE={vit_overall['mae_mean']:.4f} (n={vit_overall['n']:,})")
        print(f"GHSL: acc={ghsl_overall['acc']:.4f} F1={ghsl_overall['macro_f1']:.4f} MAE={ghsl_overall['mae_mean']:.4f} (n={ghsl_overall['n']:,})")
        print("\n=== GROUPED BY GHSL SMOD (urban / semi_urban / rural) ===", flush=True)
        print(smod_df.to_string(index=False))
        print("\n=== BY CITY ===", flush=True)
        print(city_cmp.to_string(index=False))


if __name__ == "__main__":
    main()
