"""Multi-GPU LORO ViT + S2 trainer (supports 2-way/3-way and footprint/tile, zero XGB)."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from ae_landuse.config import AE_BANDS, PipelineConfig, TrainConfig
from ae_landuse.run_context import RunContext, atomic_write_json
from ae_landuse.training.dataset import RasterPatchCache
from ae_landuse.training.metrics import Evaluator
from ae_landuse.training.model import FootprintViTFusion


def _run_worker_shard(
    config: PipelineConfig,
    train_cfg: TrainConfig,
    preprocess_dir: Path,
    run_dir: Path,
    device_str: str,
    fold_indices: list[int],
    worker_tag: str,
) -> None:
    trainer = ViTTrainer(config=config, train_cfg=train_cfg, preprocess_dir=preprocess_dir, run_dir=run_dir, tag=worker_tag)
    trainer.run_folds(fold_indices=fold_indices, device_str=device_str)


class ViTTrainer:
    """Leave-One-Region-Out trainer for FootprintViTFusion with automatic multi-GPU fold sharding."""

    def __init__(
        self,
        config: PipelineConfig,
        train_cfg: TrainConfig,
        preprocess_dir: Path,
        run_dir: Path | None = None,
        tag: str = "",
    ) -> None:
        self.config = config
        self.train_cfg = train_cfg
        self.paths = config.paths.resolved()
        self.preprocess_dir = Path(preprocess_dir)
        self.evaluator = Evaluator(task=config.task)
        base_out = self.paths.outputs_dir / f"vit_{config.level}_{config.task}"
        self.ctx = RunContext(base_dir=base_out, run_dir=run_dir, tag=tag)
        self.folds_dir = self.ctx.run_dir / "folds"
        self.folds_dir.mkdir(parents=True, exist_ok=True)

    def _load_dataset(self) -> pd.DataFrame:
        ckpt_dir = self.preprocess_dir / "checkpoints"
        cols = ["region", "utm_x", "utm_y", "bidx", "tc", "tr", "tn", *AE_BANDS, *self.config.side_columns]
        parts = [pd.read_parquet(ckpt_dir / f"{reg}.parquet", columns=cols) for reg in self.config.regions]
        return pd.concat(parts, ignore_index=True)

    def run_folds(self, fold_indices: list[int], device_str: str) -> None:
        device = torch.device(device_str)
        df = self._load_dataset()
        cache = RasterPatchCache(
            regions=self.config.regions,
            ae_rasters_dir=self.paths.ae_rasters_dir,
            level=self.config.level,
            device=device,
            bid_dir=self.preprocess_dir / "checkpoints" if self.config.level == "footprint" else None,
            pad_px=self.train_cfg.pad_px,
        )
        d_r, d_c, d_b, regs_np = cache.build_geo_index(df)

        side_ae = df[list(AE_BANDS)].to_numpy(np.float32)
        side_extra = np.nan_to_num(df[list(self.config.side_columns)].to_numpy(np.float32))
        targets = df[["tr", "tn"]].to_numpy(np.float32)

        for done_i, fold_idx in enumerate(fold_indices, start=1):
            region = self.config.regions[fold_idx]
            fd = self.folds_dir / f"{fold_idx:02d}_{region}"
            fd.mkdir(parents=True, exist_ok=True)
            if (fd / "DONE").exists():
                self.ctx.log(f"fold {fold_idx:02d} {region}: reusing checkpoint", stage="train")
                continue

            t0 = time.time()
            te = regs_np == region
            tr = ~te

            torch.manual_seed(self.train_cfg.seed)
            np.random.seed(self.train_cfg.seed)

            mu_a, sd_a = side_ae[tr].mean(0), side_ae[tr].std(0) + 1e-6
            mu_s, sd_s = side_extra[tr].mean(0), side_extra[tr].std(0) + 1e-6
            sa = torch.from_numpy((side_ae - mu_a) / sd_a).to(device)
            ss = torch.from_numpy((side_extra - mu_s) / sd_s).to(device)
            y_t = torch.from_numpy(targets).to(device)

            net = FootprintViTFusion(
                side_dim=side_extra.shape[1],
                emb_dim=self.train_cfg.emb_dim,
                patch_size=self.train_cfg.patch_size,
                depth=self.train_cfg.depth,
                heads=self.train_cfg.heads,
                dropout=self.train_cfg.dropout,
            ).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=self.train_cfg.lr, weight_decay=self.train_cfg.weight_decay)
            loss_fn = nn.MSELoss()

            tr_idx = torch.from_numpy(np.nonzero(tr)[0]).to(device)
            te_idx = torch.from_numpy(np.nonzero(te)[0]).to(device)
            gen = torch.Generator(device="cpu").manual_seed(self.train_cfg.seed)

            history = []
            for ep in range(self.train_cfg.epochs):
                net.train()
                perm = tr_idx[torch.randperm(len(tr_idx), generator=gen).to(device)]
                tot_loss, n_batches, t_ep = 0.0, 0, time.time()
                for b in range(0, len(perm), self.train_cfg.batch_size):
                    ii, x = cache.gather(perm[b : b + self.train_cfg.batch_size], d_r, d_c, d_b, regs_np)
                    opt.zero_grad(set_to_none=True)
                    pred = net(x, sa[ii], ss[ii])
                    loss = loss_fn(pred, y_t[ii])
                    loss.backward()
                    opt.step()
                    tot_loss += float(loss)
                    n_batches += 1
                ep_mse = tot_loss / max(n_batches, 1)
                history.append({"epoch": ep + 1, "train_mse": ep_mse, "seconds": round(time.time() - t_ep, 1)})
                self.ctx.log(f"{region} epoch {ep + 1}/{self.train_cfg.epochs}: mse={ep_mse:.5f}", stage="train")

            net.eval()
            out_i, out_p = [], []
            with torch.no_grad():
                for b in range(0, len(te_idx), self.train_cfg.eval_batch_size):
                    ii, x = cache.gather(te_idx[b : b + self.train_cfg.eval_batch_size], d_r, d_c, d_b, regs_np)
                    out_i.append(ii)
                    out_p.append(net(x, sa[ii], ss[ii]))

            all_i = torch.cat(out_i)
            all_p = torch.cat(out_p)[torch.argsort(all_i)].float().cpu().numpy()
            preds = df.loc[te, ["region", "utm_x", "utm_y", "bidx", "tc", "tr", "tn"]].copy()
            preds["pr"] = np.clip(all_p[:, 0], 0.0, 1.0)
            preds["pn"] = np.clip(all_p[:, 1], 0.0, 1.0)
            preds["pred"] = self.evaluator.predict_class(preds["pr"].to_numpy(), preds["pn"].to_numpy())

            tmp = fd / "preds.tmp.parquet"
            preds.to_parquet(tmp, index=False)
            tmp.replace(fd / "preds.parquet")
            torch.save(
                {
                    "model": net.state_dict(),
                    "level": self.config.level,
                    "task": self.config.task,
                    "side_dim": side_extra.shape[1],
                    "held_out_region": region,
                },
                fd / "last.pt",
            )
            fold_pooled, _ = self.evaluator.score_frame(preds)
            fold_pooled["seconds"] = round(time.time() - t0, 1)
            fold_pooled["history"] = history
            atomic_write_json(fd / "metrics.json", fold_pooled)
            (fd / "DONE").write_text(str(fold_pooled["seconds"]))

            self.ctx.log(
                f"{region}: acc={fold_pooled['acc']:.3f} F1={fold_pooled['macro_f1']:.3f} MAE={fold_pooled['mae_mean']:.4f} ({fold_pooled['seconds']}s)",
                stage="train",
            )
            self.ctx.update_progress(stage="train", completed=done_i, total=len(fold_indices), extra={"region": region})

    def aggregate(self) -> tuple[dict[str, Any], pd.DataFrame]:
        parts = []
        for idx, region in enumerate(self.config.regions):
            p = self.folds_dir / f"{idx:02d}_{region}" / "preds.parquet"
            if not p.exists():
                raise FileNotFoundError(f"Missing fold predictions: {p}")
            parts.append(pd.read_parquet(p))
        oof = pd.concat(parts, ignore_index=True)
        pooled, per_city = self.evaluator.score_frame(oof)
        oof.to_parquet(self.ctx.run_dir / "oof_preds.parquet", index=False)
        per_city.to_csv(self.ctx.run_dir / "per_city.csv", index=False)
        self.ctx.mark_done(
            {
                "level": self.config.level,
                "task": self.config.task,
                "use_rings": self.config.use_rings,
                "pooled": pooled,
                "per_city": per_city.to_dict(orient="records"),
            }
        )
        return pooled, per_city

    def train_all(self, devices: list[str] | None = None) -> tuple[dict[str, Any], pd.DataFrame]:
        """Run all LORO folds across all visible GPUs in parallel, then aggregate."""
        if devices is None:
            n_gpus = torch.cuda.device_count()
            devices = [f"cuda:{i}" for i in range(n_gpus)] if n_gpus > 0 else ["cpu"]

        all_folds = list(range(len(self.config.regions)))
        self.ctx.log(
            f"Starting LORO ({len(all_folds)} folds) on {len(devices)} device(s): {devices}",
            stage="train",
        )
        if len(devices) == 1:
            self.run_folds(all_folds, device_str=devices[0])
        else:
            shards = [all_folds[i :: len(devices)] for i in range(len(devices))]
            mp_ctx = mp.get_context("spawn")
            with ProcessPoolExecutor(max_workers=len(devices), mp_context=mp_ctx) as pool:
                futures = [
                    pool.submit(
                        _run_worker_shard,
                        self.config,
                        self.train_cfg,
                        self.preprocess_dir,
                        self.ctx.run_dir,
                        dev,
                        shard,
                        f"gpu{i}",
                    )
                    for i, (dev, shard) in enumerate(zip(devices, shards))
                    if shard
                ]
                for fut in futures:
                    fut.result()

        return self.aggregate()
