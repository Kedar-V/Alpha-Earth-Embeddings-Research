"""Multi-GPU LORO ViT + S2 trainer with tqdm progress bars, atomic best/last checkpoints, mid-fold resume, and /submit-job observability."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm.auto import tqdm

from ae_landuse.config import AE_BANDS, PipelineConfig, TrainConfig
from ae_landuse.run_context import RunContext, atomic_write_json, utc_now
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
    trainer = ViTTrainer(
        config=config,
        train_cfg=train_cfg,
        preprocess_dir=preprocess_dir,
        run_dir=run_dir,
        tag=worker_tag,
    )
    trainer.run_folds(fold_indices=fold_indices, device_str=device_str)


def _atomic_torch_save(obj: dict[str, Any], path: Path) -> None:
    tmp = Path(f"{path}.{os.getpid()}.tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


class ViTTrainer:
    """Leave-One-Region-Out trainer for FootprintViTFusion with multi-GPU sharding and full /submit-job observability."""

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
        self.ctx = RunContext(
            base_dir=base_out,
            run_dir=run_dir,
            tag=tag,
            launch_meta={
                "level": config.level,
                "task": config.task,
                "use_rings": config.use_rings,
                "epochs": train_cfg.epochs,
                "batch_size": train_cfg.batch_size,
                "preprocess_dir": str(self.preprocess_dir),
            },
        )
        self.folds_dir = self.ctx.run_dir / "folds"
        self.folds_dir.mkdir(parents=True, exist_ok=True)

    def _load_dataset(self) -> pd.DataFrame:
        ckpt_dir = self.preprocess_dir / "checkpoints"
        cols = ["region", "utm_x", "utm_y", "bidx", "tc", "tr", "tn", "bal", *AE_BANDS, *self.config.side_columns]
        filters = [("bal", "==", True)]
        if self.config.task == "2way":
            filters.append(("tc", "in", ["res", "nres"]))
        parts = [
            pd.read_parquet(ckpt_dir / f"{reg}.parquet", columns=cols, filters=filters)
            for reg in self.config.regions
        ]
        return pd.concat(parts, ignore_index=True).drop(columns=["bal"])

    def run_folds(self, fold_indices: list[int], device_str: str) -> None:
        device = torch.device(device_str)
        with self.ctx:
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

            fold_bar = tqdm(
                enumerate(fold_indices, start=1),
                total=len(fold_indices),
                desc=f"LORO folds ({device_str})",
                unit="fold",
                dynamic_ncols=True,
            )
            self.ctx.update_progress(stage="train", completed=0, total=len(fold_indices), extra={"device": device_str})

            for done_i, fold_idx in fold_bar:
                region = self.config.regions[fold_idx]
                fold_bar.set_postfix_str(region)
                fd = self.folds_dir / f"{fold_idx:02d}_{region}"
                fd.mkdir(parents=True, exist_ok=True)
                if (fd / "DONE").exists():
                    self.ctx.log(f"fold {fold_idx:02d} {region}: reusing completed fold", stage="train")
                    self.ctx.update_progress(stage="train", completed=done_i, total=len(fold_indices), extra={"region": region})
                    continue

                t0 = time.time()
                try:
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

                    # Mid-fold safe resume if compatible last.pt exists
                    start_epoch = 0
                    best_mse = float("inf")
                    history: list[dict[str, Any]] = []
                    last_pt = fd / "last.pt"
                    if last_pt.exists():
                        ckpt = torch.load(last_pt, map_location=device)
                        if ckpt.get("side_dim") == side_extra.shape[1] and ckpt.get("level") == self.config.level:
                            net.load_state_dict(ckpt["model"])
                            if "optimizer" in ckpt:
                                opt.load_state_dict(ckpt["optimizer"])
                            start_epoch = int(ckpt.get("epoch", 0))
                            best_mse = float(ckpt.get("best_mse", float("inf")))
                            history = list(ckpt.get("history", []))
                            self.ctx.log(f"{region}: resumed from epoch {start_epoch}/{self.train_cfg.epochs}", stage="train")

                    tr_idx = torch.from_numpy(np.nonzero(tr)[0]).to(device)
                    te_idx = torch.from_numpy(np.nonzero(te)[0]).to(device)
                    gen = torch.Generator(device="cpu").manual_seed(self.train_cfg.seed)

                    for ep in range(start_epoch, self.train_cfg.epochs):
                        net.train()
                        perm = tr_idx[torch.randperm(len(tr_idx), generator=gen).to(device)]
                        tot_loss, n_batches, t_ep = 0.0, 0, time.time()
                        batch_starts = range(0, len(perm), self.train_cfg.batch_size)
                        batch_bar = tqdm(
                            batch_starts,
                            desc=f"  {region} ep {ep + 1}/{self.train_cfg.epochs}",
                            unit="batch",
                            leave=False,
                            dynamic_ncols=True,
                        )
                        for b in batch_bar:
                            ii, x = cache.gather(perm[b : b + self.train_cfg.batch_size], d_r, d_c, d_b, regs_np)
                            opt.zero_grad(set_to_none=True)
                            pred = net(x, sa[ii], ss[ii])
                            loss = loss_fn(pred, y_t[ii])
                            if not torch.isfinite(loss):
                                raise RuntimeError(f"{region} epoch {ep + 1}: non-finite loss ({loss.item()})")
                            loss.backward()
                            opt.step()
                            tot_loss += float(loss)
                            n_batches += 1
                            if n_batches % 200 == 0:
                                batch_bar.set_postfix(mse=f"{tot_loss / n_batches:.5f}")
                        batch_bar.close()

                        ep_mse = tot_loss / max(n_batches, 1)
                        ep_rec = {
                            "epoch": ep + 1,
                            "train_mse": round(ep_mse, 6),
                            "seconds": round(time.time() - t_ep, 1),
                            "at": utc_now(),
                        }
                        history.append(ep_rec)
                        atomic_write_json(fd / "history.json", {"history": history})

                        state = {
                            "model": net.state_dict(),
                            "optimizer": opt.state_dict(),
                            "epoch": ep + 1,
                            "best_mse": min(best_mse, ep_mse),
                            "history": history,
                            "level": self.config.level,
                            "task": self.config.task,
                            "side_dim": side_extra.shape[1],
                            "held_out_region": region,
                            "seed": self.train_cfg.seed,
                        }
                        _atomic_torch_save(state, last_pt)
                        if ep_mse < best_mse:
                            best_mse = ep_mse
                            _atomic_torch_save(state, fd / "best.pt")

                        self.ctx.log(
                            f"{region} epoch {ep + 1}/{self.train_cfg.epochs}: mse={ep_mse:.5f} ({ep_rec['seconds']}s)",
                            stage="train",
                        )

                    net.eval()
                    out_i, out_p = [], []
                    with torch.no_grad():
                        for b in range(0, len(te_idx), self.train_cfg.eval_batch_size):
                            ii, x = cache.gather(te_idx[b : b + self.train_cfg.eval_batch_size], d_r, d_c, d_b, regs_np)
                            out_i.append(ii)
                            out_p.append(net(x, sa[ii], ss[ii]))

                    all_i = torch.cat(out_i)
                    all_p = torch.cat(out_p)[torch.argsort(all_i)].float().cpu().numpy()
                    if not np.isfinite(all_p).all():
                        raise RuntimeError(f"{region}: non-finite held-out predictions")

                    preds = df.loc[te, ["region", "utm_x", "utm_y", "bidx", "tc", "tr", "tn"]].copy()
                    preds["pr"] = np.clip(all_p[:, 0], 0.0, 1.0)
                    preds["pn"] = np.clip(all_p[:, 1], 0.0, 1.0)
                    preds["pred"] = self.evaluator.predict_class(preds["pr"].to_numpy(), preds["pn"].to_numpy())

                    tmp = fd / "preds.tmp.parquet"
                    preds.to_parquet(tmp, index=False)
                    tmp.replace(fd / "preds.parquet")

                    fold_pooled, _ = self.evaluator.score_frame(preds)
                    fold_pooled.update(
                        region=region,
                        seconds=round(time.time() - t0, 1),
                        best_train_mse=round(best_mse, 6),
                        best_checkpoint=str(fd / "best.pt"),
                        last_checkpoint=str(last_pt),
                        history=history,
                    )
                    atomic_write_json(fd / "metrics.json", fold_pooled)
                    with (self.ctx.run_dir / f"metrics{self.ctx.tag}.jsonl").open("a") as fh:
                        fh.write(json.dumps({k: v for k, v in fold_pooled.items() if k != "history"}) + "\n")
                    (fd / "DONE").write_text(utc_now())

                    self.ctx.log(
                        f"{region}: acc={fold_pooled['acc']:.3f} F1={fold_pooled['macro_f1']:.3f} MAE={fold_pooled['mae_mean']:.4f} ({fold_pooled['seconds']}s)",
                        stage="train",
                    )
                except Exception as exc:
                    self.ctx.record_failure(region, exc, stage="train")
                    (fd / "FAILED").write_text(f"{utc_now()}\n{exc!r}\n")
                    raise

                self.ctx.update_progress(
                    stage="train",
                    completed=done_i,
                    total=len(fold_indices),
                    extra={"region": region, "device": device_str},
                )
            fold_bar.close()

    def aggregate(self) -> tuple[dict[str, Any], pd.DataFrame]:
        parts = []
        for idx, region in enumerate(self.config.regions):
            p = self.folds_dir / f"{idx:02d}_{region}" / "preds.parquet"
            if not p.exists():
                raise FileNotFoundError(f"Missing fold predictions: {p}")
            parts.append(pd.read_parquet(p))
        oof = pd.concat(parts, ignore_index=True)
        pooled, per_city = self.evaluator.score_frame(oof)
        tmp_oof = self.ctx.run_dir / "oof_preds.tmp.parquet"
        oof.to_parquet(tmp_oof, index=False)
        tmp_oof.replace(self.ctx.run_dir / "oof_preds.parquet")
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
                bar = tqdm(
                    total=len(all_folds),
                    desc=f"ViT+S2 LORO ({self.config.level}/{self.config.task}, {len(devices)} GPUs)",
                    unit="fold",
                    dynamic_ncols=True,
                )
                done_prev = 0
                while not all(f.done() for f in futures):
                    done_now = sum(1 for idx, reg in enumerate(self.config.regions) if (self.folds_dir / f"{idx:02d}_{reg}" / "DONE").exists())
                    if done_now > done_prev:
                        bar.update(done_now - done_prev)
                        done_prev = done_now
                    self.ctx.update_progress(stage="train", completed=done_now, total=len(all_folds))
                    time.sleep(5.0)
                for fut in futures:
                    fut.result()
                done_now = sum(1 for idx, reg in enumerate(self.config.regions) if (self.folds_dir / f"{idx:02d}_{reg}" / "DONE").exists())
                if done_now > done_prev:
                    bar.update(done_now - done_prev)
                bar.close()

        return self.aggregate()
