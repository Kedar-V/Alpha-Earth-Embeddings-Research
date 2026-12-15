"""Cached trained models: pipeline_data/models/<name>/{model.pt, meta.json} (+ training metrics when available).

`model.pt` is the exact payload written by train_full (weights, normalisers, level, history), so target-eval can
use `pipeline_data/models/<name>/model.pt` directly. Registering refuses to overwrite a different model.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from ae_landuse.config import PathsConfig
from ae_landuse.run_context import utc_now


def models_root(paths: PathsConfig) -> Path:
    return paths.data_root / "models"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def register(model_path: Path, name: str, paths: PathsConfig, note: str = "") -> Path:
    import torch

    model_path = Path(model_path).resolve()
    dst = models_root(paths) / name
    digest = _sha256(model_path)
    if (dst / "meta.json").exists():
        old = json.loads((dst / "meta.json").read_text())
        if old["sha256"] != digest:
            raise SystemExit(f"{dst} already holds a different model ({old['sha256'][:12]}); pick another name")
        return dst
    ck = torch.load(model_path, map_location="cpu", weights_only=False)
    run_dir = model_path.parent
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(model_path, dst / "model.tmp.pt")
    (dst / "model.tmp.pt").replace(dst / "model.pt")
    for extra in ("metrics.jsonl", "summary_train.json", "launch_train.txt", "summary_finetune.json", "launch_finetune.txt"):
        if (run_dir / extra).exists():
            shutil.copyfile(run_dir / extra, dst / extra)
    meta: dict[str, Any] = {
        "name": name, "registered_at": utc_now(), "source": str(model_path), "sha256": digest, "note": note,
        **{k: ck.get(k) for k in ("level", "s2_level", "task", "balance_strategy", "use_rings", "ae_mode", "train_n", "train_regions", "epoch",
                                  "side_dim", "train_world")},
        "embedding": ck.get("embedding") or "alphaearth",
        "val_at_selected_epoch": ck.get("val"),
        # two-stage models: lineage of stage 2 (base model sha, fine-tune set digest, hyper-parameters)
        "finetune": {k: v for k, v in ck["finetune"].items() if k != "history"} if ck.get("finetune") else None,
    }
    (dst / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    return dst
