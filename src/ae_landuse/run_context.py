"""Submit-job observability: run directories, atomic JSON, progress, DONE/FAILED markers."""
from __future__ import annotations

import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(f"{path}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str))
    tmp.replace(path)


def query_gpus() -> list[dict[str, int]]:
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,utilization.gpu,memory.used,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        ).stdout
        rows = []
        for line in out.strip().splitlines():
            parts = [int(x.strip()) for x in line.split(",")]
            if len(parts) == 4:
                rows.append({"gpu": parts[0], "util_pct": parts[1], "mem_used_mb": parts[2], "temp_c": parts[3]})
        return rows
    except Exception:
        return []


class RunContext:
    """Manages a single observable, resumable pipeline run directory."""

    def __init__(self, base_dir: Path, run_dir: Path | None = None, tag: str = "") -> None:
        self.base_dir = Path(base_dir)
        self.tag = f"_{tag}" if tag else ""
        if run_dir is None:
            ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            self.run_dir = self.base_dir / ts
            self.run_dir.mkdir(parents=True, exist_ok=True)
            latest = self.base_dir / "latest"
            latest.unlink(missing_ok=True)
            latest.symlink_to(self.run_dir.name)
        else:
            self.run_dir = Path(run_dir)
            self.run_dir.mkdir(parents=True, exist_ok=True)

        self.started_at = utc_now()
        self._t0 = time.time()
        (self.run_dir / f"job{self.tag}.pid").write_text(str(os.getpid()))

    def log(self, message: str, stage: str = "run") -> None:
        line = f"[{utc_now()}] [{time.time() - self._t0:8.1f}s] [{stage}{self.tag}] {message}"
        print(line, flush=True)
        with (self.run_dir / f"job{self.tag}.log").open("a") as fh:
            fh.write(line + "\n")

    def update_progress(
        self,
        stage: str,
        completed: int,
        total: int | None = None,
        status: str = "running",
        extra: dict[str, Any] | None = None,
    ) -> None:
        elapsed = round(time.time() - self._t0, 1)
        payload: dict[str, Any] = {
            "status": status,
            "stage": stage,
            "started_at": self.started_at,
            "updated_at": utc_now(),
            "elapsed_seconds": elapsed,
            "completed": completed,
            "total": total,
            "resources": {
                "rss_gb": round(psutil.Process().memory_info().rss / 1e9, 2),
                "ram_used_pct": psutil.virtual_memory().percent,
                "gpus": query_gpus(),
            },
        }
        if extra:
            payload.update(extra)
        atomic_write_json(self.run_dir / f"progress{self.tag}.json", payload)

    def mark_done(self, summary: dict[str, Any] | None = None) -> None:
        if summary is not None:
            atomic_write_json(self.run_dir / f"summary{self.tag}.json", summary)
        (self.run_dir / f"DONE{self.tag}").write_text(utc_now())

    def mark_failed(self, error: BaseException) -> None:
        (self.run_dir / f"FAILED{self.tag}").write_text(f"{utc_now()}\n{error!r}\n")
