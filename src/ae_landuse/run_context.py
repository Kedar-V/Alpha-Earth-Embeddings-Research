"""Submit-job observability: atomic progress, tqdm tracking, manifests, failures, resource monitor, and DONE/FAILED markers."""
from __future__ import annotations

import csv
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, TypeVar

import psutil
from tqdm.auto import tqdm

T = TypeVar("T")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(f"{path}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str))
    tmp.replace(path)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(f"{path}.{os.getpid()}.tmp")
    tmp.write_text(text)
    tmp.replace(path)


def query_gpus() -> list[dict[str, int]]:
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        ).stdout
        rows = []
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 5:
                rows.append(
                    {
                        "gpu": int(float(parts[0])),
                        "util_pct": int(float(parts[1])),
                        "mem_used_mb": int(float(parts[2])),
                        "mem_total_mb": int(float(parts[3])),
                        "temp_c": int(float(parts[4])),
                        "power_w": round(float(parts[5]), 1) if len(parts) > 5 and parts[5] not in ("N/A", "[N/A]", "") else None,
                    }
                )
        return rows
    except Exception:
        return []


def sample_resources(output_dir: Path) -> dict[str, Any]:
    disk = shutil.disk_usage(output_dir)
    load = os.getloadavg() if hasattr(os, "getloadavg") else (0.0, 0.0, 0.0)
    return {
        "ts": utc_now(),
        "rss_gb": round(psutil.Process().memory_info().rss / 1e9, 2),
        "ram_used_pct": psutil.virtual_memory().percent,
        "load_avg": [round(x, 2) for x in load],
        "disk_free_gb": round(disk.free / 1e9, 1),
        "gpus": query_gpus(),
    }


class RunContext:
    """Observable, resumable run manager implementing /submit-job requirements."""

    def __init__(
        self,
        base_dir: Path,
        run_dir: Path | None = None,
        tag: str = "",
        launch_meta: dict[str, Any] | None = None,
        resource_interval_s: float = 15.0,
    ) -> None:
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

        (self.run_dir / "failures").mkdir(exist_ok=True)
        self.started_at = utc_now()
        self.last_progress_at = self.started_at
        self._t0 = time.time()
        self.failed_count = 0
        self._resource_interval_s = resource_interval_s
        self._stop_event = threading.Event()
        self._monitor_thread: threading.Thread | None = None
        self._manifest_rows: dict[str, dict[str, Any]] = {}

        # Write job metadata files
        (self.run_dir / f"job{self.tag}.pid").write_text(str(os.getpid()))
        (self.run_dir / f"RUNNING{self.tag}").write_text(self.started_at)
        for marker in (f"DONE{self.tag}", f"FAILED{self.tag}"):
            (self.run_dir / marker).unlink(missing_ok=True)

        launch_lines = [f"started_at={self.started_at}", f"pid={os.getpid()}", f"argv={sys.argv}"]
        if launch_meta:
            for k, v in launch_meta.items():
                launch_lines.append(f"{k}={v}")
        atomic_write_text(self.run_dir / f"launch{self.tag}.txt", "\n".join(launch_lines) + "\n")

        env_info = {
            "python": sys.executable,
            "host": platform.node(),
            "cpus": os.cpu_count(),
            "gpus": query_gpus(),
        }
        atomic_write_text(self.run_dir / f"environment{self.tag}.txt", json.dumps(env_info, indent=2) + "\n")

    def __enter__(self) -> "RunContext":
        self.start_resource_monitor()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, _: Any) -> None:
        self.stop_resource_monitor()
        if exc_val is not None:
            self.mark_failed(exc_val)

    def start_resource_monitor(self) -> None:
        if self._monitor_thread is not None and self._monitor_thread.is_alive():
            return
        self._stop_event.clear()

        def _loop() -> None:
            res_path = self.run_dir / f"resources{self.tag}.jsonl"
            while not self._stop_event.is_set():
                snap = sample_resources(self.run_dir)
                with res_path.open("a") as fh:
                    fh.write(json.dumps(snap) + "\n")
                self._stop_event.wait(self._resource_interval_s)

        self._monitor_thread = threading.Thread(target=_loop, daemon=True, name=f"resmon{self.tag}")
        self._monitor_thread.start()

    def stop_resource_monitor(self) -> None:
        self._stop_event.set()
        if self._monitor_thread is not None:
            self._monitor_thread.join(timeout=2.0)

    def log(self, message: str, stage: str = "run") -> None:
        line = f"[{utc_now()}] [{time.time() - self._t0:8.1f}s] [{stage}{self.tag}] {message}"
        tqdm.write(line)
        with (self.run_dir / f"job{self.tag}.log").open("a") as fh:
            fh.write(line + "\n")

    def record_failure(
        self,
        item_id: str,
        error: BaseException,
        stage: str,
        attempt: int | None = None,
    ) -> None:
        self.failed_count += 1
        rec = {
            "at": utc_now(),
            "stage": stage,
            "item_id": item_id,
            "attempt": attempt,
            "error": repr(error),
            "traceback": traceback.format_exc(),
        }
        with (self.run_dir / "failures" / f"failures{self.tag}.jsonl").open("a") as fh:
            fh.write(json.dumps(rec) + "\n")

    def update_manifest(self, item_id: str, row: dict[str, Any], filename: str = "manifest.csv") -> None:
        self._manifest_rows[item_id] = {"item_id": item_id, **row}
        path = self.run_dir / filename
        tmp = path.with_suffix(".tmp.csv")
        fieldnames = list(self._manifest_rows[item_id].keys())
        with tmp.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for r in self._manifest_rows.values():
                writer.writerow({k: r.get(k, "") for k in fieldnames})
        tmp.replace(path)

    def update_progress(
        self,
        stage: str,
        completed: int,
        total: int | None = None,
        status: str = "running",
        extra: dict[str, Any] | None = None,
    ) -> None:
        now = utc_now()
        elapsed = max(time.time() - self._t0, 1e-6)
        rate = round(completed / elapsed, 4) if completed > 0 else None
        remaining = (total - completed) if (total is not None) else None
        pct = round(100.0 * completed / total, 2) if (total and total > 0) else None
        eta = round(remaining / rate, 1) if (remaining is not None and rate and rate > 0) else None
        if completed > 0:
            self.last_progress_at = now

        payload: dict[str, Any] = {
            "status": status,
            "stage": stage,
            "started_at": self.started_at,
            "updated_at": now,
            "last_progress_at": self.last_progress_at,
            "elapsed_seconds": round(elapsed, 1),
            "completed": completed,
            "remaining": remaining,
            "failed": self.failed_count,
            "total": total,
            "percent_complete": pct,
            "rate_per_second": rate,
            "eta_seconds": eta,
            "output_dir": str(self.run_dir),
            "resources": sample_resources(self.run_dir),
        }
        if extra:
            payload.update(extra)
        atomic_write_json(self.run_dir / f"progress{self.tag}.json", payload)

    def track(
        self,
        iterable: Iterable[T],
        desc: str,
        stage: str,
        total: int | None = None,
        unit: str = "item",
    ) -> Iterator[T]:
        """Yield items with a tqdm progress bar while atomically updating progress.json."""
        bar = tqdm(iterable, desc=desc, total=total, unit=unit, dynamic_ncols=True)
        inferred_total = total if total is not None else (len(iterable) if hasattr(iterable, "__len__") else None)
        self.update_progress(stage=stage, completed=0, total=inferred_total)
        for idx, item in enumerate(bar, start=1):
            yield item
            self.update_progress(stage=stage, completed=idx, total=inferred_total)
        bar.close()

    def mark_done(self, summary: dict[str, Any] | None = None) -> None:
        self.stop_resource_monitor()
        (self.run_dir / f"RUNNING{self.tag}").unlink(missing_ok=True)
        final = {
            "status": "completed",
            "started_at": self.started_at,
            "completed_at": utc_now(),
            "runtime_seconds": round(time.time() - self._t0, 1),
            "failed": self.failed_count,
            "output_dir": str(self.run_dir),
            **(summary or {}),
        }
        atomic_write_json(self.run_dir / f"summary{self.tag}.json", final)
        (self.run_dir / f"DONE{self.tag}").write_text(utc_now())

    def mark_failed(self, error: BaseException) -> None:
        self.stop_resource_monitor()
        (self.run_dir / f"RUNNING{self.tag}").unlink(missing_ok=True)
        atomic_write_text(
            self.run_dir / f"FAILED{self.tag}",
            f"{utc_now()}\n{error!r}\n{traceback.format_exc()}",
        )

    def health_report(self) -> dict[str, Any]:
        """Return a concrete /submit-job status snapshot for verification."""
        prog_path = self.run_dir / f"progress{self.tag}.json"
        prog = json.loads(prog_path.read_text()) if prog_path.exists() else {}
        done = (self.run_dir / f"DONE{self.tag}").exists()
        failed = (self.run_dir / f"FAILED{self.tag}").exists()
        return {
            "pid": os.getpid(),
            "run_dir": str(self.run_dir),
            "log": str(self.run_dir / f"job{self.tag}.log"),
            "status": "completed" if done else ("failed" if failed else prog.get("status", "running")),
            "stage": prog.get("stage"),
            "completed": prog.get("completed"),
            "total": prog.get("total"),
            "percent_complete": prog.get("percent_complete"),
            "rate_per_second": prog.get("rate_per_second"),
            "eta_seconds": prog.get("eta_seconds"),
            "failed": max(int(prog.get("failed", 0)), self.failed_count),
            "last_progress_at": prog.get("last_progress_at"),
            "resources": prog.get("resources"),
        }
