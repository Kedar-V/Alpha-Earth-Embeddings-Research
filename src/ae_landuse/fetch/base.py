"""Abstract base class for resumable, retry-safe per-region data fetchers with tqdm + manifest tracking."""
from __future__ import annotations

import random
import time
from abc import ABC, abstractmethod
from pathlib import Path

from tqdm.auto import tqdm

from ae_landuse.run_context import RunContext, utc_now


class BaseFetcher(ABC):
    """Template-method fetcher with idempotent caching, jittered retries, manifest, and tqdm tracking."""

    def __init__(self, out_dir: Path, max_retries: int = 4, retry_base_s: float = 5.0) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.max_retries = max_retries
        self.retry_base_s = retry_base_s

    @abstractmethod
    def target_path(self, region: str) -> Path:
        """Expected local output path for a region."""

    def is_cached(self, region: str) -> bool:
        p = self.target_path(region)
        return p.exists() and p.stat().st_size > 0

    @abstractmethod
    def fetch_region(self, region: str, bbox: tuple[float, float, float, float]) -> Path:
        """Download/build the artifact for one region and return its path."""

    def fetch_all(
        self,
        regions: dict[str, tuple[float, float, float, float]],
        ctx: RunContext | None = None,
        force: bool = False,
    ) -> dict[str, Path]:
        results: dict[str, Path] = {}
        items = list(regions.items())
        name = self.__class__.__name__
        bar = tqdm(items, desc=f"Fetch ({name})", unit="region", dynamic_ncols=True)

        for idx, (region, bbox) in enumerate(bar, start=1):
            started = utc_now()
            bar.set_postfix_str(region)

            if not force and self.is_cached(region):
                path = self.target_path(region)
                size_b = path.stat().st_size
                if ctx:
                    ctx.log(f"{name} {region}: cached ({size_b / 1e6:.1f} MB)", stage="fetch")
                    ctx.update_manifest(
                        f"{name}:{region}",
                        {
                            "status": "skipped_cached",
                            "attempts": 0,
                            "size_bytes": size_b,
                            "started_at": started,
                            "completed_at": utc_now(),
                            "error": "",
                        },
                    )
                    ctx.update_progress(stage="fetch", completed=idx, total=len(items), extra={"region": region})
                results[region] = path
                continue

            last_err: Exception | None = None
            for attempt in range(1, self.max_retries + 1):
                try:
                    t0 = time.time()
                    path = self.fetch_region(region, bbox)
                    size_b = path.stat().st_size
                    if ctx:
                        ctx.log(
                            f"{name} {region}: fetched {size_b / 1e6:.1f} MB in {time.time() - t0:.1f}s (attempt {attempt})",
                            stage="fetch",
                        )
                        ctx.update_manifest(
                            f"{name}:{region}",
                            {
                                "status": "done",
                                "attempts": attempt,
                                "size_bytes": size_b,
                                "started_at": started,
                                "completed_at": utc_now(),
                                "error": "",
                            },
                        )
                    results[region] = path
                    break
                except Exception as exc:
                    last_err = exc
                    wait = self.retry_base_s * (2 ** (attempt - 1)) + random.uniform(0.0, 1.5)
                    if ctx:
                        ctx.record_failure(f"{name}:{region}", exc, stage="fetch", attempt=attempt)
                        ctx.log(
                            f"{name} {region}: attempt {attempt}/{self.max_retries} failed ({exc!r}); retry in {wait:.1f}s",
                            stage="fetch",
                        )
                    if attempt < self.max_retries:
                        time.sleep(wait)
            else:
                if ctx:
                    ctx.update_manifest(
                        f"{name}:{region}",
                        {
                            "status": "failed",
                            "attempts": self.max_retries,
                            "size_bytes": 0,
                            "started_at": started,
                            "completed_at": utc_now(),
                            "error": repr(last_err),
                        },
                    )
                raise RuntimeError(f"Failed fetching {region} after {self.max_retries} attempts") from last_err

            if ctx:
                ctx.update_progress(stage="fetch", completed=idx, total=len(items), extra={"region": region})

        bar.close()
        return results
