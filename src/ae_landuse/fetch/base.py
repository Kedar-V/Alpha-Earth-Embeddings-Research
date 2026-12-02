"""Abstract base class for resumable, retry-safe per-region data fetchers."""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterable

from ae_landuse.run_context import RunContext


class BaseFetcher(ABC):
    """Template-method fetcher with caching and exponential backoff retries."""

    def __init__(self, out_dir: Path, max_retries: int = 4, retry_base_s: float = 5.0) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.max_retries = max_retries
        self.retry_base_s = retry_base_s

    @abstractmethod
    def target_path(self, region: str) -> Path:
        """Expected local output path for a region."""

    def is_cached(self, region: str) -> bool:
        return self.target_path(region).exists()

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
        for idx, (region, bbox) in enumerate(items, start=1):
            if not force and self.is_cached(region):
                path = self.target_path(region)
                if ctx:
                    ctx.log(f"{self.__class__.__name__} {region}: cached ({path.name})", stage="fetch")
                results[region] = path
                continue

            last_err: Exception | None = None
            for attempt in range(1, self.max_retries + 1):
                try:
                    t0 = time.time()
                    path = self.fetch_region(region, bbox)
                    if ctx:
                        ctx.log(
                            f"{self.__class__.__name__} {region}: fetched in {time.time() - t0:.1f}s",
                            stage="fetch",
                        )
                    results[region] = path
                    break
                except Exception as exc:
                    last_err = exc
                    wait = self.retry_base_s * (2 ** (attempt - 1))
                    if ctx:
                        ctx.log(
                            f"{self.__class__.__name__} {region}: attempt {attempt}/{self.max_retries} failed ({exc!r}); retry in {wait:.0f}s",
                            stage="fetch",
                        )
                    if attempt < self.max_retries:
                        time.sleep(wait)
            else:
                raise RuntimeError(f"Failed fetching {region} after {self.max_retries} attempts") from last_err

            if ctx:
                ctx.update_progress(stage="fetch", completed=idx, total=len(items), extra={"region": region})
        return results
