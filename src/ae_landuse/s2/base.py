"""Abstract base class for Sentinel-2 feature extraction."""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd


class BaseS2Extractor(ABC):
    """Common interface for tile-level and footprint-level S2 feature extraction."""

    def __init__(self, mosaics_dir: Path) -> None:
        self.mosaics_dir = Path(mosaics_dir)

    def mosaic_path(self, region: str) -> Path:
        path = self.mosaics_dir / f"{region}_bgrn.tif"
        if not path.exists():
            raise FileNotFoundError(f"Missing Sentinel-2 mosaic for {region}: {path}")
        return path

    @property
    @abstractmethod
    def feature_columns(self) -> tuple[str, ...]:
        """Ordered S2 feature column names produced by this extractor."""

    @abstractmethod
    def extract_region(
        self,
        region: str,
        tiles: pd.DataFrame,
        buildings: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Return a DataFrame aligned to `tiles` containing `feature_columns`."""
