"""Pluggable balancing strategies for building/tile sampling (area-first, per-city tile, or country-level tile)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Literal

import numpy as np
import pandas as pd

BalanceStrategy = Literal["area_balance", "tile_balance", "country_tile_balance"]


class BaseBalanceSampler(ABC):
    """Abstract strategy controlling building pre-filtering and 1:1 tile balancing."""

    requires_country_pass: bool = False

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed

    @abstractmethod
    def select_buildings(self, buildings: pd.DataFrame) -> pd.Series:
        """Return a boolean Series (aligned to `buildings.index`) of buildings to tile."""

    def balance_tiles(self, tiles: pd.DataFrame) -> np.ndarray:
        """Per-region 1:1 balance of residential vs non-residential tiles by `tc`."""
        return self._balance_one_to_one(tiles)

    def balance_country_tiles(self, tiles: pd.DataFrame) -> np.ndarray:
        """Optional country-wide 1:1 balance after pooling all regions (default: keep per-region `bal`)."""
        if "bal" in tiles.columns:
            return tiles["bal"].to_numpy(dtype=bool)
        return self._balance_one_to_one(tiles)

    def _balance_one_to_one(self, tiles: pd.DataFrame) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        res_idx = np.flatnonzero((tiles["tc"] == "res").to_numpy())
        nres_idx = np.flatnonzero((tiles["tc"] == "nres").to_numpy())
        n = min(len(res_idx), len(nres_idx))
        bal = np.zeros(len(tiles), dtype=bool)
        if n > 0:
            bal[rng.choice(res_idx, size=n, replace=False)] = True
            bal[rng.choice(nres_idx, size=n, replace=False)] = True
        return bal


class AreaBalanceSampler(BaseBalanceSampler):
    """Original two-stage strategy: 1:1 area-balance buildings first, then 1:1 per-city tile balance."""

    def select_buildings(self, buildings: pd.DataFrame) -> pd.Series:
        rng = np.random.default_rng(self.seed)
        res_df = buildings[buildings["y_res"] == 1]
        nres_df = buildings[buildings["y_res"] == 0]
        res_area = float(res_df["area"].sum())
        nres_area = float(nres_df["area"].sum())

        kept = pd.Series(False, index=buildings.index)
        if res_area == 0 or nres_area == 0:
            return kept

        if res_area >= nres_area:
            major, minor, target = res_df, nres_df, nres_area
        else:
            major, minor, target = nres_df, res_df, res_area

        kept.loc[minor.index] = True
        order = rng.permutation(major.index.to_numpy())
        cum = major.loc[order, "area"].cumsum().to_numpy()
        cut = int(np.searchsorted(cum, target, side="left")) + 1
        kept.loc[order[:cut]] = True
        return kept


class TileBalanceSampler(BaseBalanceSampler):
    """Per-city tile balance: keep all labelled buildings, tile everything, then 1:1 balance per city."""

    def select_buildings(self, buildings: pd.DataFrame) -> pd.Series:
        return pd.Series(True, index=buildings.index)


class CountryTileBalanceSampler(BaseBalanceSampler):
    """Country-wide tile balance: keep all labelled buildings & tiles per city, then 1:1 balance across the full country."""

    requires_country_pass: bool = True

    def select_buildings(self, buildings: pd.DataFrame) -> pd.Series:
        return pd.Series(True, index=buildings.index)

    def balance_tiles(self, tiles: pd.DataFrame) -> np.ndarray:
        """Defer balancing at the per-city stage; keep all labelled res/nres tiles."""
        return tiles["tc"].isin(["res", "nres"]).to_numpy(dtype=bool)

    def balance_country_tiles(self, tiles: pd.DataFrame) -> np.ndarray:
        """Apply global 1:1 res/nres tile balancing across all pooled regions of a country."""
        return self._balance_one_to_one(tiles)


def make_balance_sampler(strategy: BalanceStrategy, seed: int = 42) -> BaseBalanceSampler:
    """Factory returning the requested balance sampler."""
    if strategy == "area_balance":
        return AreaBalanceSampler(seed=seed)
    if strategy == "tile_balance":
        return TileBalanceSampler(seed=seed)
    if strategy == "country_tile_balance":
        return CountryTileBalanceSampler(seed=seed)
    raise ValueError(
        f"Unknown balance strategy {strategy!r}; expected 'area_balance', 'tile_balance', or 'country_tile_balance'"
    )
