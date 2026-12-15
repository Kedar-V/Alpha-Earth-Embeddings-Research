"""Stored embedding layers: one (year, band block) slice of a source, on the same grids as the base layer.

The base layer (the source's base year, dims 0..63) is what the whole pipeline reads: centre-pixel bands, rings and the
ViT patch. Extra layers feed the ViT patch only:
  * band block 1 = dims 64..127 of a 128-d source (OlmoEarth Matryoshka), concatenated to the patch channels;
  * other years = the same location in another annual layer, drawn at random during training (year jitter) or
    averaged over at evaluation (test-time ensemble).

Layout (base layer paths unchanged):
  rasters  <data_root>/raw/<raw_subdir>/rasters[__y<year>_b<block>]/<region>.tif
  chips    <data_root>/raw/chips/<region>/<chip_kind>[__y<year>_b<block>]/<chip_id>.npy
Extra layers are written by `fetch-embedding --year Y --band-block B`.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ae_landuse.config import PathsConfig
from ae_landuse.embeddings.base import get

BLOCK = 64  # dims per stored band block


@dataclass(frozen=True)
class Layer:
    year: int
    block: int = 0  # dims BLOCK*block .. BLOCK*block + BLOCK - 1

    def suffix(self, paths: PathsConfig) -> str:
        return "" if (self.year, self.block) == (get(paths.embedding).year, 0) else f"__y{self.year}_b{self.block}"

    def rasters_dir(self, paths: PathsConfig) -> Path:
        return paths.ae_rasters_dir.with_name(paths.ae_rasters_dir.name + self.suffix(paths))

    def npy_dir(self, paths: PathsConfig) -> Path:
        """Pre-decoded int8 cubes for DDP loading (training.dataset.write_raw_npy_cache), one dir per layer."""
        return paths.ae_rasters_dir.parent / ("npy_cache" + self.suffix(paths))

    def chip_kind(self, paths: PathsConfig) -> str:
        return paths.chip_kind + self.suffix(paths)


@dataclass(frozen=True)
class PatchLayout:
    """Which layers form the ViT patch: `years` (first = the base year) x `blocks` band blocks."""
    years: tuple[int, ...]
    blocks: int = 1

    @classmethod
    def for_input(cls, paths: PathsConfig, bands: int = BLOCK, extra_years: tuple[int, ...] = ()) -> "PatchLayout":
        emb = get(paths.embedding)
        if bands % BLOCK or not BLOCK <= bands <= emb.max_bands:
            raise ValueError(f"{emb.name}: bands must be a multiple of {BLOCK} in [{BLOCK}, {emb.max_bands}], got {bands}")
        if emb.year in extra_years or len(set(extra_years)) != len(extra_years):
            raise ValueError(f"extra years {extra_years} must be distinct and exclude the base year {emb.year}")
        return cls(years=(emb.year, *extra_years), blocks=bands // BLOCK)

    @property
    def bands(self) -> int:
        return self.blocks * BLOCK

    def layers(self) -> list[list[Layer]]:
        """[year][block] -> Layer."""
        return [[Layer(y, b) for b in range(self.blocks)] for y in self.years]
