"""Centralized constants and validated immutable configuration dataclasses."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from ae_landuse.embeddings.base import DEFAULT_EMBEDDING
from ae_landuse.embeddings.base import get as get_embedding

Level = Literal["footprint", "tile"]
Task = Literal["2way", "3way"]
BalanceStrategy = Literal["area_balance", "tile_balance", "country_tile_balance"]

# ---------------------------------------------------------------------------
# Study regions (WGS84 lon_min, lat_min, lon_max, lat_max) — SF uses wide_c
# ---------------------------------------------------------------------------
US_REGIONS: dict[str, tuple[float, float, float, float]] = {
    "Atlanta_SE": (-84.45, 33.70, -84.30, 33.85),
    "Boston_NE": (-71.20, 42.28, -70.95, 42.42),
    "Chicago_MW": (-87.75, 41.80, -87.55, 41.95),
    "Denver_W": (-105.05, 39.68, -104.90, 39.80),
    "Houston_S": (-95.50, 29.70, -95.25, 29.85),
    "LA_W": (-118.35, 34.00, -118.20, 34.12),
    "NYC_NE": (-74.05, 40.68, -73.90, 40.82),
    "Phoenix_SW": (-112.15, 33.40, -111.95, 33.55),
    "SF_W": (-122.55, 37.64, -122.33, 37.84),
    "Seattle_NW": (-122.40, 47.55, -122.25, 47.68),
}

# ---------------------------------------------------------------------------
# Overture building class mappings (week-18 extended taxonomy)
# ---------------------------------------------------------------------------
BASE_RES_CLASSES: dict[str, str] = {
    "house": "single_family",
    "detached": "single_family",
    "bungalow": "single_family",
    "semi": "single_family",
    "semidetached_house": "single_family",
    "apartments": "multi_family",
    "dormitory": "multi_family",
    "residential": "residential_generic",
    "terrace": "single_family",
    "static_caravan": "single_family",
    "houseboat": "single_family",
    "stilt_house": "single_family",
    "cabin": "single_family",
}

BASE_NRES_CLASSES: dict[str, str] = {
    "school": "education",
    "kindergarten": "education",
    "college": "education",
    "university": "education",
    "hospital": "medical",
    "clinic": "medical",
    "retail": "retail",
    "commercial": "retail",
    "supermarket": "retail",
    "office": "office",
    "hotel": "hotel",
    "industrial": "industrial",
    "warehouse": "industrial",
    "manufacture": "industrial",
    "church": "religious",
    "cathedral": "religious",
    "mosque": "religious",
    "temple": "religious",
    "synagogue": "religious",
    "civic": "civic",
    "government": "civic",
    "public": "civic",
    "fire_station": "civic",
    "police": "civic",
    **{
        c: "other_nres"
        for c in [
            "library", "post_office", "train_station", "transportation", "hangar",
            "factory", "storage_tank", "silo", "bunker", "stadium", "grandstand",
            "sports_centre", "sports_hall", "chapel", "religious", "shrine",
            "greenhouse", "barn", "stable", "farm_auxiliary", "toilets", "kiosk",
            "guardhouse", "service", "bridge_structure",
        ]
    },
}

CLASS_TO_LABEL: dict[str, str] = {**BASE_RES_CLASSES, **BASE_NRES_CLASSES}
RES_LABELS: frozenset[str] = frozenset(BASE_RES_CLASSES.values())

AMBIGUOUS_CLASSES: frozenset[str] = frozenset({
    "garage", "garages", "shed", "carport", "roof", "parking", "shelter",
    "boathouse", "hut", "outbuilding", "allotment_house", "pavilion", "monastery",
})

# ---------------------------------------------------------------------------
# Feature schemas & constants
# ---------------------------------------------------------------------------
AE_BANDS: tuple[str, ...] = tuple(f"A{i:02d}" for i in range(64))
RING_RADII_M: tuple[tuple[int, int], ...] = ((0, 50), (50, 100), (100, 200))
RING_COLS: tuple[str, ...] = tuple(
    f"r{hi}_{stat}_{band}"
    for _, hi in RING_RADII_M
    for stat in ("mean", "std")
    for band in AE_BANDS
)

S2_TILE_COLS: tuple[str, ...] = (
    "s2t_c_blue", "s2t_c_green", "s2t_c_red", "s2t_c_nir",
    "s2t_c_brightness", "s2t_c_blue_dom", "s2t_c_ndvi",
    "s2t_w_brightness", "s2t_w_ndvi", "s2t_w_contrast_small",
)

S2_FOOTPRINT_COLS: tuple[str, ...] = (
    "s2_blue", "s2_green", "s2_red", "s2_nir",
    "s2_brightness", "s2_blue_dom", "s2_ndvi",
    "s2_contrast_small", "s2_contrast_large", "s2_contrast_ratio",
    "fp_area_m2", "fp_equiv_diam_m", "fp_compactness",
    "s2_nres_score", "s2_n_pix", "s2_ok",
)

CELL_SIZE_M: float = 10.0
EMPTY_SHARE_THRESHOLD: float = 0.15
MOLLWEIDE_CRS: str = "ESRI:54009"
OVERTURE_RELEASE: str = "2026-10-21.0"
OVERTURE_S3_URI: str = f"s3://overturemaps-us-west-2/release/{OVERTURE_RELEASE}/theme=buildings/type=building/*"
STAC_URL: str = "https://earth-search.aws.element84.com/v1/search"
S2_DATETIME: str = "2018-06-01T00:00:00Z/2018-09-30T23:59:59Z"


@dataclass(frozen=True)
class PathsConfig:
    """Resolved filesystem paths rooted at the repository directory."""

    root: Path = field(default_factory=lambda: Path(__file__).resolve().parents[2])
    data_root: Path | None = None
    overture_dir: Path | None = None
    ae_rasters_dir: Path | None = None
    ae_index_path: Path | None = None
    s2_mosaics_dir: Path | None = None
    ghsl_built_s_dir: Path | None = None
    ghsl_nres_dir: Path | None = None
    ghsl_smod_path: Path | None = None
    outputs_dir: Path | None = None
    embedding: str | None = None  # embedding source (ae_landuse.embeddings); None = $AE_LANDUSE_EMBEDDING or alphaearth

    def resolved(self) -> "PathsConfig":
        r = Path(self.root).resolve()
        # $AE_LANDUSE_DATA_ROOT relocates the data tree (e.g. a /scratch working copy); default <repo>/pipeline_data
        env_root = os.environ.get("AE_LANDUSE_DATA_ROOT")
        d = (Path(self.data_root) if self.data_root is not None else Path(env_root) if env_root else r / "pipeline_data").resolve()
        raw = d / "raw"
        emb = get_embedding(self.embedding)
        # AlphaEarth keeps every existing path; other sources get their own raw dir and outputs root
        out_default = r / "outputs" / ("clean_pipeline" if emb.name == DEFAULT_EMBEDDING else f"clean_pipeline_{emb.name}")
        return PathsConfig(
            root=r,
            data_root=d,
            overture_dir=self.overture_dir or (raw / "overture"),
            ae_rasters_dir=self.ae_rasters_dir or (raw / emb.raw_subdir / "rasters"),
            ae_index_path=self.ae_index_path or (raw / "alphaearth" / "aef_index_2024_us.parquet"),
            s2_mosaics_dir=self.s2_mosaics_dir or (raw / "sentinel2"),
            ghsl_built_s_dir=self.ghsl_built_s_dir or (raw / "ghsl" / "built_s_tiles"),
            ghsl_nres_dir=self.ghsl_nres_dir or (raw / "ghsl" / "built_s_nres_tiles"),
            ghsl_smod_path=self.ghsl_smod_path or (raw / "ghsl" / "smod" / "GHS_SMOD_E2025_GLOBE_R2023A_54009_1000_V2_0.tif"),
            outputs_dir=self.outputs_dir or out_default,
            embedding=emb.name,
        )

    @property
    def chip_kind(self) -> str:
        """Sub-directory of raw/chips/<region>/ holding this embedding's int8 (64, S, S) chips."""
        return get_embedding(self.embedding).chip_kind


@dataclass(frozen=True)
class PipelineConfig:
    """Shared preprocessing + evaluation configuration."""

    level: Level = "tile"
    task: Task = "2way"
    balance_strategy: BalanceStrategy = "tile_balance"
    regions: tuple[str, ...] = field(default_factory=lambda: tuple(sorted(US_REGIONS)))
    use_rings: bool = True
    seed: int = 42
    paths: PathsConfig = field(default_factory=lambda: PathsConfig().resolved())
    s2_level: Level | None = None  # S2 feature set; None = same as `level` (e.g. footprint masks + tile-level S2)
    use_s2: bool = True  # False: no S2 columns in the side vector (rings, if on, remain)

    def __post_init__(self) -> None:
        if self.level not in ("footprint", "tile"):
            raise ValueError(f"level must be 'footprint' or 'tile', got {self.level!r}")
        if self.s2_level not in (None, "footprint", "tile"):
            raise ValueError(f"s2_level must be None, 'footprint' or 'tile', got {self.s2_level!r}")
        if self.task not in ("2way", "3way"):
            raise ValueError(f"task must be '2way' or '3way', got {self.task!r}")
        if self.balance_strategy not in ("area_balance", "tile_balance", "country_tile_balance"):
            raise ValueError(
                f"balance_strategy must be 'area_balance', 'tile_balance', or 'country_tile_balance', got {self.balance_strategy!r}"
            )
        if self.level == "footprint" and self.task == "3way":
            raise ValueError(
                "Invalid config: level='footprint' with task='3way' is disallowed because "
                "empty tiles have no building polygon mask (would leak the empty class). "
                "Use level='tile' for 3way, or task='2way' for footprint."
            )
        if not self.regions:
            raise ValueError("regions must be a non-empty tuple of region names")

    @property
    def s2_columns(self) -> tuple[str, ...]:
        return S2_FOOTPRINT_COLS if (self.s2_level or self.level) == "footprint" else S2_TILE_COLS

    @property
    def side_columns(self) -> tuple[str, ...]:
        cols = list(self.s2_columns) if self.use_s2 else []
        if self.use_rings:
            cols.extend(RING_COLS)
        return tuple(cols)


@dataclass(frozen=True)
class TrainConfig:
    """ViT + S2 LORO training hyperparameters."""

    epochs: int = 3
    batch_size: int = 256
    eval_batch_size: int = 2048
    lr: float = 3e-4
    weight_decay: float = 1e-4
    emb_dim: int = 128
    patch_size: int = 4
    depth: int = 4
    heads: int = 4
    dropout: float = 0.1
    pad_px: int = 8
    seed: int = 42
