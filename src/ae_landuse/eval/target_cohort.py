"""Frozen, versioned val/test cohorts for any target (transfer) domain, e.g. India or an African country.

A cohort is the set of labelled, balanced 2-way tiles from `pipeline_data/preprocessed/expanded_boxes/tiles`
that lie inside our AE raster (with a margin for rings + ViT patch), split into `val` (model selection /
early stopping) and `test` (reporting only) by spatial blocks:

  * Each region's tiles are grouped into `block_m` x `block_m` UTM blocks (default 2 km), so neighbouring,
    spatially autocorrelated tiles never straddle val and test.
  * Blocks are ordered by a keyed hash of (salt, region, block_x, block_y) and assigned to val until the
    region's val share reaches `val_frac` of its tiles. Every region therefore appears in both splits at the
    same proportion (stratified by region), and the result depends only on the inputs, not on run order.

Nothing here is country-specific: pick regions by name, ISO3 prefix (`IND`, `NGA`, ...) or boxes.json group
(`INDIA`, `AFRICA`). Once written, a cohort is frozen: rebuilding with the same name/version must reproduce it
bit for bit, otherwise `build` refuses and you must bump the version (see docs/eval_protocol_target_transfer_v1.md).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from ae_landuse.config import PathsConfig
from ae_landuse.run_context import atomic_write_json, utc_now

# Rings reach 200 m and the ViT patch +-80 m: keep tiles >= 250 m inside the AE raster.
DEFAULT_MARGIN_M = 250.0
LABEL_COLS = ["region", "utm_x", "utm_y", "tc", "tr", "tn", "bal", "smod_code", "smod_l1", "smod_l2"]
CLASSES_2WAY = ("res", "nres")


def expanded_boxes_dir(paths: PathsConfig) -> Path:
    return paths.data_root / "preprocessed" / "expanded_boxes"


def cohorts_root(paths: PathsConfig) -> Path:
    return paths.data_root / "eval_cohorts"


def resolve_regions(paths: PathsConfig, spec: str) -> tuple[str, ...]:
    """Regions from a spec: comma list of region names, ISO3 prefixes (IND) or boxes.json groups (INDIA).

    Only regions with expanded_boxes tiles AND a local AE raster are returned.
    """
    boxes = json.loads((expanded_boxes_dir(paths) / "boxes.json").read_text())
    picked: list[str] = []
    for tok in (t.strip() for t in spec.split(",") if t.strip()):
        if tok in boxes:
            picked.append(tok)
        else:
            hits = [r for r, b in boxes.items() if b.get("group") == tok or r.split("_", 1)[0] == tok]
            if not hits:
                raise ValueError(f"'{tok}' matches no region, ISO3 prefix or group in boxes.json")
            picked.extend(hits)
    out = []
    for r in sorted(set(picked)):
        from ae_landuse.eval import chip_source

        have_tiles = (expanded_boxes_dir(paths) / "tiles" / f"{r}.parquet").exists()
        have_ae = chip_source.has_inputs(paths, r)
        if have_tiles and have_ae:
            out.append(r)
        else:
            print(f"[target_cohort] skipping {r}: tiles={have_tiles} ae_raster={have_ae}", flush=True)
    if not out:
        raise ValueError(f"No usable regions for '{spec}'")
    return tuple(out)


@dataclass(frozen=True)
class TargetCohortConfig:
    name: str  # e.g. "target_IND"
    regions: tuple[str, ...]
    version: str = "v1"
    val_frac: float = 0.2
    block_m: float = 2000.0
    margin_m: float = DEFAULT_MARGIN_M
    salt: str = "ae_landuse_target_split"
    # "" = expanded_boxes tile tables (target domains). A preprocessing run dir = its checkpoints/<region>.parquet
    # (source domains, e.g. the US training tiles, for within-source leave-one-region-out evaluation).
    tiles_source: str = ""
    paths: PathsConfig = field(default_factory=lambda: PathsConfig().resolved())

    @property
    def dir(self) -> Path:
        return cohorts_root(self.paths) / f"{self.name}_{self.version}"

    def spec(self) -> dict:
        d = asdict(self)
        d.pop("paths")
        if not self.tiles_source:
            d.pop("tiles_source")  # keeps the spec (and frozen-cohort check) of pre-existing cohorts unchanged
        d["regions"] = list(self.regions)
        return d

    def tiles_path(self, region: str) -> Path:
        if self.tiles_source:
            return Path(self.tiles_source) / "checkpoints" / f"{region}.parquet"
        return expanded_boxes_dir(self.paths) / "tiles" / f"{region}.parquet"


def _prep_tiles(cfg: "TargetCohortConfig", region: str) -> pd.DataFrame:
    """Label columns from a preprocessing checkpoint; GHSL SMOD sampled at the tile centres (UTM of the AE raster)."""
    from ae_landuse.ghsl.smod import SMODTagger

    t = pd.read_parquet(cfg.tiles_path(region), columns=["utm_x", "utm_y", "tc", "tr", "tn", "bal"])
    t.insert(0, "region", region)
    with rasterio.open(cfg.paths.ae_rasters_dir / f"{region}.tif") as src:
        crs = src.crs.to_string()
    code, l1, l2 = SMODTagger().tag_points(t["utm_x"].to_numpy(), t["utm_y"].to_numpy(), src_crs=crs)
    return t.assign(smod_code=code, smod_l1=l1, smod_l2=l2)[LABEL_COLS]


def tile_id(region: pd.Series, utm_x: pd.Series, utm_y: pd.Series) -> pd.Series:
    return region.astype(str) + "_" + utm_x.round().astype(np.int64).astype(str) + "_" + utm_y.round().astype(np.int64).astype(str)


def _block_rank(salt: str, region: str, bx: np.ndarray, by: np.ndarray) -> np.ndarray:
    """Deterministic pseudo-random key per block (blake2b over salt/region/block coords)."""
    keys = np.empty(len(bx), dtype=np.uint64)
    for i, (x, y) in enumerate(zip(bx.tolist(), by.tolist())):
        h = hashlib.blake2b(f"{salt}|{region}|{x}|{y}".encode(), digest_size=8).digest()
        keys[i] = np.frombuffer(h, dtype=np.uint64)[0]
    return keys


def _eligible_tiles(cfg: TargetCohortConfig, region: str) -> pd.DataFrame:
    """Balanced res/nres tiles with full model context and a valid AE centre pixel.

    Raster regions: tile >= margin_m inside the raster. Chipped regions (sparse eval-only boxes): every tile
    is >= chips.MARGIN_M (300 m >= margin_m) inside its own chip by construction; all chips must be fetched.
    In both cases tiles whose own AE pixel is nodata (sea / AEF gaps) are excluded (0 such tiles in IND).
    """
    from ae_landuse.eval import chip_source
    from ae_landuse.fetch import chips as C

    tiles = _prep_tiles(cfg, region) if cfg.tiles_source else pd.read_parquet(cfg.tiles_path(region), columns=LABEL_COLS)
    tiles = tiles[tiles["bal"] & tiles["tc"].isin(CLASSES_2WAY)]
    if chip_source.is_chipped(cfg.paths, region):
        miss = chip_source.missing_chips(cfg.paths, region)
        if any(miss.values()):
            raise RuntimeError(f"{region}: chips not fetched yet {miss}")
        if C.MARGIN_M < cfg.margin_m:
            raise ValueError("chip margin smaller than cohort margin")
        tiles = tiles.assign(chip_id=C.chip_of_tiles(tiles, region).to_numpy())
    else:
        with rasterio.open(cfg.paths.ae_rasters_dir / f"{region}.tif") as src:
            b = src.bounds
        m = cfg.margin_m
        inside = (tiles["utm_x"] > b.left + m) & (tiles["utm_x"] < b.right - m) & (tiles["utm_y"] > b.bottom + m) & (tiles["utm_y"] < b.top - m)
        tiles = tiles[inside]
    tiles = tiles.drop(columns=["bal"]).reset_index(drop=True)
    return tiles[chip_source.centre_ae_valid(cfg.paths, region, tiles)].reset_index(drop=True)


def split_region(cfg: TargetCohortConfig, tiles: pd.DataFrame, region: str) -> pd.DataFrame:
    bx = np.floor(tiles["utm_x"].to_numpy() / cfg.block_m).astype(np.int64)
    by = np.floor(tiles["utm_y"].to_numpy() / cfg.block_m).astype(np.int64)
    blocks = pd.DataFrame({"bx": bx, "by": by}).value_counts().rename("n").reset_index()
    blocks["key"] = _block_rank(cfg.salt, region, blocks["bx"].to_numpy(), blocks["by"].to_numpy())
    blocks = blocks.sort_values(["key", "bx", "by"]).reset_index(drop=True)
    target = cfg.val_frac * len(tiles)
    # Take blocks in hash order while the cumulative count stays closest to the target share.
    cum = blocks["n"].cumsum().to_numpy()
    k = int(np.argmin(np.abs(np.concatenate([[0], cum]) - target)))
    blocks["split"] = np.where(np.arange(len(blocks)) < k, "val", "test")
    out = tiles.assign(block_x=bx, block_y=by).merge(
        blocks[["bx", "by", "split"]].rename(columns={"bx": "block_x", "by": "block_y"}), on=["block_x", "block_y"], how="left")
    out.insert(0, "tile_id", tile_id(out["region"], out["utm_x"], out["utm_y"]))
    return out


def build(cfg: TargetCohortConfig, overwrite: bool = False) -> Path:
    """Build (or verify) the frozen cohort. Writes cohort.parquet, val_ids.parquet, test_ids.parquet, meta.json."""
    parts = []
    for region in cfg.regions:
        tiles = _eligible_tiles(cfg, region)
        if len(tiles) == 0:
            raise ValueError(f"{region}: no eligible tiles inside the AE raster")
        parts.append(split_region(cfg, tiles, region))
    cohort = pd.concat(parts, ignore_index=True)
    cohort = cohort.sort_values(["region", "utm_y", "utm_x"], ascending=[True, False, True]).reset_index(drop=True)
    if cohort["tile_id"].duplicated().any():
        raise ValueError("duplicate tile_id in cohort")
    digest = hashlib.sha256(pd.util.hash_pandas_object(cohort[["tile_id", "split"]], index=False).to_numpy().tobytes()).hexdigest()

    d = cfg.dir
    meta_path = d / "meta.json"
    if meta_path.exists() and not overwrite:
        old = json.loads(meta_path.read_text())
        if old.get("digest") != digest or old.get("spec") != cfg.spec():
            raise RuntimeError(
                f"Frozen cohort {d} differs from a rebuild (digest {old.get('digest')} vs {digest}). "
                "Cohorts are immutable: bump --version for a new protocol instead of overwriting.")
        return d

    d.mkdir(parents=True, exist_ok=True)
    for name, frame in {
        "cohort": cohort,
        "val_ids": cohort.loc[cohort["split"] == "val", ["tile_id", "region", "utm_x", "utm_y", "tc"]],
        "test_ids": cohort.loc[cohort["split"] == "test", ["tile_id", "region", "utm_x", "utm_y", "tc"]],
    }.items():
        tmp = d / f"{name}.tmp.parquet"
        frame.to_parquet(tmp, index=False)
        tmp.replace(d / f"{name}.parquet")
    per_region = (cohort.groupby(["region", "split", "tc"]).size().unstack(["split", "tc"], fill_value=0))
    per_region.columns = [f"{s}_{c}" for s, c in per_region.columns]
    atomic_write_json(meta_path, {
        "spec": cfg.spec(), "digest": digest, "created_at": utc_now(), "n": len(cohort),
        "n_val": int((cohort["split"] == "val").sum()), "n_test": int((cohort["split"] == "test").sum()),
        "n_blocks_val": int(cohort.loc[cohort.split == "val", ["region", "block_x", "block_y"]].drop_duplicates().shape[0]),
        "n_blocks_test": int(cohort.loc[cohort.split == "test", ["region", "block_x", "block_y"]].drop_duplicates().shape[0]),
        "per_region": per_region.reset_index().to_dict(orient="records"),
        "source_tiles": str(cfg.tiles_path("<region>").parent),
    })
    return d


def load(cohort_dir: Path, split: str | None = None) -> pd.DataFrame:
    df = pd.read_parquet(Path(cohort_dir) / "cohort.parquet")
    return df if split is None else df[df["split"] == split].reset_index(drop=True)


def load_meta(cohort_dir: Path) -> dict:
    return json.loads((Path(cohort_dir) / "meta.json").read_text())
