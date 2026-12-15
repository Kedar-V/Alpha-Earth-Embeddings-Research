"""Embedding source registry. No imports from ae_landuse.config (config imports this module)."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

ENV_VAR = "AE_LANDUSE_EMBEDDING"
DEFAULT_EMBEDDING = "alphaearth"
MARKER = "embedding.json"


@dataclass(frozen=True)
class EmbeddingSpec:
    name: str          # key used in paths and flags
    label: str         # human-readable
    n_bands: int       # bands the pipeline uses (columns A00..A63)
    raw_subdir: str    # <data_root>/raw/<raw_subdir>/rasters/<region>.tif
    chip_kind: str     # <data_root>/raw/chips/<region>/<chip_kind>/<chip_id>.npy
    year: int          # annual layer (the base year; other years are extra layers, see embeddings.layers)
    nodata: int = -128
    max_bands: int = 64  # dims the source publishes; the ViT patch may use up to this many (blocks of 64)


EMBEDDINGS: dict[str, EmbeddingSpec] = {
    "alphaearth": EmbeddingSpec("alphaearth", "AlphaEarth Foundations (Google), 64 dims", 64, "alphaearth", "ae", 2024),
    # OlmoEarth v1.3 annual embeddings are 128-d Matryoshka; the first 64 dims are a trained standalone embedding.
    "olmoearth": EmbeddingSpec("olmoearth", "OlmoEarth v1.3 (Ai2), first 64 of 128 dims", 64, "olmoearth", "olmoearth", 2024,
                               max_bands=128),
}
_ALIASES = {"ae": "alphaearth", "aef": "alphaearth", "olmo": "olmoearth"}


def get(name: str | None = None) -> EmbeddingSpec:
    """Spec for `name`; None -> AE_LANDUSE_EMBEDDING or the default (alphaearth)."""
    key = (name or os.environ.get(ENV_VAR) or DEFAULT_EMBEDDING).strip().lower()
    key = _ALIASES.get(key, key)
    if key not in EMBEDDINGS:
        raise ValueError(f"unknown embedding {name!r}; choose from {sorted(EMBEDDINGS)} (aliases {sorted(_ALIASES)})")
    return EMBEDDINGS[key]


def current() -> EmbeddingSpec:
    return get(None)


def dequantize(values: np.ndarray) -> np.ndarray:
    """int8 -> float32. Both sources publish the same signed-square quantisation: (|q| / 127.5)^2 * sign(q).

    Nodata (-128) is not special-cased, exactly as in the existing AlphaEarth path, so both sources are treated alike.
    """
    v = values.astype(np.float32)
    return ((v / 127.5) ** 2) * np.sign(v)


def write_marker(directory: Path, name: str, **extra) -> None:
    p = Path(directory) / MARKER
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps({**asdict(get(name)), **extra}, indent=1, default=str))
    tmp.replace(p)


def marker_embedding(directory: Path) -> str:
    """Embedding recorded for a directory of derived tables; directories without a marker predate the option."""
    p = Path(directory) / MARKER
    return json.loads(p.read_text())["name"] if p.exists() else DEFAULT_EMBEDDING


def check_same(what: str, found: str | None, expected: str | None = None) -> None:
    exp, got = get(expected).name, get(found or DEFAULT_EMBEDDING).name
    if exp != got:
        raise SystemExit(f"{what} was built with embedding {got!r} but this run uses {exp!r} "
                         f"(set --embedding / {ENV_VAR} consistently)")
