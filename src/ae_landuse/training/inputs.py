"""ViT patch input pipeline: deterministic preprocessing and training-time augmentation.

InputSpec   how int8 embedding patches become the ViT input. Part of the model: saved in model.pt ("input") and
            reapplied unchanged by fine-tuning and evaluation. Models saved before the option load as InputSpec().
              bands        patch channels (64, or 128 = both OlmoEarth Matryoshka blocks; see embeddings.layers)
              pixel_norm   "l2": every pixel vector scaled to unit length (removes per-region length shifts)
              mask_nodata  nodata pixels (-128) zeroed and dropped from the patch mask instead of read as ~ -1
AugmentSpec what training perturbs. Label-preserving because targets are whole-tile fractions:
              dihedral      one of 8 flips / quarter turns of patch + mask per sample
              shift_px      patch window moved by up to +-shift_px pixels per axis (the 10 x 10 px tile stays inside)
              side_dropout  per-sample probability of zeroing the standardised side vector (S2 + rings) = its mean
              years         extra annual layers; each sample's patch comes from a year drawn uniformly with the base
                            year. Centre-pixel bands and rings stay base-year (they are precomputed tables).

PatchDecoder applies an InputSpec to gathered int8 patches (used by every patch cache); Augmenter draws the
per-sample Jitter (shift, year) consumed by the caches' gather and applies the in-place augmentations after it.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch

PIXEL_NORMS = ("none", "l2")
MAX_SHIFT_PX = 4  # tiles sit >= 30 px inside rasters (300 m margin) and chips; gathers also clamp to the padded array
NODATA = -128  # int8 nodata of every embedding source (EmbeddingSpec.nodata)


@dataclass(frozen=True)
class InputSpec:
    bands: int = 64
    pixel_norm: str = "none"
    mask_nodata: bool = False

    def __post_init__(self) -> None:
        if self.pixel_norm not in PIXEL_NORMS:
            raise ValueError(f"pixel_norm must be one of {PIXEL_NORMS}, got {self.pixel_norm!r}")

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "InputSpec":
        return cls(**payload.get("input", {}))

    def is_default(self) -> bool:
        return self == InputSpec()


@dataclass(frozen=True)
class AugmentSpec:
    dihedral: bool = False
    shift_px: int = 0
    side_dropout: float = 0.0
    years: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not 0 <= self.shift_px <= MAX_SHIFT_PX:
            raise ValueError(f"shift_px must be in [0, {MAX_SHIFT_PX}], got {self.shift_px}")
        if not 0.0 <= self.side_dropout < 1.0:
            raise ValueError(f"side_dropout must be in [0, 1), got {self.side_dropout}")

    def is_default(self) -> bool:
        return self == AugmentSpec()

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "years": list(self.years)}


class PatchDecoder:
    """int8 (B, C, 16, 16) patch + float (B, 1, 16, 16) mask -> float (B, C + 1, 16, 16) ViT input."""

    def __init__(self, spec: InputSpec = InputSpec()) -> None:
        self.spec = spec

    def __call__(self, raw: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        v = raw.float()
        x = ((v / 127.5) ** 2) * torch.sign(v)  # signed-square dequantisation published by both sources
        if self.spec.mask_nodata:
            valid = (raw != NODATA).all(1, keepdim=True).float()
            x, mask = x * valid, mask * valid
        if self.spec.pixel_norm == "l2":
            x = x / x.norm(dim=1, keepdim=True).clamp_min(1e-6)
        return torch.cat([x, mask], dim=1)


@dataclass
class Jitter:
    """Per-sample gather offsets, aligned with the index tensor passed to `gather` (None = no offset)."""
    dr: torch.Tensor | None = None  # (B,) int64 row shift
    dc: torch.Tensor | None = None  # (B,) int64 column shift
    year: torch.Tensor | None = None  # (B,) int64 index into PatchLayout.years (0 = base year)


def dihedral(x: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Per sample, k in 0..7: k % 4 quarter turns, then a left-right flip when k >= 4."""
    out = torch.empty_like(x)
    for t in range(8):
        m = k == t
        if m.any():
            y = torch.rot90(x[m], t % 4, dims=(2, 3))
            out[m] = torch.flip(y, dims=(3,)) if t >= 4 else y
    return out


class Augmenter:
    """Draws and applies an AugmentSpec with its own seeded CPU generator (state saved with training checkpoints)."""

    def __init__(self, spec: AugmentSpec, device: torch.device, seed: int) -> None:
        self.spec, self.device = spec, device
        self.gen = torch.Generator(device="cpu").manual_seed(seed)

    def _randint(self, lo: int, hi: int, n: int) -> torch.Tensor:
        return torch.randint(lo, hi, (n,), generator=self.gen).to(self.device)

    def jitter(self, n: int) -> Jitter | None:
        s, n_years = self.spec.shift_px, 1 + len(self.spec.years)
        if s == 0 and n_years == 1:
            return None
        return Jitter(dr=self._randint(-s, s + 1, n) if s else None, dc=self._randint(-s, s + 1, n) if s else None,
                      year=self._randint(0, n_years, n) if n_years > 1 else None)

    def __call__(self, x: torch.Tensor, side: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.spec.dihedral:
            x = dihedral(x, self._randint(0, 8, len(x)))
        if self.spec.side_dropout > 0:
            keep = torch.rand(len(side), generator=self.gen).to(self.device) >= self.spec.side_dropout
            side = side * keep[:, None].to(side.dtype)
        return x, side
