"""FFT-based multi-radius AlphaEarth ring feature extractor (50m, 100m, 200m mean & std)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import fftconvolve

from ae_landuse.config import AE_BANDS, CELL_SIZE_M, RING_RADII_M


def build_ring_kernel(lo_m: float, hi_m: float, cell_m: float = CELL_SIZE_M) -> np.ndarray:
    """Return binary annular kernel for cells with distance in (lo_m, hi_m]."""
    radius = int(np.ceil(hi_m / cell_m))
    yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1] * cell_m
    dist = np.hypot(xx, yy)
    return ((dist > lo_m) & (dist <= hi_m)).astype(np.float64)


class RingFeatureExtractor:
    """Computes per-band mean and std over concentric rings around each tile centre."""

    def __init__(self, radii_m: tuple[tuple[int, int], ...] = RING_RADII_M) -> None:
        self.radii_m = radii_m
        self._kernels = [(hi, build_ring_kernel(lo, hi)) for lo, hi in radii_m]

    def extract(
        self,
        ae_float: np.ndarray,
        rows: np.ndarray,
        cols: np.ndarray,
    ) -> pd.DataFrame:
        """Compute 384 ring features from a dequantized (64, H, W) AE array at (rows, cols)."""
        n_bands, height, width = ae_float.shape
        if n_bands != len(AE_BANDS):
            raise ValueError(f"Expected {len(AE_BANDS)} AE bands, got {n_bands}")

        x = ae_float.astype(np.float64, copy=False)
        ones = np.ones((height, width), dtype=np.float64)
        ring_vals: list[np.ndarray] = []
        ring_cols: list[str] = []

        for hi, kernel in self._kernels:
            cnt = np.maximum(np.rint(fftconvolve(ones, kernel, mode="same"))[rows, cols], 1.0)
            means = np.empty((len(rows), n_bands), dtype=np.float32)
            stds = np.empty((len(rows), n_bands), dtype=np.float32)
            for b in range(n_bands):
                s1 = fftconvolve(x[b], kernel, mode="same")[rows, cols]
                s2 = fftconvolve(x[b] * x[b], kernel, mode="same")[rows, cols]
                mu = s1 / cnt
                means[:, b] = mu.astype(np.float32)
                stds[:, b] = np.sqrt(np.maximum(s2 / cnt - mu * mu, 0.0)).astype(np.float32)
            ring_vals.extend([means, stds])
            ring_cols.extend([f"r{hi}_mean_{a}" for a in AE_BANDS])
            ring_cols.extend([f"r{hi}_std_{a}" for a in AE_BANDS])

        return pd.DataFrame(np.hstack(ring_vals), columns=ring_cols)
