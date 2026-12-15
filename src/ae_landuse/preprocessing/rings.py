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

    def extract_from_raw(
        self,
        raw: np.ndarray,
        rows: np.ndarray,
        cols: np.ndarray,
        chunk: int = 32768,
        threads: int = 4,
    ) -> pd.DataFrame:
        """Same features as `extract`, computed only at (rows, cols) from the int8 (64, H, W) AEF raster.

        The FFT path runs 384 full-image convolutions over a float64 copy of the whole cube: ~30 GB
        RSS and ~2.5 h per 60x60 km India city on gaia. Here each annulus (lo, hi] is written as
        disc(hi) minus disc(lo) (disc(r) = cells with dist <= r, the same distance rule as
        `build_ring_kernel`), each disc as one horizontal segment per kernel row, and each segment
        sum as two lookups into per-row cumulative sums of the zero-padded band. Equivalent to the
        FFT "same"-mode result (zero padding outside the image for both sums and counts) up to
        float rounding. Bands run on `threads` threads (numpy releases the GIL); extra memory is
        ~1.2 GB per thread for one band plus its row prefix sums.
        """
        from threadpoolctl import threadpool_limits

        with threadpool_limits(limits=1, user_api="blas"):
            return self._extract_from_raw(raw, rows, cols, chunk, threads)

    def _disc_segments(self) -> tuple[list[float], np.ndarray, np.ndarray, np.ndarray]:
        """Row segments (dy, half-width) of every disc needed, with disc membership.

        Returns (radii, seg_dy, seg_w, seg_disc). Asserts disc differences rebuild each ring kernel exactly.
        """
        radii = sorted({float(r) for lo_hi in self.radii_m for r in lo_hi})
        R = max(k.shape[0] for _, k in self._kernels) // 2
        yy, xx = np.mgrid[-R : R + 1, -R : R + 1] * CELL_SIZE_M
        dist = np.hypot(xx, yy)
        seg_dy, seg_w, seg_disc = [], [], []
        masks = {}
        for d_i, r in enumerate(radii):
            m = dist <= r
            masks[r] = m
            for row in range(2 * R + 1):
                nz = np.flatnonzero(m[row])
                if nz.size == 0:
                    continue
                w = int(nz.max() - R)
                assert nz.min() == R - w and nz.size == 2 * w + 1, "disc row is not a centred contiguous segment"
                seg_dy.append(row - R)
                seg_w.append(w)
                seg_disc.append(d_i)
        for (lo, hi), (_, k) in zip(self.radii_m, self._kernels):
            r = k.shape[0] // 2
            rebuilt = (masks[float(hi)] & ~masks[float(lo)])[R - r : R + r + 1, R - r : R + r + 1]
            assert np.array_equal(rebuilt, k.astype(bool)), f"disc decomposition mismatch for ring ({lo}, {hi}]"
        return radii, np.array(seg_dy), np.array(seg_w), np.array(seg_disc)

    def _extract_from_raw(
        self, raw: np.ndarray, rows: np.ndarray, cols: np.ndarray, chunk: int, threads: int
    ) -> pd.DataFrame:
        from concurrent.futures import ThreadPoolExecutor

        from ae_landuse.fetch.alphaearth import dequantize_aef

        n_bands, height, width = raw.shape
        if n_bands != len(AE_BANDS):
            raise ValueError(f"Expected {len(AE_BANDS)} AE bands, got {n_bands}")
        rows = np.asarray(rows, dtype=np.int64)
        cols = np.asarray(cols, dtype=np.int64)
        n = len(rows)
        R = max(k.shape[0] for _, k in self._kernels) // 2
        radii, seg_dy, seg_w, seg_disc = self._disc_segments()
        n_discs, n_seg = len(radii), len(seg_dy)
        # Segment -> disc summing matrix, and disc -> ring differencing matrix (ring = disc(hi) - disc(lo)).
        seg2disc = np.zeros((n_seg, n_discs))
        seg2disc[np.arange(n_seg), seg_disc] = 1.0
        disc2ring = np.zeros((n_discs, len(self.radii_m)))
        for j, (lo, hi) in enumerate(self.radii_m):
            disc2ring[radii.index(float(hi)), j] += 1.0
            disc2ring[radii.index(float(lo)), j] -= 1.0
        seg2ring = seg2disc @ disc2ring  # (n_seg, n_rings)

        # Row prefix sums live on the R-padded image with one leading zero column: P[y, x] = sum(row[:x]).
        hp, wp1 = height + 2 * R, width + 2 * R + 1
        base = (rows + R) * wp1 + (cols + R)  # padded centre, flattened
        off_r = seg_dy * wp1 + seg_w + 1
        off_l = seg_dy * wp1 - seg_w
        starts = list(range(0, n, chunk))

        def ring_sums(prefix_flat: np.ndarray, s: int) -> np.ndarray:
            b0 = base[s : s + chunk, None]
            seg = np.take(prefix_flat, b0 + off_r[None, :]) - np.take(prefix_flat, b0 + off_l[None, :])
            return seg @ seg2ring  # (chunk, n_rings)

        def prefix(img: np.ndarray) -> np.ndarray:
            out = np.zeros((hp, wp1), dtype=np.float64)
            np.cumsum(img, axis=1, out=out[:, 1:])
            return out.ravel()

        # Pixel counts per ring (in-image cells only), identical to rint(fftconvolve(ones, kernel)).
        inside = np.zeros((hp, wp1 - 1), dtype=np.float64)
        inside[R : R + height, R : R + width] = 1.0
        p_in = prefix(inside)
        del inside
        cnt = np.maximum(np.rint(np.vstack([ring_sums(p_in, s) for s in starts])), 1.0)
        del p_in

        # int8 -> float64 lookup table: exactly dequantize_aef(v).astype(float64); code 0 -> 0.0, so
        # zero-padding the int8 band reproduces the FFT path's zero padding.
        lut = dequantize_aef(np.arange(-128, 128, dtype=np.int16).astype(np.int8)).astype(np.float64)
        n_rings = len(self._kernels)
        means = np.empty((n_rings, n, n_bands), dtype=np.float32)
        stds = np.empty((n_rings, n, n_bands), dtype=np.float32)

        def do_band(b: int) -> None:
            x = lut[np.pad(raw[b], R, mode="constant", constant_values=0).astype(np.int16) + 128]
            p1 = prefix(x)
            np.multiply(x, x, out=x)
            p2 = prefix(x)
            del x
            for s in starts:
                s1 = ring_sums(p1, s)
                s2 = ring_sums(p2, s)
                c = cnt[s : s + chunk]
                mu = s1 / c
                means[:, s : s + chunk, b] = mu.T.astype(np.float32)
                stds[:, s : s + chunk, b] = np.sqrt(np.maximum(s2 / c - mu * mu, 0.0)).T.astype(np.float32)

        with ThreadPoolExecutor(max_workers=max(1, threads)) as pool:
            list(pool.map(do_band, range(n_bands)))

        ring_vals: list[np.ndarray] = []
        ring_cols: list[str] = []
        for j, (hi, _) in enumerate(self._kernels):
            ring_vals.extend([means[j], stds[j]])
            ring_cols.extend([f"r{hi}_mean_{a}" for a in AE_BANDS])
            ring_cols.extend([f"r{hi}_std_{a}" for a in AE_BANDS])
        return pd.DataFrame(np.hstack(ring_vals), columns=ring_cols)
