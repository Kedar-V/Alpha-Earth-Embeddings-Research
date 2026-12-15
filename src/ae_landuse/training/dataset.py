"""GPU-resident int8 embedding raster cache with on-the-fly patch gathering and optional footprint masks."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn.functional as F

from ae_landuse.config import Level
from ae_landuse.training.inputs import Jitter, PatchDecoder


def write_raw_npy_cache(regions: tuple[str, ...], ae_rasters_dir: Path, raw_npy_dir: Path) -> None:
    """Decode each AE GeoTIFF once to `<raw_npy_dir>/<region>.npy` (int8), atomically; existing files are kept.

    Lets many DDP ranks memory-map the same cube instead of each decompressing the GeoTIFF.
    """
    raw_npy_dir = Path(raw_npy_dir)
    raw_npy_dir.mkdir(parents=True, exist_ok=True)
    for reg in regions:
        dst = raw_npy_dir / f"{reg}.npy"
        src_tif = Path(ae_rasters_dir) / f"{reg}.tif"
        if dst.exists() and dst.stat().st_mtime >= src_tif.stat().st_mtime:
            continue
        with rasterio.open(src_tif) as src:
            raw = src.read()
        tmp = dst.with_name(f"{reg}.tmp.npy")
        np.save(tmp, raw)
        tmp.replace(dst)


class RasterPatchCache:
    """Stores padded int8 embedding rasters (and optional bid rasters) on a target device for fast patch gathers.

    `layer_dirs[year][block] = (rasters_dir, npy_dir | None)` (see embeddings.layers.PatchLayout): every region is held
    as one (years, 64 * blocks, H, W) int8 cube. Default: the single base layer in `ae_rasters_dir` / `raw_npy_dir`.
    `decoder` turns gathered int8 patches into the ViT input (default: dequantise only, the original behaviour).
    """

    def __init__(
        self,
        regions: tuple[str, ...],
        ae_rasters_dir: Path,
        level: Level,
        device: torch.device,
        bid_dir: Path | None = None,
        pad_px: int = 8,
        raw_npy_dir: Path | None = None,
        layer_dirs: list[list[tuple[Path, Path | None]]] | None = None,
        decoder: PatchDecoder | None = None,
    ) -> None:
        self.level = level
        self.device = device
        self.pad_px = pad_px
        self.decoder = decoder or PatchDecoder()
        self.offsets = torch.arange(-7, 9, device=device)
        self.boxes: dict[str, tuple[torch.Tensor, torch.Tensor | None, object]] = {}
        layer_dirs = layer_dirs or [[(Path(ae_rasters_dir), raw_npy_dir)]]

        for reg in regions:
            with rasterio.open(Path(layer_dirs[0][0][0]) / f"{reg}.tif") as src:
                transform, bands, H, W = src.transform, src.count, src.height, src.width
            n_years, n_blocks = len(layer_dirs), len(layer_dirs[0])
            raw_pad = torch.full((n_years, bands * n_blocks, H + 2 * pad_px, W + 2 * pad_px), -128,
                                 dtype=torch.int8, device=device)
            for y, blocks in enumerate(layer_dirs):
                for b, (rdir, ndir) in enumerate(blocks):
                    raw = _read_layer(Path(rdir), ndir, reg, (bands, H, W))
                    raw_pad[y, b * bands:(b + 1) * bands, pad_px:pad_px + H, pad_px:pad_px + W] = torch.from_numpy(
                        np.ascontiguousarray(raw)).to(device)
                    del raw

            bid_pad: torch.Tensor | None = None
            if level == "footprint":
                if bid_dir is None:
                    raise ValueError("bid_dir is required when level='footprint'")
                bid_np = np.load(Path(bid_dir) / f"{reg}_bid.npy")
                bid_t = torch.from_numpy(bid_np).to(device=device)
                bid_pad = F.pad(bid_t, (pad_px, pad_px, pad_px, pad_px), value=-1)

            self.boxes[reg] = (raw_pad, bid_pad, transform)

    def build_geo_index(self, df: pd.DataFrame) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]:
        regs = df["region"].to_numpy()
        rr = np.empty(len(df), dtype=np.int64)
        cc = np.empty(len(df), dtype=np.int64)
        for reg, (_, _, tr) in self.boxes.items():
            m = regs == reg
            if not m.any():
                continue
            cc[m] = ((df["utm_x"].to_numpy()[m] - tr.c) // 10).astype(np.int64)
            rr[m] = ((tr.f - df["utm_y"].to_numpy()[m]) // 10).astype(np.int64)
        bidx_np = df["bidx"].to_numpy(np.int64) if "bidx" in df.columns else np.full(len(df), -1, dtype=np.int64)
        return (
            torch.from_numpy(rr).to(self.device),
            torch.from_numpy(cc).to(self.device),
            torch.from_numpy(bidx_np).to(self.device),
            regs,
        )

    @property
    def n_years(self) -> int:
        return next(iter(self.boxes.values()))[0].shape[0]

    def gather(
        self,
        idx: torch.Tensor,
        d_r: torch.Tensor,
        d_c: torch.Tensor,
        d_b: torch.Tensor,
        regs_np: np.ndarray,
        jitter: Jitter | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather (B, C + 1, 16, 16) float32 patches for global indices `idx`, sorted by index. `jitter` (aligned with
        `idx`) shifts windows and picks the year layer per sample; default = base year, no shift."""
        idx_cpu = idx.cpu().numpy()
        batch_regs = regs_np[idx_cpu]
        out_i: list[torch.Tensor] = []
        out_x: list[torch.Tensor] = []

        for reg, (raw_pad, bid_pad, _) in self.boxes.items():
            m_np = batch_regs == reg
            if not m_np.any():
                continue
            m = torch.from_numpy(m_np).to(self.device)
            ii = idx[m]
            r0, c0 = d_r[ii] + self.pad_px, d_c[ii] + self.pad_px
            if jitter is not None and jitter.dr is not None:
                r0, c0 = r0 + jitter.dr[m], c0 + jitter.dc[m]
            r = (r0[:, None, None] + self.offsets[None, :, None]).clamp(0, raw_pad.shape[2] - 1)
            c = (c0[:, None, None] + self.offsets[None, None, :]).clamp(0, raw_pad.shape[3] - 1)
            yr = jitter.year[m] if jitter is not None and jitter.year is not None else torch.zeros_like(ii)
            raw = raw_pad[yr[:, None, None], :, r, c].permute(0, 3, 1, 2)  # (B, C, 16, 16)
            if self.level == "footprint" and bid_pad is not None:
                mk = (bid_pad[r, c] == d_b[ii][:, None, None]).float().unsqueeze(1)
            else:
                mk = torch.ones((len(ii), 1, 16, 16), device=self.device, dtype=torch.float32)
            out_i.append(ii)
            out_x.append(self.decoder(raw, mk))

        all_i = torch.cat(out_i)
        all_x = torch.cat(out_x)
        order = torch.argsort(all_i)
        return all_i[order], all_x[order]


def _read_layer(rasters_dir: Path, npy_dir: Path | None, region: str, shape: tuple[int, int, int]) -> np.ndarray:
    """One layer's int8 (bands, H, W) cube: the memory-mapped npy cache if present, else the GeoTIFF."""
    tif = rasters_dir / f"{region}.tif"
    if not tif.exists():
        raise FileNotFoundError(f"{tif} missing; fetch this layer with `fetch-embedding --year .. --band-block ..`")
    npy = Path(npy_dir) / f"{region}.npy" if npy_dir is not None else None
    if npy is not None and npy.exists():
        raw = np.load(npy, mmap_mode="r")  # pre-decoded (see write_raw_npy_cache): no GeoTIFF decode
    else:
        with rasterio.open(tif) as src:
            raw = src.read()
    if raw.shape != shape:
        raise ValueError(f"{region}: layer {rasters_dir.name} has shape {raw.shape}, expected {shape} (same grid)")
    return raw
