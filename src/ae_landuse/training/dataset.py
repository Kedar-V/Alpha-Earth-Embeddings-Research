"""GPU-resident int8 AlphaEarth raster cache with on-the-fly patch gathering and optional footprint masks."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn.functional as F

from ae_landuse.config import Level


class RasterPatchCache:
    """Stores padded int8 AE rasters (and optional bid rasters) on a target device for fast patch gathers."""

    def __init__(
        self,
        regions: tuple[str, ...],
        ae_rasters_dir: Path,
        level: Level,
        device: torch.device,
        bid_dir: Path | None = None,
        pad_px: int = 8,
    ) -> None:
        self.level = level
        self.device = device
        self.pad_px = pad_px
        self.offsets = torch.arange(-7, 9, device=device)
        self.boxes: dict[str, tuple[torch.Tensor, torch.Tensor | None, object]] = {}

        for reg in regions:
            with rasterio.open(Path(ae_rasters_dir) / f"{reg}.tif") as src:
                raw = src.read()  # (64, H, W) int8
                transform = src.transform
            raw_t = torch.from_numpy(raw).to(device=device)
            raw_pad = F.pad(raw_t, (pad_px, pad_px, pad_px, pad_px), value=-128)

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

    @staticmethod
    def _dequantize_gpu(raw_int8: torch.Tensor) -> torch.Tensor:
        v = raw_int8.float()
        return ((v / 127.5) ** 2) * torch.sign(v)

    def gather(
        self,
        idx: torch.Tensor,
        d_r: torch.Tensor,
        d_c: torch.Tensor,
        d_b: torch.Tensor,
        regs_np: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather (B, 65, 16, 16) float32 patches for global indices `idx`."""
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
            r = d_r[ii][:, None, None] + self.pad_px + self.offsets[None, :, None]
            c = d_c[ii][:, None, None] + self.pad_px + self.offsets[None, None, :]
            ae = self._dequantize_gpu(raw_pad[:, r, c].permute(1, 0, 2, 3))
            if self.level == "footprint" and bid_pad is not None:
                mk = (bid_pad[r, c] == d_b[ii][:, None, None]).float().unsqueeze(1)
            else:
                mk = torch.ones((len(ii), 1, 16, 16), device=self.device, dtype=torch.float32)
            out_i.append(ii)
            out_x.append(torch.cat([ae, mk], dim=1))

        all_i = torch.cat(out_i)
        all_x = torch.cat(out_x)
        order = torch.argsort(all_i)
        return all_i[order], all_x[order]
