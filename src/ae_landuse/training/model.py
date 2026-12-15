"""FootprintViTFusion: 16x16 embedding patch ViT + late fusion of AE mean and side features (S2 + optional rings)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FootprintViTFusion(nn.Module):
    """ViT over a (in_bands + 1 mask)-channel 16x16 grid with late fusion of AE mean (64) + side vector."""

    def __init__(
        self,
        side_dim: int,
        out_dim: int = 2,
        emb_dim: int = 128,
        grid_size: int = 16,
        patch_size: int = 4,
        depth: int = 4,
        heads: int = 4,
        dropout: float = 0.1,
        in_bands: int = 64,
    ) -> None:
        super().__init__()
        if grid_size % patch_size != 0:
            raise ValueError(f"grid_size={grid_size} must be divisible by patch_size={patch_size}")
        self.patch_size = patch_size
        self.n_patches = (grid_size // patch_size) ** 2

        self.proj = nn.Conv2d(in_bands + 1, emb_dim, kernel_size=patch_size, stride=patch_size)
        self.cls = nn.Parameter(torch.zeros(1, 1, emb_dim))
        self.pos = nn.Parameter(torch.zeros(1, 1 + self.n_patches, emb_dim))

        enc_layer = nn.TransformerEncoderLayer(
            d_model=emb_dim,
            nhead=heads,
            dim_feedforward=emb_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=depth)
        self.norm = nn.LayerNorm(emb_dim)
        self.head = nn.Sequential(
            nn.Linear(emb_dim + 64 + side_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, out_dim),
        )
        nn.init.trunc_normal_(self.cls, std=0.02)
        nn.init.trunc_normal_(self.pos, std=0.02)

    def encode_grid(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        mask = x[:, -1:, :, :]
        tokens = self.proj(x).flatten(2).transpose(1, 2)
        pmask = F.avg_pool2d(mask, self.patch_size, self.patch_size).flatten(1)
        cls_tok = self.cls.expand(batch_size, -1, -1)
        h = torch.cat([cls_tok, tokens], dim=1) + self.pos
        kpm = torch.cat(
            [torch.zeros(batch_size, 1, device=x.device, dtype=torch.bool), pmask < 1e-6],
            dim=1,
        )
        h = self.encoder(h, src_key_padding_mask=kpm)
        return self.norm(h[:, 0])

    def forward(self, grid: torch.Tensor, ae_mean: torch.Tensor, side: torch.Tensor) -> torch.Tensor:
        z = self.encode_grid(grid)
        return self.head(torch.cat([z, ae_mean, side], dim=1))
