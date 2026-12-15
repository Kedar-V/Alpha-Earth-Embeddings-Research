"""Batched FootprintViTFusion (tile or footprint level) inference over feature tables, shared by training-time
validation and final target-domain evaluation."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from ae_landuse.config import AE_BANDS, PathsConfig, TrainConfig
from ae_landuse.embeddings.layers import PatchLayout
from ae_landuse.training.dataset import RasterPatchCache
from ae_landuse.training.inputs import InputSpec, Jitter, PatchDecoder
from ae_landuse.training.model import FootprintViTFusion


def build_net(side_dim: int, tcfg: TrainConfig, device: torch.device, in_bands: int = 64) -> FootprintViTFusion:
    return FootprintViTFusion(side_dim=side_dim, emb_dim=tcfg.emb_dim, patch_size=tcfg.patch_size,
                              depth=tcfg.depth, heads=tcfg.heads, dropout=tcfg.dropout, in_bands=in_bands).to(device)


def load_net(payload: dict[str, Any], tcfg: TrainConfig, device: torch.device) -> FootprintViTFusion:
    net = build_net(int(payload["side_dim"]), tcfg, device, in_bands=InputSpec.from_payload(payload).bands)
    net.load_state_dict({k: v.to(device) for k, v in payload["model"].items()})
    net.eval()
    return net


AE_MODES = ("centre", "masked_mean")


def ae_passthrough(x: torch.Tensor, sa_batch: torch.Tensor, mode: str = "centre",
                   stats: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
    """AE vector fed straight to the head (bypassing the ViT).

    centre      : the tile pixel's 64 AE bands (pre-normalised `sa`), the original design.
    masked_mean : mean of the dequantised AE over the patch pixels where the mask is 1 (the tile's own building at
                  footprint level, the whole 160 m window at tile level); the tile pixel if the mask is empty.
                  Normalised with `stats` = (mu, sd) estimated on the training set.
    """
    if mode == "centre":
        return sa_batch
    if mode != "masked_mean" or stats is None:
        raise ValueError(f"bad ae passthrough mode {mode!r} (stats given: {stats is not None})")
    ae, mk = x[:, :64], x[:, -1:]  # first 64 patch bands (the standalone Matryoshka prefix for 128-d inputs)
    s = mk.sum((2, 3))
    m = (ae * mk).sum((2, 3)) / s.clamp_min(1.0)
    m = torch.where(s > 0, m, ae[:, :, 7, 7])  # (7, 7) = tile pixel (patch offsets -7..+8)
    return (m - stats[0]) / stats[1]


class ChipPatchCache:
    """GPU patch gather for chipped regions: all chips of the regions stacked as (n_chips, years, C, S, S) int8.

    Same `build_geo_index` / `gather` interface as RasterPatchCache (tile level). Tiles are >= 300 m inside
    their chip, so the 16 x 16 patch (-7..+8 px, plus any jitter shift) never needs padding.
    """

    def __init__(self, regions: tuple[str, ...], paths, device: torch.device, bid_dir: Path | None = None,
                 layout: PatchLayout | None = None, decoder: PatchDecoder | None = None) -> None:
        from ae_landuse.eval import chip_source

        self.device = device
        self.paths = paths
        self.decoder = decoder or PatchDecoder()
        self.footprint = bid_dir is not None  # mask = pixels of the tile's own building (<bid_dir>/<region>_bidchips.npy)
        self._bidx: torch.Tensor | None = None
        self.offsets = torch.arange(-7, 9, device=device)
        self.meta: dict[str, pd.DataFrame] = {}
        self.base: dict[str, int] = {}
        layers = (layout or PatchLayout.for_input(paths)).layers()
        stacks, bids = [], []
        n = 0
        for reg in regions:
            meta = chip_source.chip_meta(paths, reg)
            self.meta[reg], self.base[reg] = meta, n
            # (chips, years, blocks * 64, S, S): blocks concatenated on channels, years stacked
            stacks.append(np.stack([np.stack([np.concatenate([chip_source.load_chip(paths, reg, c, lay.chip_kind(paths))
                                                              for lay in blocks]) for blocks in layers])
                                    for c in meta.chip_id]))
            if self.footprint:
                bids.append(np.load(Path(bid_dir) / f"{reg}_bidchips.npy"))
                if bids[-1].shape[0] != len(meta):
                    raise ValueError(f"{reg}: bid chips {bids[-1].shape} do not match {len(meta)} chips")
            n += len(meta)
        self.raw = torch.from_numpy(np.concatenate(stacks)).to(device)  # (N, Y, C, S, S)
        self.bid = torch.from_numpy(np.concatenate(bids)).to(device) if self.footprint else None  # (N, S, S) int32

    @property
    def n_years(self) -> int:
        return self.raw.shape[1]

    def build_geo_index(self, df: pd.DataFrame):
        from ae_landuse.eval import chip_source

        ci = np.empty(len(df), dtype=np.int64)
        rr = np.empty(len(df), dtype=np.int64)
        cc = np.empty(len(df), dtype=np.int64)
        regs = df["region"].to_numpy()
        for reg, meta in self.meta.items():
            m = regs == reg
            if m.any():
                j, r, c = chip_source.locate(meta, df.loc[m], reg)
                ci[m], rr[m], cc[m] = j + self.base[reg], r, c
        S = self.raw.shape[-1]
        if (rr < 7).any() or (cc < 7).any() or (rr > S - 9).any() or (cc > S - 9).any():
            raise RuntimeError("tile too close to its chip border for a 16 x 16 patch")
        t = lambda a: torch.from_numpy(a).to(self.device)  # noqa: E731
        if self.footprint:
            self._bidx = t(df["bidx"].to_numpy(np.int64))
        return t(rr), t(cc), t(ci), regs

    def gather(self, idx, d_r, d_c, d_b, regs_np, jitter: Jitter | None = None):
        """(idx, (B, C + 1, 16, 16)) in `idx` order; d_b carries the chip index. Mask: all ones (tile level) or the
        tile's own building pixels (footprint level). `jitter` shifts windows / picks the year layer per sample."""
        S = self.raw.shape[-1]
        r0, c0 = d_r[idx], d_c[idx]
        if jitter is not None and jitter.dr is not None:
            r0, c0 = r0 + jitter.dr, c0 + jitter.dc
        r = (r0[:, None, None] + self.offsets[None, :, None]).clamp(0, S - 1)
        c = (c0[:, None, None] + self.offsets[None, None, :]).clamp(0, S - 1)
        ch = d_b[idx][:, None, None]
        yr = (jitter.year if jitter is not None and jitter.year is not None else torch.zeros_like(idx))[:, None, None]
        raw = self.raw[ch, yr, :, r, c].permute(0, 3, 1, 2)  # (B, C, 16, 16)
        if self.footprint:
            mk = (self.bid[ch, r, c] == self._bidx[idx][:, None, None].int()).float().unsqueeze(1)
        else:
            mk = torch.ones((len(idx), 1, 16, 16), device=self.device, dtype=torch.float32)
        return idx, self.decoder(raw, mk)


def raster_layer_dirs(paths: PathsConfig, layout: PatchLayout, use_npy: bool) -> list[list[tuple[Path, Path | None]]]:
    """[year][block] -> (rasters dir, npy cache dir or None) for RasterPatchCache."""
    return [[(lay.rasters_dir(paths), lay.npy_dir(paths) if use_npy else None) for lay in blocks]
            for blocks in layout.layers()]


class TilePredictor:
    """GPU-resident inputs for a fixed feature table: patch cache, normalised side features, labels.

    input_spec: the model's patch preprocessing (InputSpec.from_payload). years: extra annual layers held in the patch
    cache (training-time year jitter, or test-time averaging with tta=True); predict() uses the base year otherwise.
    """

    def __init__(self, df: pd.DataFrame, side_columns: tuple[str, ...], norm: dict[str, np.ndarray],
                 ae_rasters_dir: Path, device: torch.device, pad_px: int = 8, raw_npy_dir: Path | None = None,
                 level: str = "tile", bid_dir: Path | None = None, ae_mode: str = "centre",
                 ae_stats: tuple[np.ndarray, np.ndarray] | None = None, input_spec: InputSpec = InputSpec(),
                 years: tuple[int, ...] = (), tta: bool = False) -> None:
        self.device = device
        self.n = len(df)
        self.tta = tta
        self.ae_mode = ae_mode
        self.ae_stats = (tuple(torch.as_tensor(np.asarray(v), dtype=torch.float32, device=device) for v in ae_stats)
                         if ae_stats is not None else None)
        regions = tuple(sorted(df["region"].unique()))
        from ae_landuse.config import PathsConfig
        from ae_landuse.eval import chip_source

        paths = PathsConfig().resolved()
        if Path(ae_rasters_dir).resolve() != paths.ae_rasters_dir:  # raster and chip inputs must be one embedding
            raise ValueError(f"ae_rasters_dir {ae_rasters_dir} is not the {paths.embedding} raster dir {paths.ae_rasters_dir}")
        if level == "footprint" and (bid_dir is None or "bidx" not in df.columns):
            raise ValueError("footprint level needs bid_dir and a bidx column")
        bid_dir = bid_dir if level == "footprint" else None
        layout = PatchLayout.for_input(paths, input_spec.bands, tuple(years))
        decoder = PatchDecoder(input_spec)
        chipped = [chip_source.is_chipped(paths, r) for r in regions]
        if all(chipped):
            self.cache = ChipPatchCache(regions, paths, device, bid_dir=bid_dir, layout=layout, decoder=decoder)
        elif not any(chipped):
            self.cache = RasterPatchCache(regions=regions, ae_rasters_dir=ae_rasters_dir, level=level, device=device,
                                          bid_dir=bid_dir, pad_px=pad_px, decoder=decoder,
                                          layer_dirs=raster_layer_dirs(paths, layout, raw_npy_dir is not None))
        else:
            raise ValueError("mixing chipped and raster regions in one TilePredictor is not supported")
        self.d_r, self.d_c, self.d_b, self.regs_np = self.cache.build_geo_index(df)
        side_ae = df[list(AE_BANDS)].to_numpy(np.float32)
        side_extra = np.nan_to_num(df[list(side_columns)].to_numpy(np.float32))
        if side_extra.shape[1] != len(norm["mu_s"]):
            raise ValueError(f"side_dim {side_extra.shape[1]} != normaliser {len(norm['mu_s'])}")
        self.sa = torch.from_numpy((side_ae - norm["mu_a"]) / norm["sd_a"]).to(device)
        self.ss = torch.from_numpy((side_extra - norm["mu_s"]) / norm["sd_s"]).to(device)
        self.is_res = torch.from_numpy((df["tc"] == "res").to_numpy()).to(device) if "tc" in df else None
        self.tr = torch.from_numpy(df["tr"].to_numpy(np.float32)).to(device) if "tr" in df else None
        self.tn = torch.from_numpy(df["tn"].to_numpy(np.float32)).to(device) if "tn" in df else None

    @torch.no_grad()
    def predict(self, net: torch.nn.Module, batch_size: int = 2048) -> tuple[torch.Tensor, torch.Tensor]:
        """(pr, pn) float32 tensors on `device`, in table row order (mean over the cached years when tta=True)."""
        was_training = net.training
        net.eval()
        pr = torch.full((self.n,), float("nan"), device=self.device)
        pn = torch.full((self.n,), float("nan"), device=self.device)
        idx_all = torch.arange(self.n, device=self.device)
        years = range(self.cache.n_years) if self.tta else range(1)
        for b in range(0, self.n, batch_size):
            idx = idx_all[b : b + batch_size]
            acc = None
            for y in years:
                jit = Jitter(year=torch.full_like(idx, y)) if y else None
                ii, x = self.cache.gather(idx, self.d_r, self.d_c, self.d_b, self.regs_np, jitter=jit)
                o = net(x, ae_passthrough(x, self.sa[ii], self.ae_mode, self.ae_stats), self.ss[ii]).float()
                acc = o if acc is None else acc + o
            o = acc / len(years)
            pr[ii], pn[ii] = o[:, 0], o[:, 1]
        if was_training:
            net.train()
        if torch.isnan(pr).any() or torch.isnan(pn).any():
            raise RuntimeError(f"{int(torch.isnan(pr).sum())} tiles without a prediction")
        return pr, pn
