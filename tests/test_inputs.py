"""Patch input pipeline: InputSpec preprocessing, AugmentSpec augmentation, stored layers (years x band blocks)."""
from pathlib import Path

import numpy as np
import pytest
import torch

from ae_landuse.config import PathsConfig, PipelineConfig
from ae_landuse.embeddings import ENV_VAR
from ae_landuse.embeddings.layers import Layer, PatchLayout
from ae_landuse.training.inputs import (Augmenter, AugmentSpec, InputSpec, Jitter, PatchDecoder, dihedral)


def _ref_dequant(v: torch.Tensor) -> torch.Tensor:
    v = v.float()
    return ((v / 127.5) ** 2) * torch.sign(v)


# --------------------------------------------------------------------------- preprocessing
def test_default_decoder_is_the_original_dequantisation():
    raw = torch.randint(-128, 128, (3, 64, 16, 16), dtype=torch.int8)
    mk = torch.ones(3, 1, 16, 16)
    x = PatchDecoder()(raw, mk)
    assert x.shape == (3, 65, 16, 16)
    torch.testing.assert_close(x[:, :64], _ref_dequant(raw))
    torch.testing.assert_close(x[:, 64:], mk)


def test_mask_nodata_and_l2_norm():
    raw = torch.randint(-127, 128, (2, 64, 16, 16), dtype=torch.int8)
    raw[0, :, 3, 4] = -128  # a nodata pixel
    x = PatchDecoder(InputSpec(pixel_norm="l2", mask_nodata=True))(raw, torch.ones(2, 1, 16, 16))
    assert (x[0, :64, 3, 4] == 0).all() and x[0, 64, 3, 4] == 0
    valid = x[:, 64] > 0
    norms = x[:, :64].norm(dim=1)
    torch.testing.assert_close(norms[valid], torch.ones_like(norms[valid]))
    assert int((~valid).sum()) == 1


def test_input_spec_payload_round_trip_and_validation():
    assert InputSpec.from_payload({}) == InputSpec()  # models saved before the option
    s = InputSpec(bands=128, pixel_norm="l2", mask_nodata=True)
    from dataclasses import asdict

    assert InputSpec.from_payload({"input": asdict(s)}) == s
    with pytest.raises(ValueError):
        InputSpec(pixel_norm="zscore")


# --------------------------------------------------------------------------- augmentation
def test_dihedral_gives_eight_distinct_label_preserving_views():
    x = torch.arange(2 * 16 * 16, dtype=torch.float32).reshape(1, 2, 16, 16)
    views = [dihedral(x, torch.tensor([k])) for k in range(8)]
    assert len({v.numpy().tobytes() for v in views}) == 8
    for v in views:  # same pixels per channel, only rearranged
        torch.testing.assert_close(v.sum((2, 3)), x.sum((2, 3)))
        assert sorted(v[0, 0].flatten().tolist()) == sorted(x[0, 0].flatten().tolist())


def test_augmenter_noop_draws_nothing_and_is_deterministic():
    x, side = torch.randn(8, 65, 16, 16), torch.randn(8, 10)
    a = Augmenter(AugmentSpec(), torch.device("cpu"), seed=0)
    assert a.jitter(8) is None
    x2, s2 = a(x, side)
    assert x2 is x and s2 is side
    spec = AugmentSpec(dihedral=True, shift_px=2, side_dropout=0.5, years=(2023,))
    a1, a2 = Augmenter(spec, torch.device("cpu"), 7), Augmenter(spec, torch.device("cpu"), 7)
    j1, j2 = a1.jitter(500), a2.jitter(500)
    assert torch.equal(j1.dr, j2.dr) and torch.equal(j1.year, j2.year)
    assert j1.dr.abs().max() <= 2 and set(j1.year.unique().tolist()) == {0, 1}
    _, s = a1(x.repeat(50, 1, 1, 1), side.repeat(50, 1))
    dropped = (s == 0).all(1).float().mean().item()
    assert 0.35 < dropped < 0.65


def test_augment_spec_bounds():
    with pytest.raises(ValueError):
        AugmentSpec(shift_px=5)
    with pytest.raises(ValueError):
        AugmentSpec(side_dropout=1.0)


# --------------------------------------------------------------------------- layers
def test_layer_paths_keep_the_base_layer_unchanged(monkeypatch, tmp_path):
    monkeypatch.delenv(ENV_VAR, raising=False)
    ol = PathsConfig(root=tmp_path, embedding="olmoearth").resolved()
    base = Layer(2024)
    assert base.rasters_dir(ol) == ol.ae_rasters_dir and base.chip_kind(ol) == "olmoearth"
    assert base.npy_dir(ol) == ol.ae_rasters_dir.parent / "npy_cache"
    ex = Layer(2023, 1)
    assert ex.rasters_dir(ol).name == "rasters__y2023_b1" and ex.chip_kind(ol) == "olmoearth__y2023_b1"
    assert ex.npy_dir(ol).name == "npy_cache__y2023_b1"
    lay = PatchLayout.for_input(ol, 128, (2022, 2025))
    assert lay.years == (2024, 2022, 2025) and lay.bands == 128
    assert [[(l.year, l.block) for l in bl] for bl in lay.layers()][1] == [(2022, 0), (2022, 1)]
    ae = PathsConfig(root=tmp_path).resolved()
    with pytest.raises(ValueError):
        PatchLayout.for_input(ae, 128)  # AlphaEarth publishes 64 dims
    with pytest.raises(ValueError):
        PatchLayout.for_input(ol, 64, (2024,))  # base year is not an extra year


def test_olmoearth_inner_chunk_index():
    from ae_landuse.embeddings.olmoearth import inner_index

    assert inner_index(0, 3, 5) == 3 * 8 + 5  # dims 0..63: the original position
    assert inner_index(1, 3, 5) == 64 + 3 * 8 + 5  # dims 64..127 follow in C order (time, band, y, x)


def test_use_s2_drops_only_the_s2_columns(tmp_path):
    from ae_landuse.training.full_train import train_cache_dir

    paths = PathsConfig(root=tmp_path).resolved()
    on, off = PipelineConfig(paths=paths), PipelineConfig(paths=paths, use_s2=False)
    assert set(on.side_columns) - set(off.side_columns) == set(on.s2_columns)
    assert train_cache_dir(tmp_path, off).name.endswith("_nos2") and not train_cache_dir(tmp_path, on).name.endswith("_nos2")


def test_vit_accepts_128_band_patches():
    from ae_landuse.config import TrainConfig
    from ae_landuse.eval.predict import build_net, load_net

    net = build_net(10, TrainConfig(), torch.device("cpu"), in_bands=128)
    x = torch.randn(3, 129, 16, 16)
    x[:, -1] = 1
    assert net(x, torch.randn(3, 64), torch.randn(3, 10)).shape == (3, 2)
    payload = {"side_dim": 10, "model": net.state_dict(), "input": {"bands": 128}}
    load_net(payload, TrainConfig(), torch.device("cpu"))


# --------------------------------------------------------------------------- caches
def _write_layer(d: Path, region: str, values: np.ndarray) -> None:
    import rasterio
    from rasterio.transform import from_origin

    d.mkdir(parents=True, exist_ok=True)
    with rasterio.open(d / f"{region}.tif", "w", driver="GTiff", width=values.shape[2], height=values.shape[1],
                       count=values.shape[0], dtype="int8", crs="EPSG:32618", transform=from_origin(0.0, 1000.0, 10, 10)) as o:
        o.write(values)


def test_raster_cache_stacks_layers_and_applies_jitter(tmp_path):
    import pandas as pd

    from ae_landuse.training.dataset import RasterPatchCache

    rng = np.random.default_rng(0)
    H = W = 60
    layers = {(y, b): rng.integers(-127, 128, (64, H, W)).astype(np.int8) for y in range(2) for b in range(2)}
    dirs = [[(tmp_path / f"y{y}b{b}", None) for b in range(2)] for y in range(2)]
    for (y, b), v in layers.items():
        _write_layer(tmp_path / f"y{y}b{b}", "R", v)
    cache = RasterPatchCache(("R",), tmp_path / "y0b0", "tile", torch.device("cpu"), layer_dirs=dirs)
    df = pd.DataFrame({"region": ["R", "R"], "utm_x": [205.0, 455.0], "utm_y": [795.0, 545.0]})
    d_r, d_c, d_b, regs = cache.build_geo_index(df)
    idx = torch.arange(2)

    def expect(y: int, i: int, dr: int = 0, dc: int = 0) -> torch.Tensor:
        r, c = int(d_r[i]) + dr, int(d_c[i]) + dc
        cube = np.concatenate([layers[(y, 0)], layers[(y, 1)]])[:, r - 7:r + 9, c - 7:c + 9]
        return _ref_dequant(torch.from_numpy(cube))

    _, x = cache.gather(idx, d_r, d_c, d_b, regs)
    assert x.shape == (2, 129, 16, 16)
    torch.testing.assert_close(x[0, :128], expect(0, 0))
    jit = Jitter(dr=torch.tensor([2, -1]), dc=torch.tensor([-2, 0]), year=torch.tensor([1, 0]))
    _, x = cache.gather(idx, d_r, d_c, d_b, regs, jitter=jit)
    torch.testing.assert_close(x[0, :128], expect(1, 0, 2, -2))
    torch.testing.assert_close(x[1, :128], expect(0, 1, -1, 0))


def test_raster_cache_default_matches_single_layer(tmp_path):
    import pandas as pd

    from ae_landuse.training.dataset import RasterPatchCache

    v = np.random.default_rng(1).integers(-127, 128, (64, 40, 40)).astype(np.int8)
    _write_layer(tmp_path / "base", "R", v)
    cache = RasterPatchCache(("R",), tmp_path / "base", "tile", torch.device("cpu"))
    df = pd.DataFrame({"region": ["R"], "utm_x": [205.0], "utm_y": [795.0]})
    d_r, d_c, d_b, regs = cache.build_geo_index(df)
    _, x = cache.gather(torch.arange(1), d_r, d_c, d_b, regs)
    r, c = int(d_r[0]), int(d_c[0])
    torch.testing.assert_close(x[0, :64], _ref_dequant(torch.from_numpy(v[:, r - 7:r + 9, c - 7:c + 9])))
    assert (x[0, 64] == 1).all()


def test_chip_cache_gather_applies_jitter():
    from ae_landuse.eval.predict import ChipPatchCache

    raw = torch.from_numpy(np.random.default_rng(2).integers(-127, 128, (3, 2, 128, 40, 40)).astype(np.int8))
    cache = object.__new__(ChipPatchCache)  # gather only needs the stacked chips
    cache.raw, cache.device, cache.footprint = raw, torch.device("cpu"), False
    cache.decoder, cache.offsets = PatchDecoder(InputSpec(bands=128)), torch.arange(-7, 9)
    d_r, d_c, d_b = torch.tensor([20, 15]), torch.tensor([18, 22]), torch.tensor([2, 0])
    jit = Jitter(dr=torch.tensor([1, 0]), dc=torch.tensor([-1, 2]), year=torch.tensor([1, 0]))
    _, x = cache.gather(torch.arange(2), d_r, d_c, d_b, None, jitter=jit)
    torch.testing.assert_close(x[0, :128], _ref_dequant(raw[2, 1, :, 21 - 7:21 + 9, 17 - 7:17 + 9]))
    torch.testing.assert_close(x[1, :128], _ref_dequant(raw[0, 0, :, 15 - 7:15 + 9, 24 - 7:24 + 9]))
