"""Unit tests for ae_landuse modular pipeline components."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from ae_landuse.config import AE_BANDS, PipelineConfig, RING_COLS, S2_FOOTPRINT_COLS, S2_TILE_COLS
from ae_landuse.fetch.alphaearth import dequantize_aef
from ae_landuse.ghsl.pipeline import raw_to_soft
from ae_landuse.ghsl.smod import SMODTagger
from ae_landuse.preprocessing.labels import classify_share_3way, map_overture_class
from ae_landuse.preprocessing.rings import RingFeatureExtractor, build_ring_kernel
from ae_landuse.preprocessing.sampler import (
    AreaBalanceSampler,
    CountryTileBalanceSampler,
    TileBalanceSampler,
    make_balance_sampler,
)
from ae_landuse.s2.footprint import features_from_chip
from ae_landuse.s2.tile import TileS2Extractor
from ae_landuse.training.metrics import Evaluator
from ae_landuse.training.model import FootprintViTFusion


def test_config_rejects_footprint_3way():
    with pytest.raises(ValueError, match="footprint"):
        PipelineConfig(level="footprint", task="3way")


def test_config_side_columns():
    cfg_fp = PipelineConfig(level="footprint", task="2way", use_rings=False)
    assert cfg_fp.side_columns == S2_FOOTPRINT_COLS

    cfg_tile = PipelineConfig(level="tile", task="3way", use_rings=True)
    assert cfg_tile.side_columns == S2_TILE_COLS + RING_COLS
    assert len(cfg_tile.side_columns) == 10 + 384


def test_overture_class_mapping():
    assert map_overture_class("house") == ("single_family", 1)
    assert map_overture_class("warehouse") == ("industrial", 0)
    assert map_overture_class("garage") == (None, None)
    assert map_overture_class(None) == (None, None)
    assert map_overture_class("unknown_foo") == (None, None)


def test_area_balance_sampler():
    df = pd.DataFrame({"y_res": [1, 1, 1, 1, 0, 0], "area": [100.0, 100.0, 100.0, 100.0, 150.0, 50.0]})
    sampler = make_balance_sampler("area_balance", seed=42)
    assert isinstance(sampler, AreaBalanceSampler)
    kept = sampler.select_buildings(df)
    assert kept.loc[df["y_res"] == 0].all()
    assert df.loc[kept & (df["y_res"] == 1), "area"].sum() >= 200.0


def test_tile_balance_sampler():
    df = pd.DataFrame({"y_res": [1, 1, 1, 1, 0, 0], "area": [100.0, 100.0, 100.0, 100.0, 150.0, 50.0]})
    sampler = make_balance_sampler("tile_balance", seed=42)
    assert isinstance(sampler, TileBalanceSampler)
    kept = sampler.select_buildings(df)
    assert kept.all()

    tiles = pd.DataFrame({"tc": ["res"] * 10 + ["nres"] * 4})
    bal = sampler.balance_tiles(tiles)
    assert bal.sum() == 8
    assert (tiles.loc[bal, "tc"] == "res").sum() == 4
    assert (tiles.loc[bal, "tc"] == "nres").sum() == 4


def test_country_tile_balance_sampler():
    sampler = make_balance_sampler("country_tile_balance", seed=42)
    assert isinstance(sampler, CountryTileBalanceSampler)
    assert sampler.requires_country_pass is True

    # City A is res-heavy (8 res, 2 nres); City B is nres-heavy (2 res, 8 nres).
    # Per-city tile_balance would yield 4 + 4 = 8 tiles; country_tile_balance yields 20 tiles (10 res + 10 nres).
    city_a = pd.DataFrame({"region": "A", "tc": ["res"] * 8 + ["nres"] * 2})
    city_b = pd.DataFrame({"region": "B", "tc": ["res"] * 2 + ["nres"] * 8})
    assert sampler.balance_tiles(city_a).all()
    assert sampler.balance_tiles(city_b).all()

    pooled = pd.concat([city_a, city_b], ignore_index=True)
    bal = sampler.balance_country_tiles(pooled)
    assert bal.sum() == 20
    assert (pooled.loc[bal, "tc"] == "res").sum() == 10
    assert (pooled.loc[bal, "tc"] == "nres").sum() == 10


def test_config_rejects_invalid_balance_strategy():
    with pytest.raises(ValueError, match="balance_strategy"):
        PipelineConfig(level="tile", task="2way", balance_strategy="invalid")  # type: ignore[arg-type]


def test_dequantize_aef_bounds():
    vals = np.array([-127, 0, 127], dtype=np.int8)
    out = dequantize_aef(vals)
    assert out[1] == 0.0
    assert out[0] < 0.0 and out[2] > 0.0
    assert np.all(np.abs(out) <= 1.0)


def test_ring_extractor_shape_and_constant_field():
    k = build_ring_kernel(0, 50)
    assert k.ndim == 2 and k.sum() > 0
    ae = np.ones((len(AE_BANDS), 50, 50), dtype=np.float32) * 0.5
    ext = RingFeatureExtractor()
    df = ext.extract(ae, rows=np.array([25, 26]), cols=np.array([25, 26]))
    assert df.shape == (2, 384)
    assert np.allclose(df["r50_mean_A00"].to_numpy(), 0.5, atol=1e-4)
    assert np.allclose(df["r50_std_A00"].to_numpy(), 0.0, atol=1e-4)


def test_tile_s2_extractor():
    raw = np.full((4, 16, 16), 1000.0, dtype=np.float32)
    raw[3] = 2000.0  # NIR > Red -> positive NDVI
    ext = TileS2Extractor(mosaics_dir=PipelineConfig().paths.resolved().s2_mosaics_dir)
    df = ext.extract_from_array(raw, rows=np.array([8]), cols=np.array([8]))
    assert tuple(df.columns) == S2_TILE_COLS
    assert df.loc[0, "s2t_c_ndvi"] > 0.3
    assert np.isclose(df.loc[0, "s2t_w_contrast_small"], 0.0, atol=1e-4)


def test_footprint_s2_features_from_chip():
    chip = np.full((4, 8, 8), 1200.0, dtype=np.float32)
    chip[3] = 2400.0
    feats = features_from_chip(chip[0], chip[1], chip[2], chip[3], area_m2=250.0, compactness=0.8)
    assert set(feats.keys()) == set(S2_FOOTPRINT_COLS)
    assert feats["s2_ok"] == 1.0
    assert feats["s2_ndvi"] > 0.3


def test_ghsl_raw_to_soft_and_evaluator():
    pr, pn, valid = raw_to_soft(np.array([80, 60, 0, 255]), np.array([0, 1, 0, 0]))
    assert valid.tolist() == [True, True, True, False]
    assert np.isclose(pr[0], 0.8) and np.isclose(pn[0], 0.0)
    assert np.isclose(pr[1], 0.0) and np.isclose(pn[1], 0.6)

    df = pd.DataFrame(
        {
            "region": ["A", "A", "A"],
            "tc": ["res", "nres", "empty"],
            "tr": [0.8, 0.0, 0.0],
            "tn": [0.0, 0.7, 0.0],
            "pr": [0.8, 0.1, 0.02],
            "pn": [0.1, 0.6, 0.02],
        }
    )
    pooled_3, per_city_3 = Evaluator(task="3way").score_frame(df)
    assert pooled_3["acc"] == 1.0 and pooled_3["macro_f1"] == 1.0
    assert len(per_city_3) == 1

    pooled_2, _ = Evaluator(task="2way").score_frame(df.iloc[:2])
    assert pooled_2["acc"] == 1.0 and pooled_2["macro_f1"] == 1.0


def test_smod_tagger_known_points():
    tagger = SMODTagger()
    # Manhattan (urban), Sahara desert (rural)
    codes, l1, l2 = tagger.tag_points(np.array([-73.985, 12.0]), np.array([40.758, 22.0]), src_crs="EPSG:4326")
    assert codes[0] == 30 and l1[0] == "urban" and l2[0] == "urban_centre"
    assert l1[1] == "rural"


def test_vit_fusion_forward_shapes():
    net = FootprintViTFusion(side_dim=394)
    grid = torch.randn(4, 65, 16, 16)
    grid[:, -1] = 1.0
    ae_mean = torch.randn(4, 64)
    side = torch.randn(4, 394)
    out = net(grid, ae_mean, side)
    assert out.shape == (4, 2)


def test_run_context_submit_job_artifacts(tmp_path):
    from ae_landuse.run_context import RunContext

    with RunContext(base_dir=tmp_path / "runs", launch_meta={"task": "2way"}, resource_interval_s=0.1) as ctx:
        items = list(ctx.track(["a", "b", "c"], desc="test", stage="unit"))
        assert items == ["a", "b", "c"]
        ctx.update_manifest("a", {"status": "done", "rows": 10})
        ctx.record_failure("x", RuntimeError("boom"), stage="unit", attempt=1)
        ctx.mark_done({"total_rows": 10})

    rd = ctx.run_dir
    assert (rd / "DONE").exists()
    assert not (rd / "RUNNING").exists()
    assert (rd / "progress.json").exists()
    assert (rd / "summary.json").exists()
    assert (rd / "launch.txt").exists()
    assert (rd / "environment.txt").exists()
    assert (rd / "manifest.csv").exists()
    assert (rd / "failures" / "failures.jsonl").exists()
    health = ctx.health_report()
    assert health["status"] == "completed"
    assert health["completed"] == 3 and health["total"] == 3 and health["failed"] == 1

