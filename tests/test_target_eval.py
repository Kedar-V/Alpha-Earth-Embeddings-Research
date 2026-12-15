"""Tests for target-domain cohort splitting, additive scoring and early stopping."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.metrics import f1_score

from ae_landuse.eval import scoring
from ae_landuse.eval.target_cohort import TargetCohortConfig, split_region
from ae_landuse.training.early_stopping import EarlyStopping
from ae_landuse.training.full_train import assign_regions


def _tiles(n=20000, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "region": "XXX_CITY",
        "utm_x": rng.uniform(500_000, 530_000, n).round(-1) + 5,
        "utm_y": rng.uniform(3_000_000, 3_030_000, n).round(-1) + 5,
        "tc": rng.choice(["res", "nres"], n),
    })


def test_split_is_deterministic_blockwise_and_near_target():
    cfg = TargetCohortConfig(name="t", regions=("XXX_CITY",), val_frac=0.2, block_m=2000)
    t = _tiles()
    a, b = split_region(cfg, t, "XXX_CITY"), split_region(cfg, t.sample(frac=1, random_state=1), "XXX_CITY")
    key = ["utm_x", "utm_y"]
    pd.testing.assert_series_equal(a.sort_values(key)["split"].reset_index(drop=True),
                                   b.sort_values(key)["split"].reset_index(drop=True))
    # A block is never split across val and test.
    assert (a.groupby(["block_x", "block_y"])["split"].nunique() == 1).all()
    assert abs((a["split"] == "val").mean() - 0.2) < 0.03
    # Changing the salt changes the assignment (it is a keyed hash, not geography order).
    c = split_region(TargetCohortConfig(name="t", regions=("XXX_CITY",), salt="other"), t, "XXX_CITY")
    assert (c.sort_values(key)["split"].to_numpy() != a.sort_values(key)["split"].to_numpy()).any()


def test_sums_match_direct_metrics_and_torch():
    rng = np.random.default_rng(1)
    n = 5000
    tc = rng.choice(["res", "nres"], n)
    tr = rng.uniform(0, 1, n)
    tn = 1 - tr
    pr, pn = rng.normal(0.5, 0.4, n), rng.normal(0.5, 0.4, n)
    m = scoring.metrics_from_sums(scoring.sums_2way(tc == "res", tr, tn, pr, pn))
    pred = np.where(pr >= pn, "res", "nres")
    assert m["macro_f1"] == pytest.approx(f1_score(tc, pred, labels=["res", "nres"], average="macro"), abs=1e-6)
    soft = 0.5 * (np.abs(tr - pr.clip(0, 1)).mean() + np.abs(tn - pn.clip(0, 1)).mean())
    assert m["soft_mae"] == pytest.approx(soft, abs=1e-6)
    assert m["selection_score"] == pytest.approx(m["macro_f1"] - m["soft_mae"], abs=1e-6)
    t = scoring.sums_2way_torch(torch.from_numpy(tc == "res"), *(torch.from_numpy(a).float() for a in (tr, tn, pr, pn)))
    np.testing.assert_allclose(t.numpy(), scoring.sums_2way(tc == "res", tr, tn, pr, pn), rtol=1e-5)
    # Additivity: sums over two halves == sums over the whole.
    h = n // 2
    s1 = scoring.sums_2way(tc[:h] == "res", tr[:h], tn[:h], pr[:h], pn[:h])
    s2 = scoring.sums_2way(tc[h:] == "res", tr[h:], tn[h:], pr[h:], pn[h:])
    np.testing.assert_allclose(s1 + s2, scoring.sums_2way(tc == "res", tr, tn, pr, pn))


def test_early_stopping_patience_and_state():
    es = EarlyStopping(mode="max", patience=2, min_delta=0.01)
    assert es.step(0.50, 1) and es.step(0.60, 2)
    assert not es.step(0.605, 3) and not es.stopped  # below min_delta
    es2 = EarlyStopping.from_state(es.state_dict())
    assert not es2.step(0.59, 4) and es2.stopped and es2.best_epoch == 2
    mn = EarlyStopping(mode="min", patience=1)
    assert mn.step(0.3, 1) and not mn.step(0.31, 2) and mn.stopped


def test_assign_regions_balances_and_covers():
    sizes = {"a": 100, "b": 90, "c": 10, "d": 5}
    out = assign_regions(sizes, 3)
    assert sorted(r for v in out.values() for r in v) == sorted(sizes)
    assert out[0] == ["a"]


def test_f1_curve_matches_direct_and_offset_tuning():
    rng = np.random.default_rng(3)
    n = 4000
    y = rng.random(n) < 0.5
    margin = rng.normal(0.1, 0.3, n) + 0.2 * y  # biased towards res
    deltas = np.array([-0.2, 0.0, 0.15, 0.3])
    curve = scoring.macro_f1_curve(y, margin, deltas)
    for d, c in zip(deltas, curve):
        pred = np.where(margin >= d, "res", "nres")
        assert c == pytest.approx(f1_score(np.where(y, "res", "nres"), pred, labels=["res", "nres"], average="macro"), abs=1e-9)
    df = pd.DataFrame({"tc": np.where(y, "res", "nres"), "pr": margin, "pn": 0.0})
    best = scoring.tune_offset(df)
    assert best["val_macro_f1"] >= best["val_macro_f1_at_0"]


def test_assign_bidx_largest_overlap():
    import shapely

    from ae_landuse.eval.target_footprint import assign_bidx

    geoms = np.array([shapely.box(0, 0, 7, 10), shapely.box(7, 0, 20, 10), shapely.box(100, 100, 110, 110)])
    # tile centred at (5, 5) spans 0..10: building 0 covers 70 %, building 1 covers 30 %
    # tile centred at (15, 5) is fully inside building 1; tile at (50, 50) touches nothing
    b = assign_bidx(np.array([5.0, 15.0, 50.0]), np.array([5.0, 5.0, 50.0]), geoms)
    assert b.tolist() == [0, 1, -1]


def test_ae_passthrough_masked_mean():
    import torch

    from ae_landuse.eval.predict import ae_passthrough

    x = torch.zeros(2, 65, 16, 16)
    x[:, :64] = torch.arange(16 * 16, dtype=torch.float32).view(1, 1, 16, 16)
    x[0, 64, 0:2, 0:2] = 1.0  # tile 0: mask on 4 pixels with values 0, 1, 16, 17 -> mean 8.5
    # tile 1: empty mask -> falls back to the tile pixel (7, 7) = 7 * 16 + 7 = 119
    stats = (torch.zeros(64), torch.ones(64))
    out = ae_passthrough(x, None, "masked_mean", stats)
    assert torch.allclose(out[0], torch.full((64,), 8.5)) and torch.allclose(out[1], torch.full((64,), 119.0))
    sa = torch.randn(2, 64)
    assert ae_passthrough(x, sa, "centre") is sa
