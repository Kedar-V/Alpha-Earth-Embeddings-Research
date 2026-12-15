import numpy as np
import pandas as pd
import pytest

from ae_landuse.training.finetune import (FinetuneSetSpec, _lr_at, FinetuneSpec, global_batch_sizes, select_balanced,
                                          step_bounds)


def _tiles():
    rows = []
    for reg, n_res, n_nres in (("A", 50, 30), ("B", 10, 40)):
        rows += [{"tile_id": f"{reg}_r{i}", "region": reg, "tc": "res"} for i in range(n_res)]
        rows += [{"tile_id": f"{reg}_n{i}", "region": reg, "tc": "nres"} for i in range(n_nres)]
    return pd.DataFrame(rows)


def test_select_balanced_per_region_and_deterministic():
    t = _tiles()
    s = select_balanced(t, cap=None, seed=0)
    c = s.groupby(["region", "tc"]).size()
    assert c[("A", "res")] == c[("A", "nres")] == 30
    assert c[("B", "res")] == c[("B", "nres")] == 10
    assert s["tile_id"].is_unique and set(s["tile_id"]) <= set(t["tile_id"])
    # same seed -> same tiles regardless of input row order
    assert s.equals(select_balanced(t.sample(frac=1, random_state=3), cap=None, seed=0))
    assert not s.equals(select_balanced(t, cap=None, seed=1))


def test_select_balanced_cap():
    s = select_balanced(_tiles(), cap=5, seed=0)
    assert (s.groupby(["region", "tc"]).size() == 5).all()


def test_finetune_set_never_from_test(tmp_path):
    from ae_landuse.training.finetune import build_finetune_set

    with pytest.raises(ValueError):
        build_finetune_set(tmp_path, None, FinetuneSetSpec(source_split="test"))


@pytest.mark.parametrize("n_local,steps", [(1000, 37), (37, 37), (12345, 100)])
def test_step_bounds_cover_each_tile_once(n_local, steps):
    seen = np.concatenate([np.arange(*step_bounds(n_local, steps, k)) for k in range(steps)])
    assert np.array_equal(seen, np.arange(n_local))


def test_global_batch_sizes_sum_to_total():
    sizes, steps = [5000, 3100, 777], 40
    gb = global_batch_sizes(sizes, steps)
    assert gb.sum() == sum(sizes) and len(gb) == steps
    assert gb.max() - gb.min() <= len(sizes)


def test_lr_schedule_warmup_then_cosine_to_zero():
    spec = FinetuneSpec(base_model=None, cohort_dir=None, set_dir=None, run_dir=None, lr=1e-3, warmup_steps=10)
    assert _lr_at(0, 100, spec) == pytest.approx(1e-4)
    assert _lr_at(9, 100, spec) == pytest.approx(1e-3)
    assert _lr_at(99, 100, spec) < 1e-5


# ---------------------------------------------------------------- pooled sampling (FinetuneSampler)
def _cohort(seed=0):
    """3 regions x 6x6 blocks of 2 km, tiles every 250 m; res/nres by block parity; ~20% val."""
    rng = np.random.default_rng(seed)
    rows = []
    for reg in ("R1", "R2", "R3"):
        for bx in range(6):
            for by in range(6):
                for i in range(8):
                    for j in range(8):
                        x, y = bx * 2000 + 125 + 250 * i, by * 2000 + 125 + 250 * j
                        rows.append({"tile_id": f"{reg}_{x}_{y}", "region": reg, "utm_x": float(x), "utm_y": float(y),
                                     "tc": "res" if rng.random() < 0.55 else "nres", "block_x": bx, "block_y": by,
                                     "split": "val" if (bx + by) % 5 == 0 else "test"})
    return pd.DataFrame(rows)


def test_pool_leak_safe_whole_blocks_guard_and_global_balance():
    from scipy.spatial import cKDTree

    from ae_landuse.training.finetune import FinetuneSampler

    c = _cohort()
    spec = FinetuneSetSpec(name="p", source_split="pool", frac=0.1, leak_safe=True, guard_m=250.0)
    ft, hold = FinetuneSampler(spec).sample(c)
    f = c[c.tile_id.isin(ft.tile_id)]
    # globally balanced, not per region
    assert (ft.tc == "res").sum() == (ft.tc == "nres").sum()
    # ~10% of the pool drawn as whole blocks (before balancing), spanning regions
    blocks = f[["region", "block_x", "block_y"]].drop_duplicates()
    drawn = c.merge(blocks, on=["region", "block_x", "block_y"])
    assert abs(len(drawn) / len(c) - 0.1) < 0.03
    assert f.region.nunique() > 1
    # holdout: disjoint from every drawn block and > guard_m from every fine-tune tile
    h = c[c.tile_id.isin(hold.tile_id)]
    assert not set(h.tile_id) & set(drawn.tile_id)
    for reg in h.region.unique():
        d, _ = cKDTree(f.loc[f.region == reg, ["utm_x", "utm_y"]].to_numpy()).query(
            h.loc[h.region == reg, ["utm_x", "utm_y"]].to_numpy()) if (f.region == reg).any() else (np.array([np.inf]), None)
        assert (d > 250.0).all()
    # deterministic
    ft2, hold2 = FinetuneSampler(spec).sample(c.sample(frac=1, random_state=1))
    assert ft.equals(ft2) and hold.equals(hold2)


def test_pool_tile_mode_no_guard():
    from ae_landuse.training.finetune import FinetuneSampler

    c = _cohort()
    ft, hold = FinetuneSampler(FinetuneSetSpec(name="t", source_split="pool", frac=0.1, leak_safe=False)).sample(c)
    assert (ft.tc == "res").sum() == (ft.tc == "nres").sum()
    assert not set(ft.tile_id) & set(hold.tile_id)
    assert len(hold) > 0.85 * len(c)  # only the sampled tiles are removed


def test_val_source_unchanged_and_no_holdout():
    from ae_landuse.training.finetune import FinetuneSampler

    c = _cohort()
    ft, hold = FinetuneSampler(FinetuneSetSpec()).sample(c)
    assert hold is None
    assert ft.equals(select_balanced(c[c.split == "val"], None, 0))


def test_scoring_splits(tmp_path):
    from ae_landuse.training.finetune import scoring_splits

    pd.DataFrame({"tile_id": ["a", "b"], "region": "R", "tc": ["res", "nres"]}).to_parquet(tmp_path / "tiles.parquet")
    assert scoring_splits(tmp_path, pd.Series(["a", "c"])) is None  # val-split set: cohort split applies
    pd.DataFrame({"tile_id": ["d"]}).to_parquet(tmp_path / "holdout.parquet")
    assert scoring_splits(tmp_path, pd.Series(["a", "c", "d"])).tolist() == ["val", "guard", "test"]


def test_exclude_regions_leaves_region_out():
    from ae_landuse.training.finetune import FinetuneSampler

    c = _cohort()
    ft, _ = FinetuneSampler(FinetuneSetSpec(name="loro", exclude_regions=("R2",))).sample(c)
    assert "R2" not in set(ft.region) and {"R1", "R3"} <= set(ft.region)
    with pytest.raises(ValueError):
        FinetuneSampler(FinetuneSetSpec(exclude_regions=("NOPE",))).sample(c)


def test_loro_collect_requires_every_fold_once(tmp_path):
    from ae_landuse.eval import loro

    for r, ids in (("A", ["a1", "a2"]), ("B", ["b1"])):
        d = loro.fold_dir(tmp_path, r) / "target_eval"
        (d / "preds").mkdir(parents=True)
        pd.DataFrame({"tile_id": ids, "region": r}).to_parquet(d / "preds" / f"{r}.parquet")
        (d / "DONE").write_text("x")
    assert len(loro.collect(tmp_path, ("A", "B"))) == 3
    with pytest.raises(SystemExit):
        loro.collect(tmp_path, ("A", "B", "C"))


def test_share_matched_deltas_label_free_and_matches_prior():
    from ae_landuse.eval import loro
    from ae_landuse.eval.scoring import score_frame

    rng = np.random.default_rng(0)
    rows = []
    for reg, shift in (("A", 0.0), ("B", 0.0), ("C", -0.6)):  # C: whole city pushed to the nres side
        for i in range(2000):
            res = i % 2 == 0
            m = (0.3 if res else -0.3) + shift + rng.normal(0, 0.2)
            rows.append({"tile_id": f"{reg}{i}", "region": reg, "split": "val" if i < 600 else "test",
                         "tc": "res" if res else "nres", "tr": 0.5 * res, "tn": 0.5 * (not res),
                         "pr": 0.5 + m / 2, "pn": 0.5 - m / 2})
    p = pd.DataFrame(rows)
    d = loro.share_matched_deltas(p).set_index("region")
    assert d.loc["C", "prior_res_share"] == pytest.approx(0.5)
    assert d.loc["C", "pred_res_share_argmax"] < 0.2 and abs(d.loc["C", "pred_res_share_calib"] - 0.5) < 0.01
    # label-free for the held-out region: flipping C's labels does not move C's threshold
    q = p.copy()
    q.loc[q.region == "C", "tc"] = q.loc[q.region == "C", "tc"].map({"res": "nres", "nres": "res"})
    assert loro.share_matched_deltas(q).set_index("region").loc["C", "delta"] == pytest.approx(d.loc["C", "delta"])
    # per-row delta column changes F1 but not soft MAE
    c = p[p.region == "C"]
    base, _ = score_frame(c)
    cal, _ = score_frame(c.assign(delta=d.loc["C", "delta"]))
    assert cal["macro_f1"] > base["macro_f1"] + 0.2 and cal["soft_mae"] == base["soft_mae"]


def test_finetune_loss_option_validated_and_mse_signature_unchanged():
    from dataclasses import asdict

    from ae_landuse.training.finetune import finetune

    spec = FinetuneSpec(base_model=None, cohort_dir=None, set_dir=None, run_dir="/tmp/x", loss="huber")
    with pytest.raises(ValueError):
        finetune(spec, None, None)
    # mse runs must keep the resume signature they had before the option existed (loss omitted)
    sig_keys = {k for k, v in asdict(FinetuneSpec(None, None, None, None)).items()
                if k not in ("run_dir",) and not (k == "loss" and v == "mse")}
    assert "loss" not in sig_keys


def test_train_cache_dir_is_per_source_region_set(tmp_path):
    from ae_landuse.config import US_REGIONS, PipelineConfig
    from ae_landuse.training.full_train import train_cache_dir

    full = train_cache_dir(tmp_path, PipelineConfig(level="tile", task="2way", balance_strategy="tile_balance",
                                                    regions=tuple(sorted(US_REGIONS))))
    fold = train_cache_dir(tmp_path, PipelineConfig(level="tile", task="2way", balance_strategy="tile_balance",
                                                    regions=tuple(sorted(US_REGIONS))[1:]))
    assert full.name == "train_cache_tile_2way_tile_balance_rings"  # existing all-US caches keep their name
    assert fold != full and fold.name.startswith(full.name + "_src")


def test_cohort_spec_unchanged_without_tiles_source():
    from ae_landuse.eval.target_cohort import TargetCohortConfig

    assert "tiles_source" not in TargetCohortConfig(name="t", regions=("A",)).spec()
    assert TargetCohortConfig(name="t", regions=("A",), tiles_source="/p").spec()["tiles_source"] == "/p"
