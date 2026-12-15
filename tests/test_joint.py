"""Fold assignment for city-level k-fold joint training."""
from ae_landuse.training.joint import make_folds


def _sizes():
    return {
        "us": {f"US{i}": 1000 + 37 * i for i in range(10)},
        "ind": {f"IN{i}": 1500 + 11 * i for i in range(10)},
        "afr": {f"AF{i}": 900 + 53 * i for i in range(17)},
    }


def test_every_region_in_exactly_one_fold():
    sizes = _sizes()
    folds = make_folds(sizes, 10)
    flat = [r for f in folds for r in f]
    assert len(flat) == len(set(flat)) == sum(len(v) for v in sizes.values())


def test_balanced_by_cohort():
    sizes = _sizes()
    folds = make_folds(sizes, 10)
    for cohort, regs in sizes.items():
        counts = [sum(r in regs for r in f) for f in folds]
        assert max(counts) - min(counts) <= 1, (cohort, counts)


def test_deterministic():
    assert make_folds(_sizes(), 10) == make_folds(_sizes(), 10)


def test_cli_parses_joint_commands():
    from ae_landuse.cli import build_parser

    p = build_parser()
    a = p.parse_args(["train-joint", "--root", "/tmp/x", "--fold", "3"])
    assert (a.loss, a.batch_size, a.epochs, a.patience, a.bands, a.no_s2, a.no_rings) == ("l1", 256, 30, 3, 64, False, False)
    assert p.parse_args(["joint-folds", "--root", "/tmp/x", "--cohorts", "a,b"]).k == 10


def test_econ_quintiles_and_tables():
    import numpy as np
    import pandas as pd

    from ae_landuse.eval.econ_report import _quintile, _table

    rng = np.random.default_rng(0)
    n = 1000
    t = pd.DataFrame({"region": rng.choice(["A", "B"], n), "value": rng.normal(size=n),
                      "tc": rng.choice(["res", "nres"], n), "tr": rng.random(n)})
    t["tn"] = 1 - t["tr"]
    t["pr"], t["pn"] = t["tr"], t["tn"]
    t["g_pr"], t["g_pn"] = 0.5, 0.5
    q = _quintile(t["value"])
    assert sorted(q.unique()) == [1, 2, 3, 4, 5] and q.value_counts().min() == 200
    tied = _quintile(pd.Series([1.0] * 600 + [2.0] * 400))
    assert tied[:600].nunique() == 1 and tied[600:].nunique() == 1 and tied.nunique() == 2
    assert (_quintile(pd.Series([0.5] * 10)) == 1).all()
    tab = _table(t.assign(q=q), ["q"])
    assert len(tab) == 5 and (tab["soft_mae_model"] == 0).all() and tab["n_model"].sum() == n


def test_rwi_nearest_within_radius(tmp_path):
    import numpy as np
    import pandas as pd

    from ae_landuse.eval.econ_report import RWI_FILES, sample_rwi

    pd.DataFrame({"latitude": [0.0, 1.0], "longitude": [0.0, 1.0], "rwi": [-1.0, 2.0]}).to_csv(
        tmp_path / RWI_FILES["GHA"], index=False)
    v, d = sample_rwi(np.array([0.001, 1.0, 0.5]), np.array([0.0, 1.001, 0.5]), np.array(["GHA"] * 3), tmp_path)
    assert v[0] == -1.0 and v[1] == 2.0 and np.isnan(v[2])
    assert d[0] < 0.2 and d[2] > 50


def test_sample_tracts_point_in_polygon(tmp_path):
    import geopandas as gpd
    import numpy as np
    from shapely.geometry import box

    from ae_landuse.eval.econ_report import sample_tracts

    tr = gpd.GeoDataFrame({"GEOID": ["a", "b", "c"], "income_usd": [50000.0, -666666666.0, 90000.0]},
                          geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1), box(2, 0, 3, 1)], crs="EPSG:4326")
    tr.to_parquet(tmp_path / "t.parquet")
    lon = np.array([0.5, 1.5, 2.5, 5.0, 0.5])
    lat = np.array([0.5, 0.5, 0.5, 0.5, 0.5])
    country = np.array(["USA", "USA", "USA", "USA", "IND"])
    v = sample_tracts(lon, lat, country, tmp_path / "t.parquet")
    assert v[0] == 50000.0 and np.isnan(v[1]) and v[2] == 90000.0 and np.isnan(v[3]) and np.isnan(v[4])
