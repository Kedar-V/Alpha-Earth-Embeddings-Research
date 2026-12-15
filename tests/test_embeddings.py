import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ae_landuse.config import AE_BANDS, RING_COLS, PathsConfig
from ae_landuse.embeddings import ENV_VAR, check_same, get, marker_embedding, write_marker


def test_registry_aliases_and_env(monkeypatch):
    monkeypatch.delenv(ENV_VAR, raising=False)
    assert get().name == "alphaearth" and get("ae").name == "alphaearth" and get("olmo").name == "olmoearth"
    monkeypatch.setenv(ENV_VAR, "olmo")
    assert get().name == "olmoearth"
    with pytest.raises(ValueError):
        get("nope")


def test_alphaearth_paths_unchanged_and_olmo_separate(monkeypatch, tmp_path):
    monkeypatch.delenv(ENV_VAR, raising=False)
    ae = PathsConfig(root=tmp_path).resolved()
    assert ae.embedding == "alphaearth" and ae.chip_kind == "ae"
    assert ae.ae_rasters_dir == tmp_path / "pipeline_data/raw/alphaearth/rasters"
    assert ae.outputs_dir == tmp_path / "outputs/clean_pipeline"
    ol = PathsConfig(root=tmp_path, embedding="olmoearth").resolved()
    assert ol.ae_rasters_dir == tmp_path / "pipeline_data/raw/olmoearth/rasters" and ol.chip_kind == "olmoearth"
    assert ol.outputs_dir == tmp_path / "outputs/clean_pipeline_olmoearth"
    assert ol.resolved().embedding == "olmoearth"  # re-resolving keeps the source


def test_feature_dirs_keyed_by_embedding(monkeypatch, tmp_path):
    from ae_landuse.eval.target_features import features_dir

    monkeypatch.delenv(ENV_VAR, raising=False)
    ae, ol = PathsConfig(root=tmp_path).resolved(), PathsConfig(root=tmp_path, embedding="olmoearth").resolved()
    c = tmp_path / "target_IND_v1"
    assert features_dir(ae, c).name == "target_IND_v1"
    assert features_dir(ae, c, "footprint").name == "target_IND_v1__footprint"
    assert features_dir(ol, c).name == "target_IND_v1__olmoearth"
    fp = features_dir(ol, c, "footprint")
    assert fp.name == "target_IND_v1__footprint__olmoearth"
    assert fp.name.replace("__footprint", "") == features_dir(ol, c).name  # target_eval's tile-table lookup


def test_markers_and_mixing_guard(tmp_path):
    assert marker_embedding(tmp_path) == "alphaearth"  # unmarked = made before the option
    write_marker(tmp_path, "olmo")
    assert marker_embedding(tmp_path) == "olmoearth"
    check_same("x", "olmoearth", "olmo")
    with pytest.raises(SystemExit):
        check_same("x", None, "olmoearth")


def test_cli_takes_embedding_anywhere(monkeypatch):
    from ae_landuse.cli import _take_embedding

    monkeypatch.delenv(ENV_VAR, raising=False)
    assert _take_embedding(["train-full", "--level", "tile", "--embedding", "olmo", "--gpus", "8"]) == \
        ["train-full", "--level", "tile", "--gpus", "8"]
    assert os.environ[ENV_VAR] == "olmoearth"
    assert _take_embedding(["--embedding=alphaearth", "target-eval"]) == ["target-eval"]
    assert os.environ[ENV_VAR] == "alphaearth"


class _FakeStore:
    """Zone store whose value at (band b, row, col) encodes the pixel: lets us check the grid mapping exactly."""

    def __new__(cls):
        from ae_landuse.embeddings.olmoearth import INNER_PX, OlmoEarthStore

        class S(OlmoEarthStore):
            def __init__(self):
                self.meta = {z: {"crs": f"EPSG:{32600 + z}", "x0": 0.0, "y0": 9502720.0, "height": 1867776,
                                 "width": 98304, "t": 7} for z in (36, 37, 38)}

            def zone_meta(self, zone):
                return self.meta[zone]

            def chunk(self, zone, cy, cx):
                r = cy * INNER_PX + np.arange(INNER_PX)
                c = cx * INNER_PX + np.arange(INNER_PX)
                a = np.zeros((64, INNER_PX, INNER_PX), np.int8)
                a[0] = (r[:, None] % 97).astype(np.int8)
                a[1] = (c[None, :] % 89).astype(np.int8)
                a[2] = zone
                return a
        return S()


@pytest.mark.parametrize("crs,x0,y1", [("EPSG:32637", 253700.0, 4188580.0), ("EPSG:32637", 253700.0, -173700.0),
                                       ("EPSG:32737", 253700.0, 9826300.0)])
def test_olmo_sampling_maps_each_target_pixel_to_its_source_pixel(crs, x0, y1):
    s = _FakeStore()
    arr, info = s.sample_grid(crs, x0, y1, 300, 260, threads=2)
    south = crs.startswith("EPSG:327")
    rows = (9502720.0 - ((y1 - 1e7) if south else y1)) / 10 + np.arange(260)
    cols = x0 / 10 + np.arange(300)
    assert info["nodata"] == 0 and info["from_zone"] == 300 * 260
    assert (arr[0] == (rows[:, None] % 97)).all() and (arr[1] == (cols[None, :] % 89)).all() and (arr[2] == 37).all()


def test_olmo_neighbour_zone_fallback():
    s = _FakeStore()
    s.meta[37]["width"] = 25370 + 100  # primary zone ends 100 px into the grid -> rest from zones 36/38
    arr, info = s.sample_grid("EPSG:32637", 253700.0, 4188580.0, 300, 10, threads=2)
    assert info["from_zone"] == 100 * 10 and info["from_neighbour"] == 200 * 10 and info["nodata"] == 0
    assert (arr[2, :, :100] == 37).all() and (arr[2, :, 100:] != 37).all()


@pytest.mark.skipif(not (PathsConfig().resolved().ae_rasters_dir / "SF_W.tif").exists(), reason="needs SF_W raster")
def test_reembed_alphaearth_reproduces_preprocessing_exactly(monkeypatch):
    """Re-embedding with AlphaEarth itself must give back the stored AE + ring columns bit for bit."""
    from ae_landuse.embeddings.reembed import embedding_columns

    monkeypatch.delenv(ENV_VAR, raising=False)
    paths = PathsConfig().resolved()
    src = paths.data_root / "preprocessed/preprocess_tile_3way_tile_balance/20261202_s2fix/checkpoints/SF_W.parquet"
    if not src.exists():
        pytest.skip("no tile prep run")
    df = pd.read_parquet(src, columns=["utm_x", "utm_y", *AE_BANDS, *RING_COLS]).sample(3000, random_state=0)
    new, info = embedding_columns(df[["utm_x", "utm_y"]], "SF_W", paths, rings=True, ring_threads=4)
    np.testing.assert_array_equal(new[list(AE_BANDS)].to_numpy(), df[list(AE_BANDS)].to_numpy())
    np.testing.assert_allclose(new[list(RING_COLS)].to_numpy(), df[list(RING_COLS)].to_numpy(), rtol=0, atol=1e-6)


@pytest.mark.skipif(not (PathsConfig().resolved().data_root / "raw/chips/KEN_NAIROBI/chips.parquet").exists(),
                    reason="needs Nairobi chips")
def test_reembed_alphaearth_reproduces_chip_features_exactly(monkeypatch):
    from ae_landuse.embeddings.reembed import embedding_columns

    monkeypatch.delenv(ENV_VAR, raising=False)
    paths = PathsConfig().resolved()
    f = paths.data_root / "preprocessed/target_features/target_AFRICA_v1/KEN_NAIROBI.parquet"
    df = pd.read_parquet(f, columns=["utm_x", "utm_y", *AE_BANDS, *RING_COLS]).sample(2000, random_state=0)
    new, info = embedding_columns(df[["utm_x", "utm_y"]], "KEN_NAIROBI", paths, rings=True)
    assert info["chipped"]
    np.testing.assert_array_equal(new[list(AE_BANDS)].to_numpy(), df[list(AE_BANDS)].to_numpy())
    np.testing.assert_allclose(new[list(RING_COLS)].to_numpy(), df[list(RING_COLS)].to_numpy(), rtol=0, atol=1e-6)


def test_blocks_near_covers_every_window_pixel():
    from ae_landuse.embeddings.olmoearth import NEAR_BLOCK_PX as B, blocks_near

    rng = np.random.default_rng(0)
    H, W, m = 2000, 1700, 32
    r, c = rng.integers(0, H, 20), rng.integers(0, W, 20)
    need = blocks_near(r, c, H, W, m)
    for rr, cc in zip(r, c):
        ys = np.clip(np.arange(rr - m, rr + m + 1), 0, H - 1) // B
        xs = np.clip(np.arange(cc - m, cc + m + 1), 0, W - 1) // B
        assert need[np.ix_(ys, xs)].all()
    assert need.mean() < 1


def test_partial_raster_matches_full_where_needed(tmp_path):
    import rasterio
    from rasterio.transform import from_origin

    from ae_landuse.embeddings.olmoearth import blocks_near, write_raster_like

    ref = tmp_path / "ref.tif"
    with rasterio.open(ref, "w", driver="GTiff", width=700, height=600, count=1, dtype="int8", crs="EPSG:32637",
                       transform=from_origin(253700.0, 4188580.0, 10, 10)):
        pass
    s = _FakeStore()
    write_raster_like(s, ref, tmp_path / "full.tif", threads=2, log=lambda m: None)
    need = blocks_near(np.array([100, 500]), np.array([50, 650]), 600, 700, 32)
    info = write_raster_like(s, ref, tmp_path / "part.tif", threads=2, log=lambda m: None, need_blocks=need)
    with rasterio.open(tmp_path / "full.tif") as a, rasterio.open(tmp_path / "part.tif") as b:
        A, P = a.read(), b.read()
    for r, c in ((100, 50), (500, 650)):
        win = (slice(None), slice(max(r - 32, 0), r + 33), slice(max(c - 32, 0), c + 33))
        np.testing.assert_array_equal(A[win], P[win])
    assert info["skipped_px"] > 0 and (P == -128).all(0).sum() == info["skipped_px"]
    assert (tmp_path / "part.coverage.json").exists()
