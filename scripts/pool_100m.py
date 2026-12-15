"""Re-score a LORO run (and GHSL on the same tiles) after pooling the 10 m cohort pixels into coarser grid cells.

Per cell (region, split, floor(x/cell), floor(y/cell)): label shares tr/tn and predicted shares pr/pn (each clipped to
[0, 1] first) are averaged over the cohort pixels in the cell; the cell's class is res iff mean tr >= mean tn, and the
predicted class is res iff mean pr - mean pn >= 0. Every cell counts once. Metrics come from the shared scorer.

Usage: python scripts/pool_100m.py <loro_dir> <cohort_dir> [--cell-m 100] [--min-px 1]
Writes <loro_dir>/pool_<cell>m/{summary.json, by_region.csv}.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ae_landuse.eval.scoring import score_frame  # noqa: E402


def auc(is_res: np.ndarray, margin: np.ndarray) -> float:
    from scipy.stats import rankdata

    r = rankdata(margin)
    n1 = int(is_res.sum())
    n0 = len(is_res) - n1
    return float((r[is_res].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1))


def pool(df: pd.DataFrame, cell_m: float) -> pd.DataFrame:
    d = df.assign(cx=(df["utm_x"] // cell_m).astype(np.int64), cy=(df["utm_y"] // cell_m).astype(np.int64),
                  pr=df["pr"].clip(0, 1), pn=df["pn"].clip(0, 1))
    g = d.groupby(["region", "split", "cx", "cy"], sort=True)
    out = g[["tr", "tn", "pr", "pn"]].mean().reset_index()
    out["n_px"] = g.size().to_numpy()
    out["tc"] = np.where(out["tr"] >= out["tn"], "res", "nres")
    return out


def metrics(cells: pd.DataFrame) -> dict:
    m, _ = score_frame(cells)
    m["auc"] = round(auc((cells["tc"] == "res").to_numpy(), (cells["pr"] - cells["pn"]).to_numpy(np.float64)), 6)
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("loro_dir")
    ap.add_argument("cohort_dir")
    ap.add_argument("--cell-m", type=float, default=100.0)
    ap.add_argument("--min-px", type=int, default=1)
    a = ap.parse_args()
    ld = Path(a.loro_dir)
    preds = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(ld / "fold_*/target_eval/preds/*.parquet")))],
                      ignore_index=True)
    ghsl = pd.read_parquet(Path(a.cohort_dir) / "baseline_ghsl_2way.parquet")[["tile_id", "pr", "pn"]]
    ghsl = preds.drop(columns=["pr", "pn"]).merge(ghsl, on="tile_id", how="left", validate="one_to_one")
    if ghsl[["pr", "pn"]].isna().any().any():
        raise SystemExit(f"GHSL missing at {int(ghsl['pr'].isna().sum())} tiles")
    res = {"cell_m": a.cell_m, "min_px": a.min_px, "n_pixels": len(preds)}
    rows = []
    for name, df in (("model", preds), ("ghsl", ghsl)):
        c = pool(df, a.cell_m)
        c = c[c["n_px"] >= a.min_px]
        for split in ("test", "val"):
            s = c[c["split"] == split]
            res[f"{split}_{name}"] = metrics(s)
            res[f"{split}_px_per_cell_median"] = float(s["n_px"].median())
            res[f"{split}_mixed_class_pixels_cells"] = None
        t = c[c["split"] == "test"]
        for r, d in t.groupby("region", sort=True):
            rows.append({"region": r, "method": name, **metrics(d)})
    out = ld / (f"pool_{int(a.cell_m)}m" + ("" if a.min_px == 1 else f"_min{a.min_px}"))
    out.mkdir(exist_ok=True)
    for k in [k for k in res if k.endswith("_mixed_class_pixels_cells")]:
        res.pop(k)
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    by = pd.DataFrame(rows).pivot(index="region", columns="method", values=["n", "soft_mae", "macro_f1", "auc"])
    by.columns = [f"{m}_{s}" for m, s in by.columns]
    by.to_csv(out / "by_region.csv")
    print(json.dumps({k: res[k] for k in ("test_model", "test_ghsl", "test_px_per_cell_median")}, indent=1))
    print(by.round(4).to_string())


if __name__ == "__main__":
    main()
