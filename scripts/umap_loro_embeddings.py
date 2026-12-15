"""UMAP of residential vs non-residential tiles for held-out cities of a source (US) LORO run.

For each requested held-out city R, the fold model that never saw R (<loro_dir>/fold_<R>/model.pt) is run on R's
TEST tiles. Two representations are embedded with UMAP:
  * input  : the raw embedding vector at the tile (the 64 embedding bands of the feature table, e.g. OlmoEarth)
  * learned: the model's last hidden layer (head Linear -> GELU output, 256-d), i.e. what the output layer reads
Tiles are a deterministic class-balanced sample. Class separation is quantified in the ORIGINAL space with a
k-nearest-neighbour class purity (share of each tile's k neighbours with the same class; 0.5 = no separation).

Outputs in <out_dir>: points.parquet (per tile, per representation: UMAP x/y, class, prediction), separation.csv,
umap_by_class.png, umap_by_error.png; RunContext files (job.log, progress.json, RUNNING/DONE).
Resumable: per-city embedding parts are cached in <out_dir>/parts/.

Run with the embedding the LORO run used, e.g. AE_LANDUSE_EMBEDDING=olmoearth.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ae_landuse.config import AE_BANDS, PathsConfig, TrainConfig
from ae_landuse.eval import target_features
from ae_landuse.eval.predict import TilePredictor, ae_passthrough, load_net
from ae_landuse.eval.target_cohort import cohorts_root
from ae_landuse.eval.target_eval import PRED_COLS
from ae_landuse.run_context import RunContext
from ae_landuse.training.inputs import InputSpec

RES, NRES = "#257de0", "#f47230"  # validated categorical slots 1-2 (light surface)


def embed_city(region: str, model_path: Path, cohort: str, paths: PathsConfig, device: torch.device,
               n_per_class: int, seed: int) -> pd.DataFrame:
    ck = torch.load(model_path, map_location="cpu", weights_only=False)
    tcfg = TrainConfig(**{k: v for k, v in ck.get("tcfg", {}).items() if k in TrainConfig.__dataclass_fields__})
    level = ck.get("level", "tile")
    if level != "tile":
        raise SystemExit("only tile-level (polygon-free) models are supported")
    cdir = cohorts_root(paths) / cohort
    feat_dir = target_features.features_dir(paths, cdir, level)
    cfg = target_features.model_feature_cfg((region,), paths, ck)
    tile_dir = Path(feat_dir).with_name(Path(feat_dir).name.replace("__footprint", ""))
    df = target_features.read_region(Path(feat_dir), tile_dir, region, [*PRED_COLS, *AE_BANDS, *cfg.side_columns])
    df = df[(df["split"] == "test") & df["tc"].isin(["res", "nres"])]
    rng = np.random.default_rng(seed)
    keep = []
    for c in ("res", "nres"):
        idx = np.flatnonzero((df["tc"] == c).to_numpy())
        keep.append(np.sort(rng.choice(idx, size=min(n_per_class, len(idx)), replace=False)))
    df = df.iloc[np.sort(np.concatenate(keep))].reset_index(drop=True)
    norm = {k: np.asarray(ck[k]) for k in ("mu_a", "sd_a", "mu_s", "sd_s")}
    ae_mode = ck.get("ae_mode", "centre")
    pred = TilePredictor(df, cfg.side_columns, norm, paths.ae_rasters_dir, device, pad_px=tcfg.pad_px, level=level,
                         bid_dir=None, ae_mode=ae_mode,
                         ae_stats=(ck["mu_m"], ck["sd_m"]) if ae_mode != "centre" else None,
                         input_spec=InputSpec.from_payload(ck))
    net = load_net(ck, tcfg, device)
    # same loop as TilePredictor.predict (no TTA), but the head's hidden layer is kept per row via the gathered indices
    hidden: list[torch.Tensor] = []
    h = net.head[1].register_forward_hook(lambda m, i, o: hidden.append(o.detach().float()))
    n = len(df)
    learned = torch.full((n, net.head[0].out_features), float("nan"), device=device)
    po = torch.full((n, 2), float("nan"), device=device)
    try:
        with torch.no_grad():
            for b in range(0, n, tcfg.eval_batch_size):
                idx = torch.arange(b, min(b + tcfg.eval_batch_size, n), device=device)
                ii, x = pred.cache.gather(idx, pred.d_r, pred.d_c, pred.d_b, pred.regs_np)
                hidden.clear()
                o = net(x, ae_passthrough(x, pred.sa[ii], ae_mode, pred.ae_stats), pred.ss[ii]).float()
                learned[ii], po[ii] = hidden[0], o[:, :2]
    finally:
        h.remove()
    if torch.isnan(learned).any() or torch.isnan(po).any():
        raise RuntimeError("tiles without an embedding")
    # sanity: identical to the library's prediction path
    pr_ref, pn_ref = pred.predict(net, tcfg.eval_batch_size)
    if not torch.allclose(po[:, 0], pr_ref, atol=1e-4) or not torch.allclose(po[:, 1], pn_ref, atol=1e-4):
        raise RuntimeError("hooked forward pass disagrees with TilePredictor.predict")
    learned = learned.cpu().numpy()
    out = df[["tile_id", "region", "tc", "tr", "tn", "smod_l1"]].copy()
    out["pr"], out["pn"] = po[:, 0].cpu().numpy(), po[:, 1].cpu().numpy()
    out["input"] = list(df[list(AE_BANDS)].to_numpy(np.float32))
    out["learned"] = list(learned.astype(np.float32))
    return out


def knn_purity(x: np.ndarray, y: np.ndarray, k: int = 15) -> float:
    from sklearn.neighbors import NearestNeighbors

    nn = NearestNeighbors(n_neighbors=k + 1).fit(x)
    _, idx = nn.kneighbors(x)
    return float((y[idx[:, 1:]] == y[:, None]).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--loro-dir", type=Path, help="source LORO dir (single-model mode: fold_<city>/model.pt)")
    ap.add_argument("--cohort", default="target_USA_v1")
    ap.add_argument("--cities", help="comma-separated held-out cities, e.g. Phoenix_SW,SF_W")
    ap.add_argument("--labels", help="comma-separated display labels, same order")
    ap.add_argument("--spec", type=Path, help="JSON list of rows: {region, label, cohort, models: [[panel name, model.pt], ...]}"
                                             " (compare several models on the same tiles; overrides the flags above)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--n-per-class", type=int, default=6000)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.spec:
        rows = json.loads(a.spec.read_text())
    else:
        rows = [{"region": c, "label": lab, "cohort": a.cohort,
                 "models": [["Model's learned representation", str(a.loro_dir / f"fold_{c}" / "model.pt")]]}
                for c, lab in zip(a.cities.split(","), a.labels.split(","))]
    paths = PathsConfig().resolved()
    ctx = RunContext(base_dir=a.out_dir, run_dir=a.out_dir, launch_meta={"rows": json.dumps(rows), "embedding": paths.embedding,
                                                                         "n_per_class": a.n_per_class})
    with ctx:
        import umap

        parts = a.out_dir / "parts"
        parts.mkdir(exist_ok=True)
        frames, sep = [], []
        total = sum(1 + len(r["models"]) for r in rows)
        done = 0
        for row in rows:
            city, lab = row["region"], row["label"]
            panels: list[tuple[str, np.ndarray, np.ndarray]] = []  # (panel, features, pred_res)
            base = None
            for k, (name, model) in enumerate(row["models"]):
                pf = parts / f"{city}__{k}.pkl"
                if pf.exists():
                    d = pd.read_pickle(pf)
                else:
                    d = embed_city(city, Path(model), row["cohort"], paths, torch.device(a.device), a.n_per_class, a.seed)
                    d.to_pickle(pf)
                ctx.log(f"{city} [{name}]: {len(d)} test tiles (res {int((d.tc == 'res').sum())}, "
                        f"nres {int((d.tc == 'nres').sum())})", stage="embed")
                if base is None:
                    base = d
                    panels.append(("Input embedding (raw)", np.stack(d["input"].to_numpy()), None))
                elif not d["tile_id"].equals(base["tile_id"]):
                    raise RuntimeError(f"{city}: models were scored on different tiles")
                panels.append((name, np.stack(d["learned"].to_numpy()), (d["pr"] >= d["pn"]).to_numpy()))
            y = (base["tc"] == "res").to_numpy()
            for name, x, pred_res in panels:
                xs = (x - x.mean(0)) / (x.std(0) + 1e-6)
                xy = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=a.seed).fit_transform(xs)
                pur, pur2 = knn_purity(xs, y), knn_purity(xy, y)
                acc = None if pred_res is None else round(float((pred_res == y).mean()), 4)
                rec = None if pred_res is None else (round(float(pred_res[y].mean()), 4), round(float((~pred_res[~y]).mean()), 4))
                sep.append({"city": city, "label": lab, "panel": name, "n": len(y), "knn15_purity": round(pur, 4),
                            "knn15_purity_umap": round(pur2, 4), "acc_argmax": acc,
                            "res_recall": rec[0] if rec else None, "nres_recall": rec[1] if rec else None})
                ctx.log(f"{city} {name}: kNN-15 class purity {pur:.3f} (UMAP plane {pur2:.3f})"
                        + (f", res/nres recall {rec[0]:.3f}/{rec[1]:.3f}" if rec else ""), stage="umap")
                frames.append(pd.DataFrame({"tile_id": base.tile_id, "city": city, "label": lab, "panel": name,
                                            "x": xy[:, 0], "y": xy[:, 1], "tc": base.tc,
                                            "pred": None if pred_res is None else np.where(pred_res, "res", "nres"),
                                            "smod_l1": base.smod_l1}))
                done += 1
                ctx.update_progress(stage="umap", completed=done, total=total)
        pts = pd.concat(frames, ignore_index=True)
        pts.to_parquet(a.out_dir / "points.parquet", index=False)
        sepd = pd.DataFrame(sep)
        sepd.to_csv(a.out_dir / "separation.csv", index=False)
        plot(pts, sepd, rows, a.out_dir)
        ctx.mark_done({"separation": sep, "outputs": ["points.parquet", "separation.csv", "umap_by_class.png",
                                                      "umap_by_error.png"]})


def plot(pts: pd.DataFrame, sep: pd.DataFrame, rows, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ncol = max(1 + len(r["models"]) for r in rows)
    for mode in ("class", "error"):
        fig, axes = plt.subplots(len(rows), ncol, figsize=(5.4 * ncol, 5.4 * len(rows)), dpi=150, squeeze=False)
        for i, row in enumerate(rows):
            names = ["Input embedding (raw)"] + [m[0] for m in row["models"]]
            for j in range(ncol):
                ax = axes[i, j]
                if j >= len(names):
                    ax.axis("off")
                    continue
                d = pts[(pts.city == row["region"]) & (pts.panel == names[j])]
                s = sep[(sep.city == row["region"]) & (sep.panel == names[j])].iloc[0]
                if mode == "class" or d["pred"].isna().all():
                    for c, col, nm in (("res", RES, "Residential"), ("nres", NRES, "Non-residential")):
                        g = d[d.tc == c]
                        ax.scatter(g.x, g.y, s=2.5, c=col, alpha=0.5, linewidths=0, label=nm, rasterized=True)
                else:
                    ok = d.tc == d.pred
                    ax.scatter(d.x[ok], d.y[ok], s=2.5, c="#c8c8c8", alpha=0.5, linewidths=0, label="Correct class",
                               rasterized=True)
                    for c, col, nm in (("res", RES, "Residential, predicted non-residential"),
                                       ("nres", NRES, "Non-residential, predicted residential")):
                        g = d[(~ok) & (d.tc == c)]
                        ax.scatter(g.x, g.y, s=3, c=col, alpha=0.7, linewidths=0, label=nm, rasterized=True)
                sub = f"neighbour class purity {s.knn15_purity:.2f}"
                if pd.notna(s.res_recall):
                    sub += f" | recall res {s.res_recall:.2f}, non-res {s.nres_recall:.2f}"
                ax.set_title(f"{row['label']}: {names[j]}\n{sub}", fontsize=10, color="#191919")
                ax.set_xticks([]), ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_color("#d0d0d0")
        handles = {}
        for ax in axes.flat:
            for h, l in zip(*ax.get_legend_handles_labels()):
                handles.setdefault(l, h)
        fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=len(handles), frameon=False,
                   markerscale=5, fontsize=10)
        head = "Residential vs non-residential tiles" if mode == "class" else "Where the model picks the wrong class"
        fig.suptitle(f"{head}, held-out test tiles (neighbour class purity: 0.50 = no separation)", fontsize=12,
                     color="#191919")
        fig.tight_layout(rect=(0, 0.04, 1, 0.97))
        fig.savefig(out / f"umap_by_{mode}.png", facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    main()
