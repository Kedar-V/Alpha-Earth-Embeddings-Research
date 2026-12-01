#!/usr/bin/env python3
"""Week 19: rerun the deck's US experiments on the week-18 ground truth (extended labels, unknown footprints excluded,
area 1:1 buildings, 1:1 tiles per box), scored as tiles right on the AlphaEarth grid, one box held out.

Every trial trains on the balanced in-scope tiles of nine boxes and predicts the balanced tiles of the tenth.
Model settings follow the original scripts (see SPEC below); the unit changes from cells/buildings to 10 m tiles.

  python scripts/run_week19_deck_rerun.py --group classical --device cuda:0     # linear, PLS, XGBoost trials, transfer, AUCs
  python scripts/run_week19_deck_rerun.py --group deep --device cuda:1          # CNN / ViT trials
  python scripts/run_week19_deck_rerun.py --aggregate                           # summary.json + results.csv (+ GHSL baseline)

Run dir (shared by the groups): outputs/week19_deck_rerun/<ts>/ with job_<group>.log, progress_<group>.json, job_<group>.pid,
trials/<trial>/folds/<nn>_<box>/{preds.parquet, metrics.json, DONE}, trials/<trial>/DONE, summary.json, results.csv, DONE.
Resumable: pass --run-dir; finished folds and trials are skipped.
"""
from __future__ import annotations

import argparse, importlib.util, json, os, subprocess, sys, time, traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
FEAT = (ROOT / "outputs/week19_tile_features/latest").resolve()
W18 = (ROOT / "outputs/week18_labels_v2_unknown/latest").resolve()
RAST = ROOT / "datasets/aef_box_rasters"
SEED, SHARE_MAX = 42, 0.15
A = [f"A{i:02d}" for i in range(64)]
RING = [f"r{h}_{s}_{a}" for h in (50, 100, 200) for s in ("mean", "std") for a in A]
IMG = ["s2_blue", "s2_green", "s2_red", "s2_nir", "s2_brightness", "s2_blue_dom", "s2_ndvi", "s2_contrast_small", "s2_contrast_large", "s2_contrast_ratio"]
SHAPE = ["fp_area_m2", "fp_equiv_diam_m", "fp_compactness"]
SCORE = ["s2_nres_score"]
S2_16 = IMG + SHAPE + SCORE + ["s2_n_pix", "s2_ok"]
CUES = IMG + SHAPE + SCORE

XGB_BASE = dict(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0, tree_method="hist")
# trial id -> (kind, features, model, spec source)
TRIALS = {
    # Step 1-2 (classification, weeks 4-5)
    "c_lr_ae":          ("clf", A, "lr", "train_week4_pixel_balanced_loro.py: StandardScaler + LogisticRegression(max_iter=2000), C=1"),
    "c_pls1_lr":        ("clf", A, "pls_lr:1", "geo_subspace stage1_loro_sweep.py: z-score + PLS + LR on first k=1 scores"),
    "c_pls2_lr":        ("clf", A, "pls_lr:2", "same, k=2"),
    # regression ladder (weeks 6-15)
    "r_ridge_ae":       ("reg", A, "ridge:1", "train_week4_pixel_balanced_loro.py: StandardScaler + Ridge(alpha=1)"),
    "r_pls12_ae":       ("reg", A, "pls_reg:12", "train_week4_pls_loro.py: z-score + PLS k=12 fraction head"),
    "r_xgb_ae":         ("reg", A, "xgb_native", "train_week7_xgb_loro_gpu.py: native multi-output XGB, StandardScaler"),
    "r_ridge_rings":    ("reg", A + RING, "ridge:10", "run_week8_ae_rings_loro.py: StandardScaler + Ridge(alpha=10), 448 features"),
    "r_xgb_ae_s2":      ("reg", A + S2_16, "xgb_multi", "run_week9_ae_s2_nres_loro.py: StandardScaler + MultiOutputRegressor(XGB), 80 features, texture-fixed"),
    "r_xgb_rings_s2":   ("reg", A + RING + S2_16, "xgb_multi", "run_week10_ae_rings_s2_loro.py: 464 features, same XGB"),
    "r_xgb_rings_s2_scaled": ("reg", A + RING + S2_16, "xgb_multi_scaled", "run_week15: n_estimators 1800, lr 0.025, colsample 0.172"),
    "c_xgbclf_ae_s2":   ("clf", A + S2_16, "xgb_clf", "run_week12_ae_s2_xgb_clf_loro.py: XGBClassifier 400 trees, scale_pos_weight n_neg/n_pos"),
    # week 21: Sentinel-2 cues in the classification framing (building cells only), mirroring the regression ladder
    "c_xgbclf_ae":      ("clf", A, "xgb_clf", "week 21: XGBClassifier 400 trees, AE only (64)"),
    "c_xgbclf_s2":      ("clf", S2_16, "xgb_clf", "week 21: XGBClassifier 400 trees, S2 + shape only (16)"),
    "c_lr_ae_s2":       ("clf", A + S2_16, "lr", "week 21: StandardScaler + LogisticRegression C=1, AE + S2 (80)"),
    "c_lr_rings_s2":    ("clf", A + RING + S2_16, "lr", "week 21: StandardScaler + LogisticRegression C=1, AE + rings + S2 (464)"),
    "c_xgbclf_rings_s2": ("clf", A + RING + S2_16, "xgb_clf", "week 21: XGBClassifier 400 trees, AE + rings + S2 (464)"),
    "c_xgbclf_rings_s2_scaled": ("clf", A + RING + S2_16, "xgb_clf_scaled", "week 21: XGBClassifier 1800 trees, lr 0.025, colsample 0.172, AE + rings + S2 (464)"),
    # ablation (presentation/analysis_s2_ablation.py: week-9 XGB head on feature subsets)
    "ab_ae":            ("reg", A, "xgb_multi", "ablation: AE only (64)"),
    "ab_shape":         ("reg", SHAPE, "xgb_multi", "ablation: footprint shape only (3)"),
    "ab_img":           ("reg", IMG, "xgb_multi", "ablation: S2 imagery only (10)"),
    "ab_score":         ("reg", SCORE, "xgb_multi", "ablation: GHSL-style score only (1)"),
    "ab_ae_shape":      ("reg", A + SHAPE, "xgb_multi", "ablation: AE + shape (67)"),
    "ab_ae_img":        ("reg", A + IMG, "xgb_multi", "ablation: AE + imagery (74)"),
    # deep (weeks 13-14 architectures, 16x16 AE patch centred on the tile + footprint mask of the tile's building)
    "d_cnn_ae":         ("reg", None, "cnn:0", "run_week13 FootprintCNNFusion, no S2 side input"),
    "d_cnn_ae_s2":      ("reg", None, "cnn:16", "run_week13 FootprintCNNFusion + 16 S2 features"),
    "d_vit_ae":         ("reg", None, "vit:0", "run_week14 FootprintViTFusion, no S2 side input"),
    "d_vit_ae_s2":      ("reg", None, "vit:16", "run_week14 FootprintViTFusion + 16 S2 features"),
}
GROUPS = {"classical": [k for k in TRIALS if not k.startswith("d_")] + ["x_transfer", "x_probe", "x_cue_auc"], "deep": [k for k in TRIALS if k.startswith("d_")]}
DEEP_EPOCHS, DEEP_BATCH = 3, 256       # ~12k optimiser steps per fold (weeks 13-14: 12 epochs x 128 on ~86k buildings ≈ 8k)

ap = argparse.ArgumentParser()
ap.add_argument("--group", choices=list(GROUPS)); ap.add_argument("--device", default="cuda:0")
ap.add_argument("--run-dir", type=Path); ap.add_argument("--aggregate", action="store_true")
ap.add_argument("--only", default="", help="comma list of trials (smoke tests)"); ap.add_argument("--folds", type=int, default=0, help="limit folds (smoke)")
ap.add_argument("--max-steps", type=int, default=0, help="cap deep steps per epoch (smoke)")
ap.add_argument("--features", type=Path, default=None, help="tile-feature run dir with checkpoints/<box>.parquet + DONE (default: week-19 US features)")
args = ap.parse_args()
if args.features:
    assert args.run_dir, "--features needs an explicit --run-dir so outputs/week19_deck_rerun/latest is not touched"
    FEAT = args.features.resolve()
base = ROOT / "outputs/week19_deck_rerun"
run = args.run_dir or (base / "latest").resolve() if (args.aggregate or args.run_dir) else base / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
run = Path(run); (run / "trials").mkdir(parents=True, exist_ok=True)
if not (args.aggregate or args.run_dir):
    lt = base / "latest"; lt.unlink(missing_ok=True); lt.symlink_to(run.name)
G = args.group or "aggregate"
T0 = time.time(); STARTED = datetime.now(timezone.utc).isoformat()
P = dict(trial=None, fold=None, done_folds=0, total_folds=0, failed=0, last=STARTED)


def now(): return datetime.now(timezone.utc).isoformat()
def atomic_json(p, o): t = Path(str(p) + ".tmp"); t.write_text(json.dumps(o, indent=1, default=float)); t.replace(p)


def log(m):
    line = f"[{now()}] [{time.time() - T0:8.1f}s] {m}"; print(line, flush=True)
    with open(run / f"job_{G}.log", "a") as f: f.write(line + "\n")


def gpus():
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
        return [dict(zip(["gpu", "util_pct", "mem_used_mb"], map(int, l.split(", ")))) for l in o.strip().splitlines()]
    except Exception:
        return None


def progress(status="running", extra=None):
    el = time.time() - T0; d, t = P["done_folds"], P["total_folds"]; rate = d / el if d else None
    obj = dict(status=status, group=G, trial=P["trial"], fold=P["fold"], started_at=STARTED, updated_at=now(), last_progress_at=P["last"],
               completed=d, total=t, unit="trial folds", failed=P["failed"], percent_complete=round(100 * d / t, 1) if t else None,
               eta_seconds=round((t - d) / rate) if rate and t else None,
               resources=dict(rss_gb=round(psutil.Process().memory_info().rss / 1e9, 2), ram_used_pct=psutil.virtual_memory().percent, gpus=gpus()), output=str(run))
    if extra: obj.update(extra)
    atomic_json(run / f"progress_{G}.json", obj)


def cls3(r, n):
    r, n = np.nan_to_num(r), np.nan_to_num(n)
    return np.where(r + n < SHARE_MAX, "empty", np.where(r >= n, "res", "nres"))


def cls2(r, n):
    r, n = np.nan_to_num(r), np.nan_to_num(n)
    return np.where(r + n == 0, "none", np.where(r >= n, "res", "nres"))


def macro_f1(pred, tc):
    f = []
    for c in ("res", "nres"):
        tp = ((pred == c) & (tc == c)).sum(); fp = ((pred == c) & (tc != c)).sum(); fn = ((pred != c) & (tc == c)).sum()
        f.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    return float(np.mean(f))


def score(pred3, pred2, tc, region):
    o = dict(n=int(len(tc)), right3=int((pred3 == tc).sum()), right2=int((pred2 == tc).sum()), macro_f1=macro_f1(pred2, tc),
             called_empty=int((pred3 == "empty").sum()))
    for c in ("res", "nres"):
        m = tc == c; o[c] = dict(n=int(m.sum()), right3=int((pred3[m] == c).sum()), right2=int((pred2[m] == c).sum()))
    o["by_region"] = {r: dict(n=int((region == r).sum()), right3=int(((pred3 == tc) & (region == r)).sum()), right2=int(((pred2 == tc) & (region == r)).sum()),
                              macro_f1=macro_f1(pred2[region == r], tc[region == r])) for r in sorted(set(region))}
    return o


def load_tiles(cols):
    parts = []
    for f in sorted((FEAT / "checkpoints").glob("*.parquet")):
        parts.append(pd.read_parquet(f, columns=["region", "utm_x", "utm_y", "tr", "tn", "tc", "bal", "bidx"] + cols, filters=[("bal", "==", True)]))
    d = pd.concat(parts, ignore_index=True)
    return d


# ----------------------------------------------------------------- classical models
def fit_predict(model, Xtr, ytr_reg, ytr_bin, Xte, device):
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.multioutput import MultiOutputRegressor
    from xgboost import XGBRegressor, XGBClassifier
    sc = StandardScaler().fit(Xtr); Xtr = sc.transform(Xtr); Xte = sc.transform(Xte)
    name, _, arg = model.partition(":")
    if name == "lr":
        m = LogisticRegression(max_iter=2000).fit(Xtr, ytr_bin); return dict(p=m.predict_proba(Xte)[:, 1])
    if name == "pls_lr":
        k = int(arg); pls = PLSRegression(n_components=k, scale=False).fit(Xtr, ytr_bin.astype(float))
        m = LogisticRegression(max_iter=2000).fit(pls.transform(Xtr), ytr_bin); return dict(p=m.predict_proba(pls.transform(Xte))[:, 1])
    if name == "ridge":
        m = Ridge(alpha=float(arg)).fit(Xtr, ytr_reg); p = m.predict(Xte); return dict(pr=p[:, 0], pn=p[:, 1])
    if name == "pls_reg":
        m = PLSRegression(n_components=int(arg), scale=False).fit(Xtr, ytr_reg); p = m.predict(Xte); return dict(pr=p[:, 0], pn=p[:, 1])
    if name == "xgb_native":
        m = XGBRegressor(**XGB_BASE, objective="reg:squarederror", multi_strategy="one_output_per_tree", device=device, random_state=SEED, n_jobs=8, verbosity=0)
        m.fit(Xtr, ytr_reg); p = m.predict(Xte); return dict(pr=p[:, 0], pn=p[:, 1])
    if name in ("xgb_multi", "xgb_multi_scaled"):
        kw = dict(XGB_BASE); kw.update(dict(n_estimators=1800, learning_rate=0.025, colsample_bytree=0.172) if name == "xgb_multi_scaled" else {})
        m = MultiOutputRegressor(XGBRegressor(**kw, objective="reg:squarederror", device=device, random_state=SEED, n_jobs=8, verbosity=0)).fit(Xtr, ytr_reg)
        p = m.predict(Xte); return dict(pr=p[:, 0], pn=p[:, 1])
    if name in ("xgb_clf", "xgb_clf_scaled"):
        spw = float((ytr_bin == 0).sum() / max(1, (ytr_bin == 1).sum()))
        kw = dict(XGB_BASE); kw["n_estimators"] = 400
        if name == "xgb_clf_scaled": kw.update(n_estimators=1800, learning_rate=0.025, colsample_bytree=0.172)
        m = XGBClassifier(**kw, objective="binary:logistic", eval_metric="logloss", scale_pos_weight=spw, device=device, random_state=SEED, n_jobs=8, verbosity=0)
        m.fit(Xtr, ytr_bin); return dict(p=m.predict_proba(Xte)[:, 1])
    raise ValueError(model)


def run_trial(tid, d, regions, device):
    kind, feats, model, src = TRIALS[tid]
    td = run / "trials" / tid; (td / "folds").mkdir(parents=True, exist_ok=True)
    if (td / "DONE").exists():
        log(f"{tid}: reuse"); P["done_folds"] += len(regions); return
    atomic_json(td / "config.json", dict(trial=tid, kind=kind, model=model, spec=src, n_features=len(feats) if feats else None, features=feats if feats and len(feats) < 30 else None,
                                         train="balanced tiles of the other nine boxes", test="balanced tiles of the held-out box", seed=SEED,
                                         deep=dict(epochs=DEEP_EPOCHS, batch=DEEP_BATCH) if model.startswith(("cnn", "vit")) else None))
    preds = []
    for i, reg in enumerate(regions):
        P.update(trial=tid, fold=reg); progress()
        fd = td / "folds" / f"{i:02d}_{reg}"; fd.mkdir(exist_ok=True)
        if (fd / "DONE").exists():
            preds.append(pd.read_parquet(fd / "preds.parquet")); P["done_folds"] += 1; continue
        t1 = time.time(); te = (d.region == reg).to_numpy()
        try:
            if model.startswith(("cnn", "vit")):
                out = deep_fold(model, d, te, device, fd)
            else:
                X = d[feats].to_numpy(np.float32); X = np.nan_to_num(X)       # week-9 convention: NaN -> 0
                out = fit_predict(model, X[~te], d.loc[~te, ["tr", "tn"]].to_numpy(np.float32), (d.tc[~te] == "res").to_numpy().astype(int), X[te], device)
        except Exception as e:
            P["failed"] += 1; (fd / "FAILED").write_text(traceback.format_exc()); log(f"{tid} {reg}: FAILED {e!r}"); raise
        q = d.loc[te, ["region", "utm_x", "utm_y", "tc"]].copy()
        if "p" in out:
            q["p_res"] = out["p"]; q["pred3"] = np.where(out["p"] >= 0.5, "res", "nres"); q["pred2"] = q["pred3"]
        else:
            q["pr"], q["pn"] = np.clip(out["pr"], 0, 1), np.clip(out["pn"], 0, 1)
            if not np.isfinite(q[["pr", "pn"]].to_numpy()).all(): raise RuntimeError(f"{tid} {reg}: non-finite predictions")
            q["pred3"] = cls3(q.pr.to_numpy(), q.pn.to_numpy()); q["pred2"] = cls2(q.pr.to_numpy(), q.pn.to_numpy())
        q.to_parquet(fd / "preds.parquet", index=False)
        s = score(q.pred3.to_numpy(), q.pred2.to_numpy(), q.tc.to_numpy(), q.region.to_numpy()); s.pop("by_region")
        s.update(trial=tid, box=reg, n_train=int((~te).sum()), seconds=round(time.time() - t1, 1))
        atomic_json(fd / "metrics.json", s); (fd / "DONE").write_text(now())
        with open(run / f"metrics_{G}.jsonl", "a") as f: f.write(json.dumps(s) + "\n")
        log(f"{tid} {reg}: right {s['right3']:,}/{s['n']:,} ({s['right3'] / s['n']:.3f}) · F1 {s['macro_f1']:.3f} · {s['seconds']}s")
        preds.append(q); P["done_folds"] += 1; P["last"] = now(); progress()
    q = pd.concat(preds, ignore_index=True)
    atomic_json(td / "score.json", score(q.pred3.to_numpy(), q.pred2.to_numpy(), q.tc.to_numpy(), q.region.to_numpy()))
    (td / "DONE").write_text(now())


# ----------------------------------------------------------------- deep models (GPU patch gather)
DEEP_CACHE = {}


def deep_setup(d, device):
    import torch, rasterio
    import build_building_bbox_grid_dataset as bg
    if "boxes" in DEEP_CACHE: return DEEP_CACHE
    boxes = {}
    for reg in sorted(d.region.unique()):
        with rasterio.open(RAST / f"{reg}.tif") as src:
            raw = src.read(); T = src.transform
        v = torch.from_numpy(bg.dequantize(raw).astype(np.float16)).to(device)       # (64,H,W)
        bid = torch.from_numpy(np.load(FEAT / "checkpoints" / f"{reg}_bid.npy")).to(device)
        boxes[reg] = (v, bid, T)
    DEEP_CACHE["boxes"] = boxes
    return DEEP_CACHE


def gather(idx, d_r, d_c, d_b, d_reg, boxes, torch):
    out = []
    off = torch.arange(-7, 9, device=d_r.device)
    for reg, (v, bid, T) in boxes.items():
        m = d_reg[idx] == reg
        if not m.any(): continue
        ii = idx[m]; r = d_r[ii][:, None, None] + off[None, :, None]; c = d_c[ii][:, None, None] + off[None, None, :]
        x = v[:, r, c].permute(1, 0, 2, 3).float()                                         # (B,64,16,16)
        mk = (bid[r, c] == d_b[ii][:, None, None]).float()[:, None]
        out.append((ii, torch.cat([x, mk], 1)))
    ii = torch.cat([o[0] for o in out]); x = torch.cat([o[1] for o in out])
    order = torch.argsort(ii); return ii[order], x[order]


def deep_fold(model, d, te, device, fd):
    import torch, torch.nn as nn
    torch.manual_seed(SEED); np.random.seed(SEED)
    name, _, s2dim = model.partition(":"); s2dim = int(s2dim)
    if name == "cnn":
        spec = importlib.util.spec_from_file_location("w13", ROOT / "scripts/run_week13_ae_grid_cnn_s2_loro.py")
    else:
        spec = importlib.util.spec_from_file_location("w14", ROOT / "scripts/run_week14_ae_grid_vit_s2_loro.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    C = deep_setup(d, device); boxes = C["boxes"]
    if "geo" not in C:
        regs = d.region.to_numpy(); codes = {r: i for i, r in enumerate(sorted(set(regs)))}
        rr = np.empty(len(d), int); cc = np.empty(len(d), int)
        for reg, (_, _, T) in boxes.items():
            m = regs == reg; cc[m] = ((d.utm_x.to_numpy()[m] - T.c) // 10).astype(int); rr[m] = ((T.f - d.utm_y.to_numpy()[m]) // 10).astype(int)
        C["geo"] = (torch.from_numpy(rr).to(device), torch.from_numpy(cc).to(device), torch.from_numpy(d.bidx.to_numpy().astype(np.int32)).to(device))
        C["reg_np"] = regs
    d_r, d_c, d_b = C["geo"]
    # region lookup on GPU via per-box masks
    d_reg = np.asarray(C["reg_np"], dtype=object)

    class RegIdx:                                           # numpy-backed region test for torch index tensors
        def __getitem__(self, idx): return RegView(d_reg[idx.cpu().numpy()], idx.device)

    class RegView:
        def __init__(self, a, dev): self.a, self.dev = a, dev
        def __eq__(self, reg): return torch.from_numpy(self.a == reg).to(self.dev)
    side_ae = d[A].to_numpy(np.float32); side_s2 = np.nan_to_num(d[S2_16].to_numpy(np.float32)) if s2dim else np.zeros((len(d), 0), np.float32)
    tr = ~te
    mu_a, sd_a = side_ae[tr].mean(0), side_ae[tr].std(0) + 1e-6
    mu_s, sd_s = (side_s2[tr].mean(0), side_s2[tr].std(0) + 1e-6) if s2dim else (0, 1)
    SA = torch.from_numpy((side_ae - mu_a) / sd_a).to(device); SS = torch.from_numpy(((side_s2 - mu_s) / sd_s).astype(np.float32)).to(device)
    Y = torch.from_numpy(d[["tr", "tn"]].to_numpy(np.float32)).to(device)
    net = (mod.FootprintCNNFusion(s2_dim=s2dim) if name == "cnn" else mod.FootprintViTFusion(s2_dim=s2dim)).to(device)
    lr = mod.LR
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4); lossf = nn.MSELoss()
    tr_idx = torch.from_numpy(np.nonzero(tr)[0]).to(device); te_idx = torch.from_numpy(np.nonzero(te)[0]).to(device)
    g = torch.Generator(device="cpu").manual_seed(SEED); ri = RegIdx(); hist = []
    for ep in range(DEEP_EPOCHS):
        net.train(); perm = tr_idx[torch.randperm(len(tr_idx), generator=g).to(device)]; tot = 0.0; nb = 0; t1 = time.time()
        for b in range(0, len(perm), DEEP_BATCH):
            ii, x = gather(perm[b:b + DEEP_BATCH], d_r, d_c, d_b, ri, boxes, torch)
            opt.zero_grad(); out = net(x, SA[ii], SS[ii]); loss = lossf(out, Y[ii]); loss.backward(); opt.step()
            if not torch.isfinite(loss): raise RuntimeError("non-finite loss")
            tot += float(loss); nb += 1
            if args.max_steps and nb >= args.max_steps: break
            if nb % 500 == 0:
                progress(extra=dict(epoch=ep + 1, epochs=DEEP_EPOCHS, step=nb, steps_per_epoch=(len(perm) + DEEP_BATCH - 1) // DEEP_BATCH, train_mse=tot / nb))
        hist.append(dict(epoch=ep + 1, train_mse=tot / nb, seconds=round(time.time() - t1, 1)))
        atomic_json(fd / "history.json", hist)
        torch.save(dict(model=net.state_dict(), opt=opt.state_dict(), epoch=ep + 1, seed=SEED), fd / "last.pt.tmp"); os.replace(fd / "last.pt.tmp", fd / "last.pt")
        log(f"  {fd.name} epoch {ep + 1}/{DEEP_EPOCHS}: train MSE {tot / nb:.5f} · {hist[-1]['seconds']}s")
    net.eval(); outs = []
    with torch.no_grad():
        for b in range(0, len(te_idx), 2048):
            ii, x = gather(te_idx[b:b + 2048], d_r, d_c, d_b, ri, boxes, torch); outs.append((ii, net(x, SA[ii], SS[ii])))
    ii = torch.cat([o[0] for o in outs]); p = torch.cat([o[1] for o in outs])[torch.argsort(ii)].float().cpu().numpy()
    return dict(pr=p[:, 0], pn=p[:, 1])


# ----------------------------------------------------------------- extra analyses
def run_transfer(d):
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.cross_decomposition import PLSRegression
    td = run / "trials" / "x_transfer"; td.mkdir(parents=True, exist_ok=True)
    if (td / "DONE").exists(): log("x_transfer: reuse"); return
    regions = sorted(d.region.unique()); rows = []
    X = d[A].to_numpy(np.float32); y = (d.tc == "res").to_numpy().astype(int)
    for s in regions:
        ms = (d.region == s).to_numpy(); sc = StandardScaler().fit(X[ms]); Xs = sc.transform(X[ms])
        lr64 = LogisticRegression(max_iter=2000).fit(Xs, y[ms]); pls = PLSRegression(n_components=9, scale=False).fit(Xs, y[ms].astype(float))
        lr2 = LogisticRegression(max_iter=2000).fit(pls.transform(Xs)[:, :2], y[ms])
        for t in regions:
            if t == s: continue
            mt = (d.region == t).to_numpy(); Xt = sc.transform(X[mt]); tc = np.where(y[mt] == 1, "res", "nres")
            p64 = np.where(lr64.predict(Xt) == 1, "res", "nres"); p2 = np.where(lr2.predict(pls.transform(Xt)[:, :2]) == 1, "res", "nres")
            rows.append(dict(source=s, target=t, f1_lr64=macro_f1(p64, tc), f1_pls2=macro_f1(p2, tc)))
        log(f"x_transfer: source {s} done"); P["last"] = now(); progress()
    r = pd.DataFrame(rows); r.to_csv(td / "transfer_pairs.csv", index=False)
    atomic_json(td / "score.json", dict(pairs=len(r), mean_f1_lr64=float(r.f1_lr64.mean()), mean_f1_pls2=float(r.f1_pls2.mean()),
                                         spec="stage3_transfer.py: fit scaler, PLS(9), LR on source box; test on each other box; balanced tiles"))
    (td / "DONE").write_text(now())


def run_probe(d):
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.model_selection import train_test_split
    td = run / "trials" / "x_probe"; td.mkdir(parents=True, exist_ok=True)
    if (td / "DONE").exists(): log("x_probe: reuse"); return
    rng = np.random.default_rng(SEED); idx = []
    for (r, c), g in d.groupby(["region", "tc"]):
        idx += list(rng.choice(g.index.to_numpy(), size=min(2000, len(g)), replace=False))
    s = d.loc[idx]; X = s[A].to_numpy(np.float32); ym = s.region.to_numpy(); yb = (s.tc == "res").to_numpy().astype(float)
    tr, te = train_test_split(np.arange(len(s)), test_size=0.2, stratify=ym, random_state=SEED)
    sc = StandardScaler().fit(X[tr]); Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
    pls = PLSRegression(n_components=32, scale=False).fit(Xtr, yb[tr])
    out = {}
    for name, a, b in [("raw64", Xtr, Xte), ("pls2", pls.transform(Xtr)[:, :2], pls.transform(Xte)[:, :2]), ("pls9", pls.transform(Xtr)[:, :9], pls.transform(Xte)[:, :9])]:
        m = LogisticRegression(max_iter=400).fit(a, ym[tr]); out[name] = float((m.predict(b) == ym[te]).mean())
    out.update(n=len(s), chance=1 / len(set(ym)), spec="stage4_explain.py: 2,000 tiles per box per class, 80/20 stratified by box (not held out by box)")
    atomic_json(td / "score.json", out); (td / "DONE").write_text(now()); log(f"x_probe: {out}")


def run_cue_auc(d):
    from sklearn.metrics import roc_auc_score
    td = run / "trials" / "x_cue_auc"; td.mkdir(parents=True, exist_ok=True)
    if (td / "DONE").exists(): log("x_cue_auc: reuse"); return
    s = d[d.s2_ok == 1]; y = (s.tc == "nres").to_numpy().astype(int)
    out = {c: float(roc_auc_score(y, np.nan_to_num(s[c].to_numpy()))) for c in CUES}
    folded = {c: dict(auc=max(v, 1 - v), higher_means="non-residential" if v >= 0.5 else "residential") for c, v in out.items()}
    atomic_json(td / "score.json", dict(auc_nres=out, auc_direction_free=folded, n=len(s),
                                         spec="roc_auc(non-residential, feature) on balanced tiles with s2_ok; deck reports max(AUC, 1-AUC)")); (td / "DONE").write_text(now())
    log("x_cue_auc: " + json.dumps({k: round(v, 3) for k, v in out.items()}))


# ----------------------------------------------------------------- aggregate
def aggregate():
    S18 = json.loads((W18 / "summary.json").read_text())
    rows = []
    for td in sorted((run / "trials").iterdir()):
        if not (td / "score.json").exists() or td.name.startswith("x_"): continue
        s = json.loads((td / "score.json").read_text()); c = json.loads((td / "config.json").read_text())
        rows.append(dict(trial=td.name, kind=c["kind"], spec=c["spec"], n=s["n"], right3=s["right3"] / s["n"], right2=s["right2"] / s["n"], macro_f1=s["macro_f1"],
                         res_right=s["res"]["right3"] / s["res"]["n"], nres_right=s["nres"]["right3"] / s["nres"]["n"],
                         **{f"box_{r}": v["right3"] / v["n"] for r, v in s["by_region"].items()}))
    g = S18["ghsl"]["score"]
    rows.append(dict(trial="ghsl_baseline", kind="baseline", spec="GHS-BUILT-S + NRES 2018 on its own grid (week 18)", n=g["n"], right3=g["right3"] / g["n"], right2=g["right2"] / g["n"],
                     macro_f1=None, res_right=g["res"]["right3"] / g["res"]["n"], nres_right=g["nres"]["right3"] / g["nres"]["n"],
                     **{f"box_{r}": v["right3"] / v["n"] for r, v in g["by_region"].items()}))
    df = pd.DataFrame(rows); df.to_csv(run / "results.csv", index=False)
    extra = {n: json.loads((run / "trials" / n / "score.json").read_text()) for n in ["x_transfer", "x_probe", "x_cue_auc"] if (run / "trials" / n / "score.json").exists()}
    trials_done = [r["trial"] for r in rows]
    missing = [t for t in list(TRIALS) + ["x_transfer", "x_probe", "x_cue_auc"] if not (run / "trials" / t / "DONE").exists()]
    atomic_json(run / "summary.json", dict(status="completed" if not missing else "incomplete", missing=missing, results=rows, extra=extra,
                                           ground_truth=str(W18), features=str(FEAT), finished_at=now()))
    if not missing: (run / "DONE").write_text(now())
    log(f"aggregate: {len(rows)} rows · missing {missing}")


def main():
    if args.aggregate:
        aggregate(); return
    (run / f"job_{G}.pid").write_text(str(os.getpid()))
    (run / f"launch_{G}.txt").write_text(f"started_at={now()}\nargv={sys.argv}\ndevice={args.device}\nfeatures={FEAT}\nweek18={W18}\n")
    assert (FEAT / "DONE").exists(), "run scripts/build_week19_tile_features.py first"
    trials = [t for t in GROUPS[G] if not args.only or t in args.only.split(",")]
    need = sorted(set(sum([TRIALS[t][1] or [] for t in trials if t in TRIALS], [])) | set(A) | (set(S2_16) if G == "deep" else set()) | set(CUES if G == "classical" else []))
    d = load_tiles([c for c in need if c not in ("region", "utm_x", "utm_y", "tr", "tn", "tc", "bal", "bidx")])
    regions = sorted(d.region.unique())[: args.folds or None]
    P["total_folds"] = len([t for t in trials if t in TRIALS]) * len(regions); progress()
    log(f"group {G}: {len(d):,} balanced tiles · {len(regions)} boxes · trials {trials}")
    for t in trials:
        if t == "x_transfer": run_transfer(d)
        elif t == "x_probe": run_probe(d)
        elif t == "x_cue_auc": run_cue_auc(d)
        else: run_trial(t, d, regions, args.device)
    (run / f"DONE_{G}").write_text(now()); progress("completed"); log(f"group {G} done")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        (run / f"FAILED_{G}").write_text(f"{now()}\n{e!r}\n{traceback.format_exc()}"); log("FAILED: " + repr(e)); progress("failed"); raise
