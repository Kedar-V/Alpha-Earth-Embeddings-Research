#!/usr/bin/env python3
"""Slide figures for presentation/build_deck_kyle.js, drawn with matplotlib per the repo's data-visualization-principles skill.

Each PNG is sized to the exact space it fills on the slide (so 12 pt here is 12 pt on the slide). No figure titles: the slide
title carries the claim; a short muted subtitle names the measure. Colours: deck theme — teal = the best AlphaEarth model or
the focal series, navy = GHSL, grey = context, teal/ochre = residential/non-residential classes.
Data: presentation/deck_kyle_data.json (build_deck_kyle_data.py) and outputs/week18_smod_mix/smod_mix.json.
  python presentation/make_deck_figures.py
"""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

H = Path(__file__).resolve().parent
D = json.loads((H / "deck_kyle_data.json").read_text())
SM = json.loads((H.parent / "outputs/week18_smod_mix/smod_mix.json").read_text())
OUT = H / "figures/deck"; OUT.mkdir(parents=True, exist_ok=True)
NAVY, SLATE, TEAL, AMBER, GREY, LIGHT, RULE = "#0B2238", "#4B5A6E", "#2B9DB0", "#C27A2C", "#C9D0D7", "#EEF1F4", "#E2E2E2"
RES_C, NRES_C, EMPTY_C = "#2B9DB0", "#C27A2C", "#8A95A1"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "text.color": NAVY, "axes.edgecolor": RULE, "axes.labelcolor": SLATE,
                     "xtick.color": SLATE, "ytick.color": SLATE, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 220})
CARD = (8.0, 4.39)      # inner size of an 8.3 x 4.65 in figure card
HALF = (5.65, 4.39)     # inner size of a 5.95 x 4.65 in half card
CLS = {"res": "Residential", "nres": "Non-residential", "empty": "Empty"}
M = D["metrics"]
pct = lambda v, d=1: f"{100 * v:.{d}f}%"

def new(size):
    fig, ax = plt.subplots(figsize=size); return fig, ax
def subtitle(fig, text):
    fig.text(0.0, 0.985, text, ha="left", va="top", fontsize=11.5, color=SLATE, transform=fig.transFigure)
def bare(ax):
    for s in ("left", "bottom"): ax.spines[s].set_visible(False)
    ax.tick_params(length=0); ax.xaxis.set_visible(False)
def save(fig, name, top=0.9):
    fig.subplots_adjust(top=top); fig.savefig(OUT / f"{name}.png", facecolor="white"); plt.close(fig); print("wrote", name)

# ---------- ranked model bars: best AlphaEarth teal, GHSL navy, rest grey; direct value labels
def ranked(items, size, fmt, sub, name, lower_better=False, left=0.36):
    items = sorted(items, key=lambda d: d[1], reverse=not lower_better)[::-1]          # best at the top
    fig, ax = new(size)
    y = np.arange(len(items)); vals = [v for _, v, _ in items]
    cols = [TEAL if r == "best" else NAVY if r == "ghsl" else GREY for _, _, r in items]
    ax.barh(y, vals, color=cols, height=0.66)
    xmax = max(vals) * 1.25
    for i, (n, v, r) in enumerate(items):
        ax.text(v + xmax * 0.012, i, fmt(v), va="center", fontsize=11.5, color=TEAL if r == "best" else NAVY, weight="bold" if r != "other" else "normal")
    ax.set_yticks(y, [n for n, _, _ in items], fontsize=11.5)
    for t, (_, _, r) in zip(ax.get_yticklabels(), items):
        if r != "other": t.set_weight("bold"); t.set_color(TEAL if r == "best" else NAVY)
    ax.set_xlim(0, xmax); bare(ax); subtitle(fig, sub)
    fig.subplots_adjust(left=left, right=0.98, bottom=0.03); save(fig, name, top=0.88)

def models(m, best, key):
    return [(v["name"], v[key], "best" if k == best else "other") for k, v in m.items()]

w19, w20, g19, g20 = M["week19"], M["week20"], M["ghsl19"], M["ghsl20"]
b19 = max(w19, key=lambda k: w19[k]["right"]); b20 = M["best20"]
ranked(models(w19, b19, "right") + [("GHSL", g19["right"], "ghsl")], CARD, pct, "Share of cells right, ten held-out US boxes (week 19, no empty cells)", "class_right_w19")
ranked(models(w20, b20, "right") + [("GHSL", g20["right"], "ghsl")], CARD, pct, "Share of cells right, ten held-out US boxes, three equal classes (week 20)", "class_right_w20")
clf = M["week19_clf"]; bc = max(clf, key=lambda k: clf[k]["macro_f1"])
ranked([(v["name"], v["macro_f1"], "best" if k == bc else "other") for k, v in clf.items()] + [("GHSL", g19["macro_f1"], "ghsl")], CARD,
       lambda v: f"{v:.3f}", "Macro F1 of models trained as classifiers, ten held-out US boxes (building cells)", "class_f1_clf_w19")
m19 = min(w19, key=lambda k: w19[k]["mae"]); m20 = min(w20, key=lambda k: w20[k]["mae"])
ranked(models(w19, m19, "mae") + [("GHSL", g19["mae"], "ghsl")], HALF, lambda v: f"{v:.3f}", "US, without empty cells: share error, lower is better", "mae_w19", lower_better=True, left=0.5)
ranked(models(w20, m20, "mae") + [("GHSL", g20["mae"], "ghsl")], HALF, lambda v: f"{v:.3f}", "US, with empty cells: share error, lower is better", "mae_w20", lower_better=True, left=0.5)

# ---------- confusion matrices, row-normalised, single-hue ramp (one figure per product)
RAMP = mpl.colors.LinearSegmentedColormap.from_list("teal", ["#FFFFFF", TEAL])
def confusion(cm, sub, name):
    keys = ["res", "nres", "empty"]; A = np.array([[cm[t][p] for p in keys] for t in keys])
    fig, ax = plt.subplots(figsize=(5.35, 3.55))
    ax.imshow(A, cmap=RAMP, vmin=0, vmax=0.9)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{100 * A[i, j]:.0f}%", ha="center", va="center", fontsize=15, weight="bold" if i == j else "normal",
                    color="white" if A[i, j] > 0.55 else NAVY)
    ax.set_xticks(range(3), ["Residential", "Non-\nresidential", "Empty"], fontsize=11.5); ax.set_yticks(range(3), [CLS[k] for k in keys], fontsize=11.5)
    ax.xaxis.tick_top(); ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_xticks(np.arange(-.5, 3), minor=True); ax.set_yticks(np.arange(-.5, 3), minor=True); ax.grid(which="minor", color="white", lw=3); ax.tick_params(which="minor", length=0)
    fig.text(0.0, 0.0, sub, ha="left", va="bottom", fontsize=10.5, color=SLATE)
    fig.subplots_adjust(left=0.3, right=0.99, top=0.86, bottom=0.1); fig.savefig(OUT / f"{name}.png", facecolor="white"); plt.close(fig); print("wrote", name)
confusion(M["confusion20"]["best"], "Row = true class · column = called · rows add to 100%", "confusion_best_w20")
confusion(M["confusion20"]["ghsl"], "Row = true class · column = called · rows add to 100%", "confusion_ghsl_w20")

# ---------- urbanisation: share of scored cells in GHS-SMOD urban centres, by box and class (dot plot from 50%)
NAME = {b["key"]: b["name"] for b in D["boxes"]}
pb = sorted(SM["per_box"], key=lambda r: min(r["res_urban_centre"], r["nres_urban_centre"]))[::-1]
fig, ax = new(CARD); y = np.arange(len(pb))[::-1]
for yi, r in zip(y, pb):
    ax.plot([100 * r["res_urban_centre"], 100 * r["nres_urban_centre"]], [yi, yi], color=GREY, lw=2, zorder=1)
    ax.scatter(100 * r["res_urban_centre"], yi, s=60, color=RES_C, zorder=2); ax.scatter(100 * r["nres_urban_centre"], yi, s=60, color=NRES_C, zorder=2)
ax.set_yticks(y, [NAME[r["box"]] for r in pb], fontsize=11.5); ax.set_xlim(75, 101); ax.set_xticks([75, 80, 85, 90, 95, 100], [f"{v}%" for v in (75, 80, 85, 90, 95, 100)])
ax.tick_params(length=0); ax.spines["left"].set_visible(False); ax.grid(axis="x", color=RULE, lw=.6); ax.set_axisbelow(True)
atl = next(r for r in pb if r["box"] == "Atlanta_SE")
ax.annotate(f"{atl['gap_urban_centre_pts']:.1f}-point gap", (100 * (atl["res_urban_centre"] + atl["nres_urban_centre"]) / 2, y[[r["box"] for r in pb].index("Atlanta_SE")]),
            xytext=(0, 12), textcoords="offset points", ha="center", fontsize=11, color=SLATE)
subtitle(fig, "Share of scored cells in GHS-SMOD urban centres (axis starts at 75%)")
fig.text(0.56, 0.93, "Residential", color=RES_C, fontsize=11.5, weight="bold", va="top"); fig.text(0.72, 0.93, "Non-residential", color=NRES_C, fontsize=11.5, weight="bold", va="top")
fig.subplots_adjust(left=0.2, right=0.97, bottom=0.08); save(fig, "urban_by_box", top=0.85)

# ---------- week-20 cells per class per box (residential = non-residential = empty)
W = D["week20"]; pbx = sorted(W["per_box"], key=lambda b: b["cells_per_class"])
fig, ax = plt.subplots(figsize=(6.3, 4.19)); y = np.arange(len(pbx))
ax.barh(y, [b["cells_per_class"] for b in pbx], color=SLATE, height=.62)
for i, b in enumerate(pbx): ax.text(b["cells_per_class"] + 1500, i, f"{b['cells_per_class']:,}", va="center", fontsize=11, color=NAVY)
ax.set_yticks(y, [b["name"] for b in pbx], fontsize=11.5); ax.set_xlim(0, max(b["cells_per_class"] for b in pbx) * 1.22); bare(ax)
subtitle(fig, "Cells per class in each box (residential = non-residential = empty)")
fig.subplots_adjust(left=0.24, right=0.98, bottom=0.03); save(fig, "cells_per_box_w20", top=0.88)

# ---------- share error per held-out US box: best AlphaEarth (teal) vs GHSL (navy), both setups, same box order
NAME = {b["key"]: b["name"] for b in D["boxes"]}
def best_mae(m): return min(m, key=lambda k: m[k]["mae"])
k19, k20 = best_mae(w19), best_mae(w20)
order = sorted(w19[k19]["mae_by_box"], key=lambda r: w19[k19]["mae_by_box"][r])     # box order: week-19 AlphaEarth error, lowest first
fig, axs = plt.subplots(1, 2, figsize=(11.8, 4.39), sharey=True)
for ax, (m, k, g, sub) in zip(axs, [(w19, k19, g19, "Without empty cells"), (w20, k20, g20, "With empty cells")]):
    A, G = m[k]["mae_by_box"], g["mae_by_box"]; y = np.arange(len(order))[::-1]
    for yi, r in zip(y, order):
        ax.plot([A[r], G[r]], [yi, yi], color=GREY, lw=2, zorder=1)
        ax.scatter(A[r], yi, s=70, color=TEAL, zorder=2); ax.scatter(G[r], yi, s=70, color=NAVY, zorder=2)
    n_ae = sum(A[r] < G[r] for r in order)
    ax.set_xlim(0.10, 0.32); ax.set_xticks([0.10, 0.15, 0.20, 0.25, 0.30]); ax.grid(axis="x", color=RULE, lw=.6); ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False); ax.tick_params(length=0)
    ax.set_title(f"{sub}: closer in {n_ae} of 10", loc="left", fontsize=12.5, color=NAVY, weight="bold", pad=26)
    ax.text(0, 1.02, m[k]["name"], transform=ax.transAxes, color=TEAL, fontsize=11.5, weight="bold", va="bottom")
    ax.text(0.5, 1.02, "GHSL", transform=ax.transAxes, color=NAVY, fontsize=11.5, weight="bold", va="bottom")
    ax.set_xlabel("share error per cell (lower is better; axis starts at 0.10)", fontsize=11)
axs[0].set_yticks(np.arange(len(order))[::-1], [NAME[r] for r in order], fontsize=11.5)
fig.subplots_adjust(left=0.11, right=0.99, top=0.84, bottom=0.14, wspace=0.08)
fig.savefig(OUT / "mae_by_box.png", facecolor="white"); plt.close(fig); print("wrote mae_by_box")

# ---------- India (week 21): macro F1 per held-out city, GHSL (navy) vs AlphaEarth (grey) vs AlphaEarth + S2 (teal); same tiles
I = D["india"]; T = I["trials"]; GI = I["ghsl"]
ae, ae2, gh = T["r_xgb_ae"]["macro_f1_by_city"], T["r_xgb_ae_s2"]["macro_f1_by_city"], GI["macro_f1_by_city"]
order = sorted(ae2, key=lambda c: ae2[c])                       # best AlphaEarth + S2 at the top
fig, ax = plt.subplots(figsize=(11.8, 4.39)); y = np.arange(len(order))
for yi, c in zip(y, order):
    lo, hi = min(ae[c], gh[c], ae2[c]), max(ae[c], gh[c], ae2[c])
    ax.plot([lo, hi], [yi, yi], color=RULE, lw=2.2, zorder=1)
    ax.scatter(ae[c], yi, s=70, color=GREY, zorder=2); ax.scatter(gh[c], yi, s=70, color=NAVY, zorder=3); ax.scatter(ae2[c], yi, s=90, color=TEAL, zorder=4)
    ax.text(ae2[c] + 0.008, yi, f"{ae2[c]:.2f}", va="center", fontsize=11, color=TEAL, weight="bold")
ax.set_yticks(y, order, fontsize=11.5); ax.set_xlim(0.38, 0.92); ax.set_xticks(np.arange(0.4, 0.95, 0.1))
ax.grid(axis="x", color=RULE, lw=.6); ax.set_axisbelow(True); ax.spines["left"].set_visible(False); ax.tick_params(length=0)
ax.set_xlabel("macro F1, residential vs non-residential (axis starts at 0.38; 0.5 ≈ chance on balanced tiles)", fontsize=11)
for x0, txt, col in [(0.0, f"AlphaEarth + S2  (mean {T['r_xgb_ae_s2']['macro_f1_city_mean']:.2f})", TEAL),
                     (0.36, f"GHSL  (mean {GI['macro_f1_city_mean']:.2f})", NAVY), (0.6, f"AlphaEarth alone  (mean {T['r_xgb_ae']['macro_f1_city_mean']:.2f})", SLATE)]:
    ax.text(x0, 1.03, txt, transform=ax.transAxes, color=col, fontsize=11.5, weight="bold", va="bottom")
fig.subplots_adjust(left=0.1, right=0.99, top=0.88, bottom=0.13); fig.savefig(OUT / "india_city_f1.png", facecolor="white"); plt.close(fig); print("wrote india_city_f1")

# ---------- India ablation: mean macro F1 over the 10 held-out cities by input set; GHSL navy, the shape-only bar teal (the finding)
abl = [(T[k]["name"], T[k]["macro_f1_city_mean"], "best" if k == "ab_shape" else "other")
       for k in ["r_xgb_ae", "r_xgb_ae_s2", "r_xgb_rings_s2", "ab_shape", "ab_img", "ab_score", "ab_ae_shape", "ab_ae_img"]]
ranked(abl + [("GHSL", GI["macro_f1_city_mean"], "ghsl")], CARD, lambda v: f"{v:.3f}",
       "Macro F1, mean of 10 held-out India cities, by input set (XGBoost, same tiles)", "india_ablation", left=0.38)

# ---------- F1 at US level (two half panels) and per held-out US box (dot plot), mirroring the MAE figures
clf = M["week19_clf"]; bc = max(clf, key=lambda k: clf[k]["macro_f1"]); b20f = max(w20, key=lambda k: w20[k]["macro_f1"])
ranked([(v["name"], v["macro_f1"], "best" if k == bc else "other") for k, v in clf.items()] + [("GHSL", g19["macro_f1"], "ghsl")], HALF,
       lambda v: f"{v:.3f}", "US, trained as classifiers (no empty cells): macro F1", "f1_us_clf", left=0.57)
ranked(models(w20, b20f, "macro_f1") + [("GHSL", g20["macro_f1"], "ghsl")], HALF, lambda v: f"{v:.3f}", "US, with empty cells (3 classes): macro F1", "f1_us_w20", left=0.5)
orderf = sorted(clf[bc]["f1_by_box"], key=lambda r: -clf[bc]["f1_by_box"][r])
fig, axs = plt.subplots(1, 2, figsize=(11.8, 4.39), sharey=True)
for ax, (A, G, nm, sub) in zip(axs, [(clf[bc]["f1_by_box"], g19["f1_by_box"], clf[bc]["name"], "No empty cells"), (w20[b20f]["f1_by_box"], g20["f1_by_box"], w20[b20f]["name"], "With empty cells")]):
    y = np.arange(len(orderf))[::-1]
    for yi, r in zip(y, orderf):
        ax.plot([A[r], G[r]], [yi, yi], color=GREY, lw=2, zorder=1); ax.scatter(A[r], yi, s=70, color=TEAL, zorder=2); ax.scatter(G[r], yi, s=70, color=NAVY, zorder=2)
    n_ae = sum(A[r] > G[r] for r in orderf)
    ax.set_xlim(0.40, 0.95); ax.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9]); ax.grid(axis="x", color=RULE, lw=.6); ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False); ax.tick_params(length=0)
    ax.set_title(f"{sub}: higher in {n_ae} of 10", loc="left", fontsize=12.5, color=NAVY, weight="bold", pad=26)
    ax.text(0, 1.02, nm, transform=ax.transAxes, color=TEAL, fontsize=11.5, weight="bold", va="bottom")
    ax.text(0.78, 1.02, "GHSL", transform=ax.transAxes, color=NAVY, fontsize=11.5, weight="bold", va="bottom")
    ax.set_xlabel("macro F1 (higher is better; axis starts at 0.40)", fontsize=11)
axs[0].set_yticks(np.arange(len(orderf))[::-1], [NAME[r] for r in orderf], fontsize=11.5)
fig.subplots_adjust(left=0.11, right=0.99, top=0.84, bottom=0.14, wspace=0.08)
fig.savefig(OUT / "f1_by_box.png", facecolor="white"); plt.close(fig); print("wrote f1_by_box")
