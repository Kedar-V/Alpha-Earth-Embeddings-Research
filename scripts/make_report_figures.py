"""Static PNG figures for docs/reports/joint_training_economic_indicators.md, drawn from the run outputs.

Usage: PYTHONPATH=src .venv/bin/python scripts/make_report_figures.py [out_dir]
Inputs (override with env vars):
  JOINT   joint k-fold root (report/by_region.csv, report/econ/*)
  FT_IND, FT_AFR   fine-tune LORO dirs (report/test_by_region.csv, same test tiles as the joint model)
  US_LORO          US-only source LORO dir (report/test_by_region.csv)
  STRAT            joint k-fold root trained with economic stratified sampling (same folds as JOINT)
  STRATA           per-tile GDP band / within-city RWI fifth table used for the sampling
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

JOINT = Path(os.environ.get("JOINT", "/scratch/kv133/ae_landuse/outputs/joint_kfold10_olmo_l1_20261214_102031"))
FT_IND = Path(os.environ.get("FT_IND", "/scratch/kv133/ae_landuse/outputs/l1_rerun_20261207_231243/ft_olmo_tile_IND"))
FT_AFR = Path(os.environ.get("FT_AFR", "/scratch/kv133/ae_landuse/outputs/l1_rerun_20261207_231243/ft_olmo_tile_AFRICA"))
STRAT = Path(os.environ.get("STRAT", "/scratch/kv133/ae_landuse/outputs/joint_kfold10_olmo_l1_econstrata_t05_20261217_235810"))
STRATA = Path(os.environ.get("STRATA", "/scratch/kv133/ae_landuse/pipeline_data/strata/joint_econ_v1/strata.parquet"))
US_LORO = Path(os.environ.get("US_LORO", "/data/users/kv133/Alpha-Earth-Embeddings-Research/outputs/"
                                         "clean_pipeline_olmoearth/source_loro/usa_polyfree_l1_olmo_20261203_140611"))

# chart chrome (dataviz reference palette, light mode)
BLUE, GREY = "#257de0", "#8c8c8c"
GOOD, BAD = "#0aac23", "#dc3c3d"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "xtick.major.size": 0, "ytick.major.size": 0, "savefig.facecolor": "white",
})

US_NAMES = {"Atlanta_SE": "Atlanta", "Boston_NE": "Boston", "Chicago_MW": "Chicago", "Denver_W": "Denver",
            "Houston_S": "Houston", "LA_W": "Los Angeles", "NYC_NE": "New York", "Phoenix_SW": "Phoenix",
            "SF_W": "San Francisco", "Seattle_NW": "Seattle"}
COUNTRY = {"EGY": "Egypt", "GHA": "Ghana", "IND": "India", "KEN": "Kenya", "NGA": "Nigeria", "ZAF": "South Africa",
           "USA": "US"}


def city(region: str) -> str:
    if region in US_NAMES:
        return US_NAMES[region]
    return region.split("_", 1)[1].replace("_", " ").title()


def group(region: str) -> str:
    if region in US_NAMES:
        return "US"
    return "India" if region.startswith("IND_") else "Africa"


def clean(ax, grid_axis="y"):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def header(fig, title, lines, y=0.985):
    fig.text(0.012, y, title, fontsize=13, fontweight="bold", va="top")
    for i, s in enumerate(lines):
        fig.text(0.012, y - 0.035 - i * 0.028, s, fontsize=9.5, color=INK2, va="top")


def legend_lines(fig, y, items, kind="line"):
    """Legend row: items = [(label, color)]."""
    x = 0.012
    for lab, col in items:
        if kind == "line":
            fig.add_artist(plt.Line2D([x, x + 0.025], [y, y], color=col, lw=2, transform=fig.transFigure))
        else:
            fig.add_artist(plt.Line2D([x + 0.012], [y], marker="o", ms=6, color=col, lw=0, transform=fig.transFigure))
        fig.text(x + 0.032, y, lab, fontsize=9.5, va="center")
        x += 0.032 + 0.0085 * len(lab) + 0.03


# ---------------------------------------------------------------- 1. per-city gains vs the comparison model
def fig_city_gains(out: Path) -> None:
    j = pd.read_csv(JOINT / "report/by_region.csv")
    comp = pd.concat([pd.read_csv(d / "report/test_by_region.csv") for d in (FT_IND, FT_AFR, US_LORO)])
    m = j.merge(comp[["region", "n_vit", "soft_mae_vit", "macro_f1_vit"]], on="region", suffixes=("", "_c"))
    assert len(m) == len(j) == 37 and (m["n_vit"] == m["n_vit_c"]).all(), "comparison must use the same test tiles"
    m["dm"] = m["soft_mae_vit_c"] - m["soft_mae_vit"]
    m["df"] = m["macro_f1_vit"] - m["macro_f1_vit_c"]
    m["grp"] = m["region"].map(group)
    m["city"] = m["region"].map(city)
    base = {"India": "fine-tuned model", "Africa": "fine-tuned model", "US": "US-only model"}

    rows = []  # (label, dm, df, is_header)
    for g in ("India", "Africa", "US"):
        s = m[m["grp"] == g].sort_values("dm", ascending=False)
        rows.append((f"{g}: joint model vs {base[g]}, lower soft MAE in {(s['dm'] > 0).sum()} of {len(s)}", 0, 0, True))
        rows += [(r.city, r.dm, r.df, False) for r in s.itertuples()]
    n = len(rows)
    fig = plt.figure(figsize=(9, 0.205 * n + 2.1))
    top = 1 - 1.75 / fig.get_figheight()
    axm = fig.add_axes([0.20, 0.02, 0.33, top - 0.04])
    axf = fig.add_axes([0.62, 0.02, 0.33, top - 0.04])
    better = (m["dm"] > 0).sum()
    header(fig, "Joint training lowers error in most held-out cities",
           [f"The joint model has lower soft MAE than the comparison model in {better} of {len(m)} cities.",
            "Comparison model: the fine-tuned model in India and Africa, the US-only model in the US.",
            "Green: joint model better. Red: joint model worse. Bars past the axis end show their value."])
    caps = {axm: (-0.03, 0.06), axf: (-0.06, 0.12)}
    for ax, key, ttl in ((axm, 2, "Soft MAE reduction (positive = joint lower)"),
                         (axf, 3, "Macro F1 gain (positive = joint higher)")):
        lo, hi = caps[ax]
        for i, r in enumerate(rows):
            y = n - 1 - i
            if r[3]:
                continue
            v = r[1] if key == 2 else r[2]
            ax.barh(y, np.clip(v, lo, hi), height=0.72, color=GOOD if v >= 0 else BAD, alpha=0.75, lw=0)
            if v > hi:
                ax.text(hi, y, f" +{v:.3f}", va="center", fontsize=8)
        ax.set_xlim(lo, hi + (0.012 if key == 2 else 0.024))
        ax.set_ylim(-0.6, n - 0.4)
        ax.axvline(0, color=AXIS, lw=1)
        ax.set_yticks([])
        ax.xaxis.tick_top()
        ax.set_title(ttl, fontsize=9.5, fontweight="bold", loc="left", pad=14)
        clean(ax, "x")
        ax.spines["bottom"].set_visible(False)
    for i, r in enumerate(rows):
        y = n - 1 - i
        if r[3]:
            axm.annotate(r[0], (0.012, y), xycoords=("figure fraction", "data"), fontsize=9.5,
                         fontweight="bold", va="center")
        else:
            axm.text(-0.033, y, r[0], ha="right", va="center", fontsize=8.5)
    fig.savefig(out, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- 2. F1 vs GDP per capita across cities
def fig_f1_gdp(out: Path) -> None:
    c = pd.read_csv(JOINT / "report/econ/gdppc/by_city.csv")
    c["city"] = c["region"].map(city)
    x = c["value_median"].to_numpy()
    rj, pj = spearmanr(x, c["macro_f1_model"])
    rg, pg = spearmanr(x, c["macro_f1_ghsl"])
    fig = plt.figure(figsize=(9, 6))
    ax = fig.add_axes([0.08, 0.1, 0.78, 0.66])
    header(fig, "GHSL accuracy increases with city wealth, but joint model accuracy does not",
           [f"Macro F1 per held-out city. Spearman ρ across {len(c)} cities: GHSL {rg:.2f} (p = {pg:.4f}), "
            f"joint model {rj:.2f} (p = {pj:.2f}).",
            "Thin vertical lines join the two scores of each city. Straight lines are least-squares fits on log GDP."])
    legend_lines(fig, 0.82, [("Joint model", BLUE), ("GHSL", GREY)], kind="dot")
    ax.vlines(x, c["macro_f1_model"], c["macro_f1_ghsl"], color=GRID, lw=1.5, zorder=1)
    for col, colr, lab in (("macro_f1_ghsl", GREY, "GHSL"), ("macro_f1_model", BLUE, "Joint model")):
        y = c[col].to_numpy()
        ax.scatter(x, y, s=30, color=colr, edgecolor="white", linewidth=1, zorder=3)
        b, a = np.polyfit(np.log10(x), y, 1)
        xs = np.array([x.min(), x.max()])
        ys = a + b * np.log10(xs)
        ax.plot(xs, ys, color=colr, lw=2, zorder=2)
        ax.text(xs[1] * 1.06, ys[1], lab, color=BLUE if colr == BLUE else INK2, fontsize=9.5, fontweight="bold",
                va="center")
    for name, col, lab in (("Aswan", "macro_f1_model", "Joint model"), ("Chennai", "macro_f1_ghsl", "GHSL")):
        r = c[c["city"] == name].iloc[0]
        ax.text(r["value_median"] * 1.07, r[col], f"{name} ({lab})", fontsize=8.5, color=INK2, va="center")
    ax.set_xscale("log")
    ax.set_xlim(3000, 260000)
    ax.set_ylim(0.3, 1.0)
    ax.set_xticks([3000, 10000, 30000, 100000])
    ax.set_xticklabels(["$3k", "$10k", "$30k", "$100k"])
    ax.minorticks_off()
    ax.set_xlabel("GDP per capita, city median, 2022 PPP dollars (log scale)")
    ax.set_ylabel("Macro F1")
    clean(ax)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"  GDP: spearman joint {rj:.2f} (p={pj:.3f}), GHSL {rg:.2f} (p={pg:.5f})")


def small_multiples(df, panels, key, ncol, title, lines, out, ylim, yticks, figsize, panel_note):
    nrow = int(np.ceil(len(panels) / ncol))
    fig = plt.figure(figsize=figsize)
    header(fig, title, lines)
    legend_lines(fig, 1 - 0.95 / figsize[1], [("Joint model", BLUE), ("GHSL", GREY)])
    top = 1 - 1.85 / figsize[1]
    gs = fig.add_gridspec(nrow, ncol, left=0.07, right=0.98, bottom=0.05, top=top, hspace=0.75, wspace=0.18)
    for i, p in enumerate(panels):
        ax = fig.add_subplot(gs[i // ncol, i % ncol])
        d = df[df[key] == p].sort_values("q")
        for col, colr in (("macro_f1_ghsl", GREY), ("macro_f1_model", BLUE)):
            ax.plot(d["q"], d[col], color=colr, lw=2, marker="o", ms=4)
        ch = d["macro_f1_model"].iloc[-1] - d["macro_f1_model"].iloc[0]
        ax.set_title(f"{p}\n", loc="left", fontsize=10, fontweight="bold")
        ax.text(0, 1.06, f"{panel_note} {'+' if ch >= 0 else '−'}{abs(ch):.3f}", transform=ax.transAxes,
                fontsize=8.5, color=INK2)
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        if i % ncol:
            ax.set_yticklabels([])
        ax.set_xticks([1, 5])
        ax.set_xticklabels(["Poorest", "Richest"])
        ax.set_xlim(0.8, 5.2)
        clean(ax)
    fig.savefig(out, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- 3. RWI fifths within each country
def fig_rwi(out: Path) -> None:
    q = pd.read_csv(JOINT / "report/econ/rwi/by_quintile_country.csv")
    q = q[q["country"] != "all (pooled)"].rename(columns={"q_country": "q"})
    q["country"] = q["country"].map(lambda s: COUNTRY.get(s, s))
    cs = sorted(q["country"].unique())
    falls = sum(q[(q.country == c) & (q.q == 5)].macro_f1_model.iloc[0] < q[(q.country == c) & (q.q == 1)].macro_f1_model.iloc[0]
                for c in cs)
    small_multiples(q, cs, "country", 3, "Within countries, the joint model does slightly worse in richer neighborhoods",
                    ["Macro F1 by wealth fifth within each country (Meta Relative Wealth Index).",
                     f"Number under each name: joint model change, poorest to richest (lower in {falls} of {len(cs)})."],
                    out, (0.5, 0.95), [0.5, 0.6, 0.7, 0.8, 0.9], (9, 6.6), "joint")


# ---------------------------------------------------------------- 4. US household income fifths
def fig_us_income(out: Path) -> None:
    us = pd.read_csv(JOINT / "report/econ/acs_income/by_quintile_country.csv")
    us = us[us["country"] == "USA"].rename(columns={"q_country": "q"}).assign(panel="US-wide fifths")
    cq = pd.read_csv(JOINT / "report/econ/acs_income/by_quintile_city.csv").rename(columns={"q_city": "q"})
    cq["panel"] = cq["region"].map(lambda r: "Within-city fifths" if r == "all (pooled)" else city(r))
    df = pd.concat([us, cq], ignore_index=True)
    cities = sorted(p for p in cq["panel"].unique() if p != "Within-city fifths")
    cc = cq[cq["region"] != "all (pooled)"]
    wins = int((cc["macro_f1_model"] > cc["macro_f1_ghsl"]).sum())
    small_multiples(df, ["US-wide fifths", "Within-city fifths"] + cities, "panel", 4,
                    "US-wide, joint model F1 falls in the richest fifths. Inside each city, it changes little.",
                    ["Macro F1 by fifth of census-tract median household income. Number under each name: joint change, "
                     "poorest to richest.",
                     f"The first two panels pool the 10 cities. Joint model better than GHSL in {wins} of {len(cc)} "
                     "city-and-fifth combinations."],
                    out, (0.6, 1.0), [0.6, 0.7, 0.8, 0.9, 1.0], (10, 8.4), "joint")


# ---------------------------------------------------------------- shared helpers for the summary figures
ORANGE, AQUA = "#f47230", "#00b894"          # categorical slots 2-3 (validated all-pairs with slot 1)
SUCCESS = "#006c10"                          # "delta up good" text ink
SERIES = {  # model -> (color, marker); marker shape is the secondary identity channel
    "Joint model": (BLUE, "o"), "Comparison model": (ORANGE, "s"), "Zero-shot from US": (AQUA, "^"), "GHSL": (GREY, "D"),
}


def head_in(fig, title, lines, size=13):
    """Title + subtitle lines placed in inches from the top, so spacing is the same at any figure height."""
    h = fig.get_figheight()
    fig.text(0.012, 1 - 0.18 / h, title, fontsize=size, fontweight="bold", va="top")
    for i, s in enumerate(lines):
        fig.text(0.012, 1 - (0.52 + 0.24 * i) / h, s, fontsize=9.5, color=INK2, va="top")
    return 0.52 + 0.24 * len(lines)  # inches used


def legend_markers(fig, y_in, names, extra=None):
    h = fig.get_figheight()
    y = 1 - y_in / h
    x = 0.012
    for nm in names:
        col, mk = SERIES[nm]
        fig.add_artist(plt.Line2D([x + 0.008], [y], marker=mk, ms=7, color=col, mec="white", mew=1, lw=0,
                                  transform=fig.transFigure))
        fig.text(x + 0.022, y, nm, fontsize=9.5, va="center")
        x += 0.022 + 0.0075 * len(nm) + 0.03
    if extra:
        fig.text(x, y, extra, fontsize=9.5, va="center", color=INK2)


def pooled(path: Path, key: str = "report") -> tuple[float, float]:
    import json
    t = json.load(open(path))[key]["test"]["vit"]
    return t["soft_mae"], t["macro_f1"]


def joint_pooled() -> dict:
    import json
    d = json.load(open(JOINT / "summary_report.json"))
    out = {}
    for name, key in (("India", "target_IND_v1"), ("Africa", "target_AFRICA_v1"), ("US", "target_USA_v1"),
                      ("All 37 cities", "all")):
        t = d[key]["test"]
        out[name] = {"joint": (t["vit"]["soft_mae"], t["vit"]["macro_f1"]), "ghsl": (t["ghsl"]["soft_mae"], t["ghsl"]["macro_f1"]),
                     "n": t["vit"]["n"]}
    return out


def region_table() -> pd.DataFrame:
    jp = joint_pooled()
    s = "summary_report_share_calib.json"
    comp = {"India": pooled(FT_IND / s), "Africa": pooled(FT_AFR / s), "US": pooled(US_LORO / s)}
    zs = {"India": pooled(FT_IND / s, "report_zero_shot"), "Africa": pooled(FT_AFR / s, "report_zero_shot")}
    rows = []
    for r, v in jp.items():
        for model, val in (("Joint model", v["joint"]), ("Comparison model", comp.get(r)),
                           ("Zero-shot from US", zs.get(r)), ("GHSL", v["ghsl"])):
            if val is not None:
                rows.append({"region": r, "model": model, "soft_mae": val[0], "macro_f1": val[1], "n": v["n"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 0. headline stat tiles
def fig_headline(out: Path) -> None:
    t = region_table().set_index(["region", "model"])
    b = pd.read_csv(JOINT / "report/by_region.csv")
    wins = int((b["soft_mae_vit"] < b["soft_mae_ghsl"]).sum())
    tiles = []
    for r, base in (("India", "fine-tuned model"), ("Africa", "fine-tuned model"), ("US", "US-only model")):
        j, c = t.loc[(r, "Joint model"), "soft_mae"], t.loc[(r, "Comparison model"), "soft_mae"]
        tiles.append((f"{r}: soft MAE", f"{j:.3f}", f"vs {c:.3f}, {base}", j - c))
    a = t.loc[("All 37 cities", "Joint model"), "soft_mae"], t.loc[("All 37 cities", "GHSL"), "soft_mae"]
    tiles.append(("Cities better than GHSL", f"{wins} of {len(b)}", f"soft MAE {a[0]:.3f} vs {a[1]:.3f} (GHSL)", None))
    fig = plt.figure(figsize=(10, 2.5))
    head_in(fig, "One joint model is better than fine-tuning in India and Africa and equal to the US-only model in the US",
            ["Held-out test tiles, 37 cities. Soft MAE: lower is better."], size=11.5)
    w, gap, x0, y0, th = 0.235, 0.012, 0.012, 0.06, 0.6
    for i, (lab, val, sub, d) in enumerate(tiles):
        x = x0 + i * (w + gap)
        fig.add_artist(matplotlib.patches.FancyBboxPatch((x, y0), w, th, boxstyle="round,pad=0,rounding_size=0.02",
                                                         transform=fig.transFigure, fc="#f9f9f9", ec="#e7e7e7", lw=1))
        fig.text(x + 0.015, y0 + th - 0.08, lab, fontsize=9.5, color=INK2, va="top")
        fig.text(x + 0.015, y0 + th - 0.24, val, fontsize=24, fontweight="bold", va="top")
        fig.text(x + 0.015, y0 + 0.17, sub, fontsize=9, color=INK2, va="top")
        if d is not None:
            if abs(d) < 0.005:
                txt, col = f"= about equal ({d:+.3f})", INK2
            else:
                txt, col = (f"▼ {abs(d):.3f} lower error", SUCCESS) if d < 0 else (f"▲ {d:.3f} higher error", BAD)
            fig.text(x + 0.015, y0 + 0.08, txt, fontsize=9, color=col, fontweight="bold", va="top")
    fig.savefig(out, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- 1. the 10 folds
def fig_folds(out: Path) -> None:
    import json
    f = json.load(open(JOINT / "folds.json"))
    b = pd.read_csv(JOINT / "report/by_region.csv")
    n_by = b.set_index("region")["n_vit"]
    k = len(f["folds"])
    fig = plt.figure(figsize=(10, 5.6))
    used = head_in(fig, "Each fold holds out 1 US, 1 Indian and 1–2 African cities",
                   [f"{k} models, each trained from scratch on the other cities and scored on the held-out cities' test tiles.",
                    "Every one of the 37 cities is scored once, as a city the model never trained on."])
    ax = fig.add_axes([0.012, 0.03, 0.976, 1 - (used + 0.25) / 5.6 - 0.03])
    cols = {"US": 0.07, "India": 0.25, "Africa": 0.43}
    bar_x0, bar_w = 0.78, 0.15
    ax.set_xlim(0, 1)
    ax.set_ylim(k + 0.2, -0.9)
    ax.axis("off")
    for g, x in cols.items():
        ax.text(x, -0.6, g, fontsize=10, fontweight="bold", va="center")
    ax.text(bar_x0, -0.6, "Held-out test tiles", fontsize=10, fontweight="bold", va="center")
    nmax = max(sum(n_by[r] for r in fold) for fold in f["folds"])
    for i, fold in enumerate(f["folds"]):
        ax.text(0.0, i, f"Fold {i + 1}", fontsize=9, color=INK2, va="center")
        by = {"US": [], "India": [], "Africa": []}
        for r in fold:
            by[group(r)].append(city(r))
        for g, names in by.items():
            x = cols[g]
            for nm in names:
                wch = 0.0072 * len(nm) + 0.02
                ax.add_patch(matplotlib.patches.FancyBboxPatch((x, i - 0.32), wch, 0.64, boxstyle="round,pad=0,rounding_size=0.012",
                                                               fc="#f0f0f0", ec="none", mutation_aspect=1 / 25))
                ax.text(x + 0.009, i, nm, fontsize=8.5, va="center")
                x += wch + 0.008
        n = sum(n_by[r] for r in fold)
        ax.add_patch(matplotlib.patches.Rectangle((bar_x0, i - 0.22), bar_w * n / nmax, 0.44, fc=BLUE, ec="none"))
        ax.text(bar_x0 + bar_w * n / nmax + 0.006, i, f"{n:,}", fontsize=8.5, va="center", color=INK)
    fig.savefig(out, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- 2. region results, all models
def fig_region_results(out: Path) -> None:
    t = region_table()
    regions = ["India", "Africa", "US", "All 37 cities"]
    fig = plt.figure(figsize=(10, 3.9))
    used = head_in(fig, "The joint model has the lowest error in India and Africa and matches the US-only model in the US",
                   ["Held-out test tiles. Comparison model: fine-tuned model in India and Africa, US-only model in the US."],
                   size=11.5)
    legend_markers(fig, used + 0.12, list(SERIES))
    top = 1 - (used + 0.62) / 3.9
    for j, (met, ttl, lim) in enumerate((("soft_mae", "Soft MAE (lower is better)", (0.10, 0.28)),
                                          ("macro_f1", "Macro F1 (higher is better)", (0.58, 0.92)))):
        ax = fig.add_axes([0.13 + j * 0.45, 0.1, 0.38, top - 0.1])
        for i, r in enumerate(regions):
            d = t[t.region == r]
            ax.hlines(i, d[met].min(), d[met].max(), color=GRID, lw=2, zorder=1)
            for _, row in d.iloc[::-1].iterrows():  # joint model drawn last, on top
                col, mk = SERIES[row.model]
                ax.scatter(row[met], i, marker=mk, s=60, color=col, edgecolor="white", linewidth=1.5,
                           zorder=4 if row.model == "Joint model" else 3)
                if row.model == "Joint model":
                    ax.text(row[met], i - 0.3, f"{row[met]:.3f}", ha="center", fontsize=8.5, color=INK)
        ax.set_ylim(len(regions) - 0.5, -0.7)
        ax.set_xlim(*lim)
        ax.set_yticks(range(len(regions)))
        ax.set_yticklabels(regions if j == 0 else [], fontsize=9.5, color=INK)
        ax.set_title(ttl, loc="left", fontsize=10, fontweight="bold")
        clean(ax, "x")
    fig.savefig(out, dpi=200)
    plt.close(fig)


def dumbbell(ax, labels, a, b, lim, fmt="{:.3f}", label_rows=()):
    for i, (x1, x2) in enumerate(zip(a, b)):
        ax.hlines(i, min(x1, x2), max(x1, x2), color=GRID, lw=2, zorder=1)
        ax.scatter(x2, i, marker="D", s=50, color=GREY, edgecolor="white", linewidth=1.5, zorder=3)
        ax.scatter(x1, i, marker="o", s=60, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3)
        if i in label_rows:
            ax.text(x1, i - 0.28, fmt.format(x1), ha="center", fontsize=8.5)
            ax.text(x2, i - 0.28, fmt.format(x2), ha="center", fontsize=8.5)
    ax.set_ylim(len(labels) - 0.5, -0.7)
    ax.set_xlim(*lim)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=9.5, color=INK)
    clean(ax, "x")


# ---------------------------------------------------------------- 3. settlement type
def fig_settlement(out: Path) -> None:
    s = pd.read_csv(JOINT / "report/all/test_by_smod_l1.csv")
    s = s[s["smod_l1"].isin(["rural", "semi_urban", "urban"])]
    labels = [f"{x.replace('_', '-').capitalize()} ({n:,} tiles)" for x, n in zip(s["smod_l1"], s["n_vit"])]
    fig = plt.figure(figsize=(10, 3.2))
    used = head_in(fig, "The gap to GHSL is largest in rural tiles",
                   ["Held-out test tiles of all 37 cities, by GHSL settlement type."])
    legend_markers(fig, used + 0.12, ["Joint model", "GHSL"])
    top = 1 - (used + 0.6) / 3.2
    ax1 = fig.add_axes([0.24, 0.12, 0.34, top - 0.12])
    dumbbell(ax1, labels, s["soft_mae_vit"], s["soft_mae_ghsl"], (0.12, 0.30), label_rows=(0,))
    ax1.set_title("Soft MAE (lower is better)", loc="left", fontsize=10, fontweight="bold")
    ax2 = fig.add_axes([0.64, 0.12, 0.34, top - 0.12])
    dumbbell(ax2, labels, s["macro_f1_vit"], s["macro_f1_ghsl"], (0.45, 0.92), label_rows=(0,))
    ax2.set_yticklabels([])
    ax2.set_title("Macro F1 (higher is better)", loc="left", fontsize=10, fontweight="bold")
    fig.savefig(out, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- 4. Spearman correlations by indicator
def fig_spearman(out: Path) -> None:
    import json
    inds = [("gdppc", "GDP per capita (37 cities)"), ("hdi", "HDI (37 cities)"), ("rwi", "Relative Wealth Index (27 cities)")]
    sp = {k: json.load(open(JOINT / f"report/econ/{k}/summary.json"))["city_spearman"] for k, _ in inds}
    fig = plt.figure(figsize=(10, 3.3))
    used = head_in(fig, "Only GHSL accuracy follows city wealth",
                   ["Spearman ρ between a city's indicator value and its score. Filled marker: p < 0.05. Hollow: not significant."])
    legend_markers(fig, used + 0.12, ["Joint model", "GHSL"])
    top = 1 - (used + 0.6) / 3.3
    for j, (met, ttl) in enumerate((("soft_mae", "Soft MAE"), ("macro_f1", "Macro F1"))):
        ax = fig.add_axes([0.25 + j * 0.39, 0.12, 0.33, top - 0.12])
        ax.axvline(0, color=AXIS, lw=1)
        for i, (k, _) in enumerate(inds):
            for model, key, dy in (("Joint model", f"{met}_model", -0.12), ("GHSL", f"{met}_ghsl", 0.12)):
                col, mk = SERIES[model]
                rho, p = sp[k][key]["rho"], sp[k][key]["p"]
                sig = p < 0.05
                ax.scatter(rho, i + dy, marker=mk, s=60, color=col if sig else "white", edgecolor=col, linewidth=1.8, zorder=3)
                if sig:
                    ax.text(rho, i + dy + 0.3, f"ρ = {rho:.2f}, p = {p:.4f}", fontsize=8.5, ha="center", va="center")
        ax.set_ylim(len(inds) - 0.5, -0.6)
        ax.set_xlim(-0.3, 0.95)
        ax.set_yticks(range(len(inds)))
        ax.set_yticklabels([lab for _, lab in inds] if j == 0 else [], fontsize=9.5, color=INK)
        ax.set_title(f"{ttl}: ρ", loc="left", fontsize=10, fontweight="bold")
        clean(ax, "x")
    fig.savefig(out, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- 5. non-residential recall per city
def fig_nres_recall(out: Path) -> None:
    c = pd.read_csv(JOINT / "report/econ/gdppc/by_city.csv")
    c["grp"] = c["region"].map(group)
    fig = plt.figure(figsize=(10, 3.4))
    o = c[c.grp != "US"]
    used = head_in(fig, "GHSL misses most non-residential tiles outside the US",
                   [f"Share of non-residential tiles found (recall), one marker per held-out city. Outside the US: GHSL "
                    f"{o.nres_recall_ghsl.min():.0%}–{o.nres_recall_ghsl.max():.0%}, joint model "
                    f"{o.nres_recall_model.min():.0%}–{o.nres_recall_model.max():.0%}."])
    legend_markers(fig, used + 0.12, ["Joint model", "GHSL"])
    top = 1 - (used + 0.55) / 3.4
    ax = fig.add_axes([0.16, 0.13, 0.80, top - 0.13])
    rows = []
    for g in ("India", "Africa", "US"):
        rows += [(g, "Joint model", "nres_recall_model"), (g, "GHSL", "nres_recall_ghsl")]
    for i, (g, model, col) in enumerate(rows):
        d = c[c.grp == g][col]
        cc, mk = SERIES[model]
        ax.hlines(i, d.min(), d.max(), color=GRID, lw=6, zorder=1)
        ax.scatter(d, np.full(len(d), i), marker=mk, s=40, color=cc, edgecolor="white", linewidth=1, zorder=3)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{g} · {m}" if m == "Joint model" else "GHSL" for g, m, _ in rows], fontsize=9.5, color=INK)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Non-residential tiles found")
    clean(ax, "x")
    fig.savefig(out, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- 6. global fifths of GDP and HDI
def fig_global_fifths(out: Path) -> None:
    fig = plt.figure(figsize=(10, 3.6))
    used = head_in(fig, "In global wealth fifths, GHSL reaches 0.80 only in the richest fifth",
                   ["Macro F1 by fifth of all test tiles, sorted by the tile's indicator value."])
    legend_lines(fig, 1 - (used + 0.12) / 3.6, [("Joint model", BLUE), ("GHSL", GREY)])
    top = 1 - (used + 0.6) / 3.6
    for j, (k, ttl) in enumerate((("gdppc", "GDP per capita"), ("hdi", "HDI"))):
        q = pd.read_csv(JOINT / f"report/econ/{k}/by_quintile_global.csv").sort_values("q_global")
        ax = fig.add_axes([0.07 + j * 0.48, 0.13, 0.42, top - 0.13])
        for col, cc, mk in (("macro_f1_ghsl", GREY, "D"), ("macro_f1_model", BLUE, "o")):
            ax.plot(q["q_global"], q[col], color=cc, lw=2, marker=mk, ms=6, mec="white", mew=1.2)
        last = q.iloc[-1]
        ax.text(5.12, last["macro_f1_ghsl"], f"{last['macro_f1_ghsl']:.2f}", va="center", fontsize=8.5)
        ax.text(5.12, last["macro_f1_model"], f"{last['macro_f1_model']:.2f}", va="center", fontsize=8.5)
        ax.set_xticks([1, 2, 3, 4, 5])
        ax.set_xticklabels(["Poorest", "2", "3", "4", "Richest"])
        ax.set_xlim(0.8, 5.45)
        ax.set_ylim(0.55, 0.95)
        if j:
            ax.set_yticklabels([])
        ax.set_title(ttl, loc="left", fontsize=10, fontweight="bold")
        clean(ax)
    fig.savefig(out, dpi=200)
    plt.close(fig)

# ---------------------------------------------------------------- economic stratified sampling vs the joint model
BAND_LABELS = ["< $5k", "$5–10k", "$10–15k", "$15–20k", "$20–40k", "$40–80k", "$80k+"]


def fig_strat_sampling(out: Path) -> None:
    """Training-draw share per GDP band, natural vs stratified, averaged over the 10 folds (from the training logs)."""
    import re
    nat, smp = [], []
    for f in sorted(STRAT.glob("fold_*/job_train.log")):
        line = [x for x in open(f) if "GDP band % natural->sampled" in x][-1]
        seg = line.split("GDP band % natural->sampled", 1)[1].split(";", 1)[0]
        pairs = re.findall(r"([\d.]+)->([\d.]+)", seg)
        assert len(pairs) == 7, seg
        nat.append([float(a) for a, _ in pairs])
        smp.append([float(b) for _, b in pairs])
    assert len(nat) == 10
    nat, smp = np.mean(nat, 0), np.mean(smp, 0)
    fig = plt.figure(figsize=(9, 4.2))
    used = head_in(fig, "Stratified sampling draws poorer tiles more often",
                   ["Share of training draws per GDP per capita band, mean of the 10 folds. Bands of $20k and above "
                    "keep their natural share."])
    legend_lines(fig, 1 - (used + 0.12) / 4.2, [("Natural share", GREY), ("Stratified share", BLUE)], kind="dot")
    ax = fig.add_axes([0.08, 0.12, 0.9, 1 - (used + 0.5) / 4.2 - 0.12])
    x = np.arange(7)
    ax.bar(x - 0.2, nat, width=0.38, color=GREY, lw=0)
    ax.bar(x + 0.2, smp, width=0.38, color=BLUE, lw=0)
    for i in range(7):
        ax.text(x[i] - 0.2, nat[i] + 0.5, f"{nat[i]:.1f}", ha="center", fontsize=8, color=INK2)
        ax.text(x[i] + 0.2, smp[i] + 0.5, f"{smp[i]:.1f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(BAND_LABELS)
    ax.set_ylabel("Share of training draws (%)")
    ax.set_ylim(0, max(nat.max(), smp.max()) * 1.15)
    clean(ax)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("  sampling share natural", nat.round(2), "stratified", smp.round(2))


def _strat_test_tiles(root: Path) -> pd.DataFrame:
    st = pd.read_parquet(STRATA, columns=["tile_id", "gdp_band", "rwi_fifth"])
    d = pd.concat([pd.read_parquet(p, columns=["tile_id", "tc", "tr", "tn", "pr", "pn", "split"])
                   for p in root.glob("fold_*/target_eval_target_*_v1/preds/*.parquet")])
    d = d[d["split"] == "test"].merge(st, on="tile_id", how="left")
    assert len(d) == 3410136 and d["gdp_band"].notna().all()
    return d


def fig_strat_bands(out: Path) -> None:
    """Stratified minus joint model, per GDP band, within-city RWI fifth and within-city US income fifth."""
    from ae_landuse.eval.econ_report import _metrics
    s, j = _strat_test_tiles(STRAT), _strat_test_tiles(JOINT)
    panels = []
    rows = []
    for k in range(7):
        ms, mj = _metrics(s[s.gdp_band == k]), _metrics(j[j.gdp_band == k])
        rows.append((BAND_LABELS[k], mj["soft_mae"] - ms["soft_mae"], ms["macro_f1"] - mj["macro_f1"]))
    panels.append(("GDP per capita band (US dollars)", rows))
    rows = []
    for k in range(1, 6):
        ms, mj = _metrics(s[s.rwi_fifth == k]), _metrics(j[j.rwi_fifth == k])
        rows.append((["Poorest", "2", "3", "4", "Richest"][k - 1], mj["soft_mae"] - ms["soft_mae"],
                     ms["macro_f1"] - mj["macro_f1"]))
    panels.append(("Wealth fifth in city, India + Africa", rows))
    a = pd.read_csv(STRAT / "report/econ/acs_income/by_quintile_city.csv")
    b = pd.read_csv(JOINT / "report/econ/acs_income/by_quintile_city.csv")
    a, b = a[a.region == "all (pooled)"].sort_values("q_city"), b[b.region == "all (pooled)"].sort_values("q_city")
    panels.append(("Income fifth in city, US",
                   [(["Poorest", "2", "3", "4", "Richest"][i], bm - am, af - bf) for i, (am, bm, af, bf) in
                    enumerate(zip(a.soft_mae_model, b.soft_mae_model, a.macro_f1_model, b.macro_f1_model))]))
    fig = plt.figure(figsize=(11, 5.6))
    used = head_in(fig, "The poorest GDP band gains 0.02 macro F1, but its soft MAE gets worse",
                   ["Stratified sampling minus the joint model, on the same held-out test tiles.",
                    "Green: stratified better. Red: stratified worse."])
    top = 1 - (used + 0.15) / 5.6
    gs = fig.add_gridspec(2, 3, left=0.1, right=0.98, bottom=0.08, top=top, hspace=0.55, wspace=0.25,
                          width_ratios=[7, 4.5, 4.5])
    for c, (ttl, rows) in enumerate(panels):
        for r, (key, lab) in enumerate(((2, "Macro F1 gain"), (1, "Soft MAE reduction"))):
            ax = fig.add_subplot(gs[r, c])
            v = np.array([x[key] for x in rows])
            ax.bar(range(len(v)), v, width=0.7, color=[GOOD if t >= 0 else BAD for t in v], alpha=0.8, lw=0)
            ax.axhline(0, color=AXIS, lw=1)
            ax.set_ylim(-0.012, 0.024) if key == 2 else ax.set_ylim(-0.009, 0.009)
            ax.set_xticks(range(len(v)))
            ax.set_xticklabels([x[0].replace("$", "") for x in rows], fontsize=8 if c == 0 else 8.5)
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda t, _: f"{t:+.3f}" if t else "0"))
            if c == 0:
                ax.set_ylabel(lab)
            if r == 0:
                ax.set_title(ttl, loc="left", fontsize=10, fontweight="bold")
            i = int(np.argmax(np.abs(v)))
            ax.text(i, v[i] + (0.001 if v[i] >= 0 else -0.001), f"{v[i]:+.3f}", ha="center",
                    va="bottom" if v[i] >= 0 else "top", fontsize=8)
            clean(ax)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    for ttl, rows in panels:
        print("  ", ttl, [(x[0], round(x[1], 4), round(x[2], 4)) for x in rows])


def fig_strat_cities(out: Path) -> None:
    j = pd.read_csv(JOINT / "report/by_region.csv")
    s = pd.read_csv(STRAT / "report/by_region.csv")
    m = s.merge(j[["region", "n_vit", "soft_mae_vit", "macro_f1_vit"]], on="region", suffixes=("", "_j"))
    assert len(m) == 37 and (m["n_vit"] == m["n_vit_j"]).all()
    m["df"] = m["macro_f1_vit"] - m["macro_f1_vit_j"]
    m["dm"] = m["soft_mae_vit_j"] - m["soft_mae_vit"]
    m["grp"] = m["region"].map(group)
    m["city"] = m["region"].map(city)
    rows = []
    for g in ("Africa", "India", "US"):
        t = m[m["grp"] == g].sort_values("df", ascending=False)
        rows.append((f"{g}: higher macro F1 in {(t['df'] > 0).sum()} of {len(t)}", 0, 0, True))
        rows += [(r.city, r.df, r.dm, False) for r in t.itertuples()]
    n = len(rows)
    fig = plt.figure(figsize=(9, 0.205 * n + 2.1))
    top = 1 - 1.75 / fig.get_figheight()
    axf = fig.add_axes([0.20, 0.02, 0.33, top - 0.04])
    axm = fig.add_axes([0.62, 0.02, 0.33, top - 0.04])
    header(fig, "Stratified sampling helps some cities and hurts others",
           [f"Macro F1 is higher in {(m['df'] > 0).sum()} of {len(m)} held-out cities and soft MAE is lower in "
            f"{(m['dm'] > 0).sum()}.",
            "Stratified sampling minus the joint model. Green: stratified better. Red: stratified worse.",
            "Bars past the axis end show their value."])
    caps = {axf: (-0.06, 0.06), axm: (-0.03, 0.03)}
    for ax, key, ttl in ((axf, 1, "Macro F1 gain"), (axm, 2, "Soft MAE reduction")):
        lo, hi = caps[ax]
        for i, r in enumerate(rows):
            y = n - 1 - i
            if r[3]:
                continue
            v = r[key]
            ax.barh(y, np.clip(v, lo, hi), height=0.72, color=GOOD if v >= 0 else BAD, alpha=0.75, lw=0)
            if v > hi:
                ax.text(hi, y, f" +{v:.3f}", va="center", fontsize=8)
            elif v < lo:
                ax.text(lo, y, f"{v:.3f} ", va="center", ha="right", fontsize=8)
        ax.set_xlim(lo - (0.02 if key == 1 else 0.01), hi + (0.02 if key == 1 else 0.01))
        ax.set_xticks([-0.05, 0, 0.05] if key == 1 else [-0.02, 0, 0.02])
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda t, _: f"{t:+.2f}" if t else "0"))
        ax.set_ylim(-0.6, n - 0.4)
        ax.axvline(0, color=AXIS, lw=1)
        ax.set_yticks([])
        ax.xaxis.tick_top()
        ax.set_title(ttl, fontsize=9.5, fontweight="bold", loc="left", pad=14)
        clean(ax, "x")
        ax.spines["bottom"].set_visible(False)
    for i, r in enumerate(rows):
        y = n - 1 - i
        if r[3]:
            axf.annotate(r[0], (0.012, y), xycoords=("figure fraction", "data"), fontsize=9.5,
                         fontweight="bold", va="center")
        else:
            axf.annotate(r[0], (0.19, y), xycoords=("figure fraction", "data"), ha="right", va="center",
                         fontsize=8.5)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main() -> None:
    """Usage: make_report_figures.py [out_dir] [--strat-only]"""
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    out = Path(args[0] if args else "docs/reports/figures")
    out.mkdir(parents=True, exist_ok=True)
    if "--strat-only" not in sys.argv:
        fig_headline(out / "headline.png")
        fig_folds(out / "folds.png")
        fig_region_results(out / "region_results.png")
        fig_city_gains(out / "city_gains.png")
        fig_settlement(out / "settlement.png")
        fig_f1_gdp(out / "f1_vs_gdp.png")
        fig_spearman(out / "spearman.png")
        fig_nres_recall(out / "nres_recall.png")
        fig_global_fifths(out / "global_fifths.png")
        fig_rwi(out / "rwi_fifths.png")
        fig_us_income(out / "us_income_fifths.png")
        print(region_table().round(3).to_string())
    fig_strat_sampling(out / "strat_sampling.png")
    fig_strat_bands(out / "strat_bands.png")
    fig_strat_cities(out / "strat_cities.png")
    print("wrote", sorted(p.name for p in out.glob("*.png")))

if __name__ == "__main__":
    main()
