#!/usr/bin/env python3
"""Two regional comparison figures for the Kyle deck.

1) Classification: city macro F1 — GHSL (amber) vs AlphaEarth (teal)
2) Regression: city share MAE — same colors

No AE variant labels (ViT / rings / Ridge). Deck amber #C27A2C, teal #2B9DB0.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path("/home/kv133/Alpha-Earth-Embeddings-Research")
OUT = ROOT / "outputs" / "presentation_figs"
DECK_FIG = ROOT / "presentation" / "figures" / "deck"
OUT.mkdir(parents=True, exist_ok=True)
DECK_FIG.mkdir(parents=True, exist_ok=True)

# Deck tokens
TEAL = "#2B9DB0"       # AlphaEarth
AMBER = "#C27A2C"      # GHSL (section accent orange)
NAVY = "#0B2238"
MUTE = "#4B5A6E"
BAND = "#E5E7EB"
GRID = "#D1D5DB"

REGION_ORDER = ["United States", "India", "Africa"]
REGION_Y = {r: i for i, r in enumerate(REGION_ORDER[::-1])}  # Africa bottom, US top


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": GRID,
            "axes.labelcolor": NAVY,
            "xtick.color": NAVY,
            "ytick.color": NAVY,
            "text.color": NAVY,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 10,
        }
    )


def _load_class() -> tuple[pd.DataFrame, pd.DataFrame]:
    ghsl = pd.read_csv(ROOT / "outputs/ghsl_perf_by_region/ghsl_macro_f1_by_city.csv")
    ghsl = ghsl.rename(columns={"macro_f1": "score"})
    ae = pd.read_csv(ROOT / "outputs/ae_perf_by_region/ae_best_score_by_city.csv")
    # City scores are the held-out class metric used as F1/right2 in the board;
    # label the figure as macro F1 (GHSL and Africa AE are macro F1; US/India city
    # columns match the per-city macro_f1 logged in week19/week21).
    return ghsl, ae


def _load_mae() -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(ROOT / "outputs/reg_perf_by_region/mae_mean_by_city.csv")
    df = df.rename(columns={"geo": "region", "mae_mean": "score"})
    return df[df["system"] == "GHSL"].copy(), df[df["system"] == "AlphaEarth"].copy()


def _region_stats(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for region, g in df.groupby("region"):
        rows.append(
            {
                "region": region,
                "mean": float(g["score"].mean()),
                "min": float(g["score"].min()),
                "max": float(g["score"].max()),
                "worst": g.loc[g["score"].idxmin(), "city"],
                "best": g.loc[g["score"].idxmax(), "city"],
            }
        )
    return pd.DataFrame(rows).set_index("region")


def _draw_strip_panel(
    ax: plt.Axes,
    df: pd.DataFrame,
    *,
    color: str,
    x_min: float,
    x_max: float,
    show_band: bool,
    pct: bool,
    rng: np.random.Generator,
) -> pd.DataFrame:
    stats = _region_stats(df)

    if show_band:
        ax.axvspan(x_min, 0.50, color=BAND, zorder=0)
        ax.axvline(0.50, color="#9CA3AF", ls="--", lw=0.9, zorder=1)

    for region in REGION_ORDER:
        g = df[df["region"] == region]
        y0 = REGION_Y[region]
        vals = g["score"].to_numpy()
        jitter = rng.uniform(-0.12, 0.12, size=len(vals))
        sizes = 36.0
        if "n" in g.columns and g["n"].notna().any():
            n = g["n"].fillna(g["n"].median()).to_numpy()
            sizes = 18 + 40 * np.sqrt(n / np.nanmax(n))

        ax.hlines(y0, vals.min(), vals.max(), color=color, lw=1.2, alpha=0.35, zorder=2)
        ax.scatter(
            vals,
            np.full(len(vals), y0) + jitter,
            s=sizes,
            c=color,
            alpha=0.88,
            edgecolors="white",
            linewidths=0.4,
            zorder=3,
            clip_on=False,
        )
        mean_v = stats.loc[region, "mean"]
        ax.scatter(
            [mean_v],
            [y0],
            marker="D",
            s=70,
            c="white",
            edgecolors=color,
            linewidths=1.6,
            zorder=4,
            clip_on=False,
        )
        ax.text(
            mean_v,
            y0 + 0.28,
            f"{mean_v * 100:.0f}%" if pct else f"{mean_v:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
            color=color,
            fontweight="bold",
        )

        for kind, city, val in (
            ("worst", stats.loc[region, "worst"], stats.loc[region, "min"]),
            ("best", stats.loc[region, "best"], stats.loc[region, "max"]),
        ):
            label = f"{city} {val * 100:.0f}%" if pct else f"{city} {val:.2f}"
            ha = "right" if kind == "worst" else "left"
            xoff = -0.012 if kind == "worst" else 0.012
            if kind == "worst" and val < x_min + 0.04:
                ha, xoff = "left", 0.01
            if kind == "best" and val > x_max - 0.04:
                ha, xoff = "right", -0.01
            ax.annotate(
                label,
                xy=(val, y0),
                xytext=(val + xoff, y0 - 0.32),
                fontsize=7.5,
                color=NAVY,
                ha=ha,
                va="top",
                arrowprops=dict(arrowstyle="-", color=GRID, lw=0.6),
            )

    ax.set_yticks([REGION_Y[r] for r in REGION_ORDER])
    ax.set_yticklabels(REGION_ORDER)
    ax.set_ylim(-0.55, len(REGION_ORDER) - 0.45)
    ax.set_xlim(x_min, x_max)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.6, alpha=0.8)
    return stats


def _delta_box(fig, lines: list[str], header: str) -> None:
    fig.text(
        0.99,
        0.50,
        header + "\n" + "\n".join(lines),
        ha="right",
        va="center",
        fontsize=8,
        color=NAVY,
        linespacing=1.45,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F3F4F6", edgecolor=GRID, lw=0.6),
    )


def _save(fig, name: str) -> Path:
    out = OUT / name
    fig.savefig(out, dpi=200, bbox_inches="tight")
    fig.savefig(out.with_suffix(".svg"), bbox_inches="tight")
    shutil.copy2(out, DECK_FIG / name)
    shutil.copy2(out.with_suffix(".svg"), DECK_FIG / out.with_suffix(".svg").name)
    plt.close(fig)
    return out


def plot_class_f1() -> Path:
    _setup_style()
    ghsl, ae = _load_class()
    g_stats, a_stats = _region_stats(ghsl), _region_stats(ae)
    rng = np.random.default_rng(0)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2), sharey=True, gridspec_kw={"wspace": 0.08})
    x_min, x_max = 0.20, 1.00

    _draw_strip_panel(axes[0], ghsl, color=AMBER, x_min=x_min, x_max=x_max, show_band=True, pct=False, rng=rng)
    _draw_strip_panel(axes[1], ae, color=TEAL, x_min=x_min, x_max=x_max, show_band=True, pct=False, rng=rng)

    axes[0].set_title("GHSL", loc="left", fontweight="bold", color=AMBER)
    axes[1].set_title("AlphaEarth", loc="left", fontweight="bold", color=TEAL)
    axes[0].set_xlabel("City macro F1  (higher is better)")
    axes[1].set_xlabel("City macro F1  (higher is better)")
    axes[1].tick_params(axis="y", labelleft=False)

    delta_lines = []
    for region in REGION_ORDER:
        g_m, a_m = g_stats.loc[region, "mean"], a_stats.loc[region, "mean"]
        delta_lines.append(f"{region}:  {g_m:.2f} → {a_m:.2f}  ({a_m - g_m:+.2f})")
    _delta_box(fig, delta_lines, "Mean city F1")

    fig.subplots_adjust(left=0.12, right=0.82, top=0.92, bottom=0.12)
    return _save(fig, "ghsl_vs_ae_class_by_region.png")


def plot_mae() -> Path:
    _setup_style()
    ghsl, ae = _load_mae()
    g_stats, a_stats = _region_stats(ghsl), _region_stats(ae)
    rng = np.random.default_rng(0)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2), sharey=True, gridspec_kw={"wspace": 0.08})
    x_min, x_max = 0.0, 0.46

    _draw_strip_panel(axes[0], ghsl, color=AMBER, x_min=x_min, x_max=x_max, show_band=False, pct=False, rng=rng)
    _draw_strip_panel(axes[1], ae, color=TEAL, x_min=x_min, x_max=x_max, show_band=False, pct=False, rng=rng)

    axes[0].set_title("GHSL", loc="left", fontweight="bold", color=AMBER)
    axes[1].set_title("AlphaEarth", loc="left", fontweight="bold", color=TEAL)
    axes[0].set_xlabel("City share MAE  (lower is better)")
    axes[1].set_xlabel("City share MAE  (lower is better)")
    axes[1].tick_params(axis="y", labelleft=False)

    delta_lines = []
    for region in REGION_ORDER:
        g_m, a_m = g_stats.loc[region, "mean"], a_stats.loc[region, "mean"]
        delta_lines.append(f"{region}:  {g_m:.2f} → {a_m:.2f}  ({a_m - g_m:+.2f})")
    _delta_box(fig, delta_lines, "Mean city MAE")

    fig.subplots_adjust(left=0.12, right=0.82, top=0.92, bottom=0.12)
    return _save(fig, "ghsl_vs_ae_mae_by_region.png")


def main() -> None:
    class_path = plot_class_f1()
    mae_path = plot_mae()
    manifest = {
        "colors": {"ghsl": AMBER, "alphaearth": TEAL},
        "figures": {
            "classification_f1": str(class_path),
            "regression_mae": str(mae_path),
            "deck_copies": [
                str(DECK_FIG / "ghsl_vs_ae_class_by_region.png"),
                str(DECK_FIG / "ghsl_vs_ae_mae_by_region.png"),
            ],
        },
        "labels": "GHSL vs AlphaEarth only — no AE variant names on the figure",
    }
    (OUT / "snapshot.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
