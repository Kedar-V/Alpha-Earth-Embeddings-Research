#!/usr/bin/env python3
"""
India & Africa per-city dumbbells for Kyle deck slides 18–19.

Uses the best available AlphaEarth head per region (unnamed on the figure):
  India  = week21 rings+S2 XGB LORO (best India F1 / MAE board)
  Africa = ViT+S2 within-country LORO (best Africa F1 mean + MAE wins)

Writes:
  presentation/figures/deck/india_africa_f1_by_city.png
  presentation/figures/deck/india_africa_mae_by_city.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "presentation" / "figures" / "deck"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DATA_PATH = ROOT / "presentation" / "deck_kyle_data.json"
AFRICA_VIT = ROOT / "outputs/africa_vit_s2_loro/20261130_214553/artifacts/city_metrics.csv"

NAVY = "#0B2238"  # panel titles
TEAL = "#2B9DB0"  # AlphaEarth
ORANGE = "#C27A2C"  # GHSL
MUTE = "#4B5A6E"
LINE = "#C8CFD8"
GRID = "#EBECEF"
BASE = "#D5D9DF"

CITY_SHORT = {
    "EGY_ALEXANDRIA": "Alexandria (EGY)",
    "EGY_ASWAN": "Aswan (EGY)",
    "EGY_CAIRO": "Cairo (EGY)",
    "EGY_LUXOR": "Luxor (EGY)",
    "EGY_PORT_SAID": "Port Said (EGY)",
    "NGA_ABUJA": "Abuja (NGA)",
    "NGA_IBADAN": "Ibadan (NGA)",
    "NGA_KANO": "Kano (NGA)",
    "NGA_LAGOS": "Lagos (NGA)",
    "NGA_PORT_HARCOURT": "Port Harcourt (NGA)",
}

# ---------- Classification (macro F1) ----------
D = json.loads(DATA_PATH.read_text(encoding="utf-8"))
IN = D["india"]
india_f1 = sorted(
    [
        (c, IN["trials"]["r_xgb_rings_s2"]["macro_f1_by_city"][c], IN["ghsl"]["macro_f1_by_city"][c])
        for c in IN["trials"]["r_xgb_rings_s2"]["macro_f1_by_city"]
    ],
    key=lambda r: r[1],
    reverse=True,
)

# ---------- Regression (share MAE) — India rings+S2 from week21 OOF ----------
INDIA_MAE_RINGS_S2 = [
    ("Hyderabad", 0.215232, 0.269887),
    ("Pune", 0.216862, 0.310793),
    ("Mumbai", 0.219575, 0.247911),
    ("Lucknow", 0.253001, 0.388454),
    ("Kolkata", 0.256504, 0.246940),
    ("Jaipur", 0.259694, 0.274354),
    ("Ahmedabad", 0.270636, 0.344438),
    ("Bengaluru", 0.297694, 0.293363),
    ("Chennai", 0.316715, 0.427199),
    ("Delhi", 0.323024, 0.294414),
]


def load_africa_rows() -> tuple[list[tuple[str, float, float]], list[tuple[str, float, float]]]:
    df = pd.read_csv(AFRICA_VIT)
    # Aswan: n=312 and Overture has ~174k footprints but almost no class labels —
    # cannot expand under current protocol; drop so it does not drag regional means.
    df = df[df.city_id != "EGY_ASWAN"].copy()
    f1 = sorted(
        [
            (CITY_SHORT[r.city_id], float(r.macro_f1), float(r.ghsl_macro_f1))
            for r in df.itertuples(index=False)
        ],
        key=lambda r: r[1],
        reverse=True,
    )
    mae = sorted(
        [
            (CITY_SHORT[r.city_id], float(r.mae_mean_res_nres), float(r.ghsl_mae))
            for r in df.itertuples(index=False)
        ],
        key=lambda r: r[1],
    )
    return f1, mae


def make_dumbbell(
    left_cfg: dict,
    right_cfg: dict,
    *,
    x_min: float,
    x_max: float,
    ticks: list[float],
    axis_label: str,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=200)
    fig.patch.set_facecolor("white")

    for ax, cfg in zip(axes, (left_cfg, right_cfg)):
        rows = cfg["rows"]
        n = len(rows)
        ys = np.arange(n)
        ax.set_ylim(n - 0.5, -0.5)
        ax.set_xlim(x_min, x_max)
        ax.set_yticks(ys)
        ax.set_yticklabels([r[0] for r in rows], fontsize=9, color=MUTE)
        ax.set_xticks(ticks)
        ax.set_xticklabels(
            [f"{t:.2f}" if (x_max - x_min) < 0.55 else f"{t:.1f}" for t in ticks],
            fontsize=9,
            color=MUTE,
        )
        ax.tick_params(axis="y", length=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color(BASE)
        for tk in ticks:
            ax.axvline(tk, color=GRID, lw=0.8, zorder=0)

        for i, (_, v_ae, v_gh) in enumerate(rows):
            ax.plot([min(v_ae, v_gh), max(v_ae, v_gh)], [i, i], color=LINE, lw=2.2, zorder=1)
            ax.scatter([v_gh], [i], s=55, c=ORANGE, zorder=3, edgecolors="none")
            ax.scatter([v_ae], [i], s=55, c=TEAL, zorder=3, edgecolors="none")

        ax.set_title(cfg["title"], loc="left", fontsize=11, fontweight="bold", color=NAVY, pad=18)
        ax.text(
            0.0, 1.02, "AlphaEarth", transform=ax.transAxes,
            fontsize=9.5, fontweight="bold", color=TEAL, va="bottom",
        )
        ax.text(
            1.0, 1.02, "GHSL", transform=ax.transAxes,
            fontsize=9.5, fontweight="bold", color=ORANGE, va="bottom", ha="right",
        )
        ax.set_xlabel(axis_label, fontsize=9, color=MUTE)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(out_path.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    africa_f1, africa_mae = load_africa_rows()
    india_mae = sorted(INDIA_MAE_RINGS_S2, key=lambda r: r[1])

    in_f1_wins = sum(1 for _, a, g in india_f1 if a > g)
    af_f1_wins = sum(1 for _, a, g in africa_f1 if a > g)
    make_dumbbell(
        {
            "title": f"India: higher in {in_f1_wins} of 10",
            "rows": india_f1,
        },
        {
            "title": f"Africa: higher in {af_f1_wins} of {len(africa_f1)}",
            "rows": africa_f1,
        },
        x_min=0.20,
        x_max=1.00,
        ticks=[0.2, 0.4, 0.6, 0.8, 1.0],
        axis_label="macro F1",
        out_path=OUT_DIR / "india_africa_f1_by_city.png",
    )
    print("Wrote", OUT_DIR / "india_africa_f1_by_city.png")

    in_mae_wins = sum(1 for _, a, g in india_mae if a < g)
    af_mae_wins = sum(1 for _, a, g in africa_mae if a < g)
    make_dumbbell(
        {
            "title": f"India: lower in {in_mae_wins} of 10",
            "rows": india_mae,
        },
        {
            "title": f"Africa: lower in {af_mae_wins} of {len(africa_mae)}",
            "rows": africa_mae,
        },
        x_min=0.10,
        x_max=0.45,
        ticks=[0.10, 0.20, 0.30, 0.40],
        axis_label="share MAE",
        out_path=OUT_DIR / "india_africa_mae_by_city.png",
    )
    print("Wrote", OUT_DIR / "india_africa_mae_by_city.png")

    summary = {
        "f1": {
            "india_source": "week21 r_xgb_rings_s2",
            "india_wins": in_f1_wins,
            "africa_source": str(AFRICA_VIT),
            "africa_wins": af_f1_wins,
            "figure": str(OUT_DIR / "india_africa_f1_by_city.png"),
        },
        "mae": {
            "india_source": "week21 r_xgb_rings_s2 OOF share MAE",
            "india_wins": in_mae_wins,
            "africa_source": str(AFRICA_VIT),
            "africa_wins": af_mae_wins,
            "figure": str(OUT_DIR / "india_africa_mae_by_city.png"),
        },
        "labeling": "figure shows AlphaEarth vs GHSL only; model names omitted",
    }
    (OUT_DIR / "india_africa_dumbbell_snapshot.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
