#!/usr/bin/env python3
"""Cross-country / cross-region generalisation figures.

1) IND & JPN: city leave-one-city-out vs leave-one-country-out share MAE
2) Japan cities under leave-one-country-out (train on India, score Japan)
3) US / India / Africa city-mean class score (leave-one-city-out boards)

Deck colours. Active titles. Direct labels. No chart junk.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INTL = ROOT / "outputs/ghsl_built_s_vs_ae_intl_protocols/20261103_city_country_loro_loco"
OUT = ROOT / "outputs/cross_country_generalisation"
DECK = ROOT / "presentation/figures/deck"
OUT.mkdir(parents=True, exist_ok=True)
DECK.mkdir(parents=True, exist_ok=True)

TEAL, AMBER, NAVY, MUTE, RULE = "#2B9DB0", "#C27A2C", "#0B2238", "#4B5A6E", "#E2E2E2"


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "text.color": NAVY,
            "axes.edgecolor": RULE,
            "axes.labelcolor": MUTE,
            "xtick.color": MUTE,
            "ytick.color": NAVY,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.dpi": 220,
        }
    )


def _best_ae(row: pd.Series) -> float:
    return float(min(row["ae_pls"], row["ae_ridge"]))


def fig_protocol_country() -> Path:
    """Claim: leave-one-country-out raises AE MAE in Japan; India holds."""
    df = pd.read_csv(INTL / "mae_by_country_protocol.csv")
    df["ae"] = df.apply(_best_ae, axis=1)
    df["ghsl"] = df["ghsl_built_s"]

    countries = ["IND", "JPN"]
    protocols = [("city_loro", "Within-country\ncity holdout"), ("loco", "Leave-one-\ncountry-out")]
    names = {"IND": "India", "JPN": "Japan"}

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2), sharey=True)
    fig.text(
        0.02,
        0.97,
        "Leave-one-country-out raises AlphaEarth MAE in Japan; India holds",
        ha="left",
        va="top",
        fontsize=13,
        fontweight="bold",
        color=NAVY,
    )
    fig.text(
        0.02,
        0.915,
        "Share MAE (lower better) · AlphaEarth = best of Ridge/PLS · GHSL has no train fold",
        ha="left",
        va="top",
        fontsize=10,
        color=MUTE,
    )

    x = np.arange(len(protocols))
    w = 0.34
    for ax, c in zip(axes, countries):
        sub = df[df["unit"] == c].set_index("protocol")
        ae_vals = [sub.loc[p, "ae"] for p, _ in protocols]
        gh_vals = [sub.loc[p, "ghsl"] for p, _ in protocols]
        ax.bar(x - w / 2, ae_vals, w, color=TEAL, label="AlphaEarth")
        ax.bar(x + w / 2, gh_vals, w, color=AMBER, label="GHSL")
        for i, (a, g) in enumerate(zip(ae_vals, gh_vals)):
            ax.text(i - w / 2, a + 0.006, f"{a:.2f}", ha="center", va="bottom", fontsize=10, color=TEAL, fontweight="bold")
            ax.text(i + w / 2, g + 0.006, f"{g:.2f}", ha="center", va="bottom", fontsize=10, color=AMBER, fontweight="bold")
        ax.set_xticks(x, [lab for _, lab in protocols], fontsize=9.5)
        ax.set_title(names[c], fontsize=12, fontweight="bold", color=NAVY, pad=8)
        ax.set_ylim(0, 0.36)
        ax.spines["left"].set_color(RULE)
        ax.tick_params(length=0)
        ax.yaxis.set_major_locator(plt.MultipleLocator(0.1))
        if c == "IND":
            ax.set_ylabel("Share MAE", fontsize=10, color=MUTE)

    axes[0].text(
        0.98,
        0.08,
        "AlphaEarth",
        transform=axes[0].transAxes,
        ha="right",
        color=TEAL,
        fontsize=10,
        fontweight="bold",
    )
    axes[0].text(
        0.98,
        0.02,
        "GHSL",
        transform=axes[0].transAxes,
        ha="right",
        color=AMBER,
        fontsize=10,
        fontweight="bold",
    )
    fig.subplots_adjust(left=0.08, right=0.98, top=0.78, bottom=0.16, wspace=0.18)
    path = OUT / "01_protocol_ind_jpn_mae.png"
    fig.savefig(path, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return path


def fig_japan_loco_cities() -> Path:
    """Claim: under LOCO, GHSL beats AE in most Japanese cities."""
    loco = pd.read_csv(INTL / "mae_by_city_IND_JPN_loco_res_nres.csv")
    j = loco[loco["country"] == "JPN"].copy()
    j["ae"] = j[["PLS_mean", "Ridge_mean"]].min(axis=1)
    j["ghsl"] = j["BUILT-S_mean"]
    j["city"] = j["city"].str.replace("JPN_", "", regex=False).str.title()
    j["gap"] = j["ae"] - j["ghsl"]  # positive => GHSL better
    j = j.sort_values("gap", ascending=True)

    fig, ax = plt.subplots(figsize=(8.4, 5.6))
    fig.text(
        0.02,
        0.97,
        "Japan under leave-one-country-out: GHSL lower MAE in 7 of 10 cities",
        ha="left",
        va="top",
        fontsize=13,
        fontweight="bold",
        color=NAVY,
    )
    fig.text(
        0.02,
        0.925,
        "Train on India only · score each Japan city · share MAE · AlphaEarth = best of Ridge/PLS",
        ha="left",
        va="top",
        fontsize=10,
        color=MUTE,
    )

    y = np.arange(len(j))
    for i, r in enumerate(j.itertuples()):
        ax.plot([r.ghsl, r.ae], [i, i], color="#C9D0D7", lw=2, zorder=1)
        ax.scatter(r.ghsl, i, s=55, color=AMBER, zorder=3)
        ax.scatter(r.ae, i, s=55, color=TEAL, zorder=3)

    ax.set_yticks(y, j["city"].tolist(), fontsize=10.5)
    ax.set_xlabel("Share MAE (lower better)", fontsize=10, color=MUTE)
    ax.set_xlim(0.15, 0.42)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=RULE, lw=0.7)
    ax.set_axisbelow(True)

    # direct key
    ax.text(0.78, 0.04, "AlphaEarth", transform=ax.transAxes, color=TEAL, fontsize=10, fontweight="bold")
    ax.text(0.78, -0.02, "GHSL", transform=ax.transAxes, color=AMBER, fontsize=10, fontweight="bold")

    # annotate highest AE MAE city
    cities = j["city"].tolist()
    wi = int(np.argmax(j["ae"].to_numpy()))
    ax.annotate(
        f"{cities[wi]} {j['ae'].iloc[wi]:.2f}",
        (j["ae"].iloc[wi], y[wi]),
        textcoords="offset points",
        xytext=(8, 0),
        fontsize=9,
        color=TEAL,
    )

    fig.subplots_adjust(left=0.16, right=0.96, top=0.84, bottom=0.12)
    path = OUT / "02_japan_cities_loco_mae.png"
    fig.savefig(path, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return path


def fig_region_f1() -> Path:
    """Claim: AlphaEarth city-mean holds across regions; GHSL falls outside the US."""
    ae = pd.read_csv(ROOT / "outputs/ae_perf_by_region/ae_best_score_by_city.csv")
    gh = pd.read_csv(ROOT / "outputs/ghsl_perf_by_region/ghsl_macro_f1_by_city.csv")

    # Africa: drop Aswan from GHSL to match AE board (9 cities)
    gh = gh[~((gh["region"] == "Africa") & (gh["city"] == "Aswan"))].copy()

    rows = []
    for region in ["United States", "India", "Africa"]:
        a = ae[ae["region"] == region]["score"]
        g = gh[gh["region"] == region]["macro_f1"]
        # align on cities present in both
        cities = sorted(set(ae[ae.region == region].city) & set(gh[gh.region == region].city))
        aa = ae[(ae.region == region) & (ae.city.isin(cities))].set_index("city")["score"]
        gg = gh[(gh.region == region) & (gh.city.isin(cities))].set_index("city")["macro_f1"]
        m = pd.DataFrame({"ae": aa, "gh": gg}).dropna()
        wins = int((m["ae"] > m["gh"]).sum())
        rows.append(
            dict(
                region=region.replace("United States", "US"),
                ae=float(m["ae"].mean()),
                gh=float(m["gh"].mean()),
                n=len(m),
                wins=wins,
            )
        )
    d = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    fig.text(
        0.02,
        0.97,
        "AlphaEarth city-mean holds across regions; GHSL drops outside the US",
        ha="left",
        va="top",
        fontsize=13,
        fontweight="bold",
        color=NAVY,
    )
    fig.text(
        0.02,
        0.92,
        "Leave-one-city-out · building cells · city-mean class score",
        ha="left",
        va="top",
        fontsize=10,
        color=MUTE,
    )

    y = np.arange(len(d))[::-1]
    for i, r in enumerate(d.itertuples()):
        yi = y[i]
        ax.plot([r.gh, r.ae], [yi, yi], color="#C9D0D7", lw=3, zorder=1)
        ax.scatter(r.gh, yi, s=90, color=AMBER, zorder=3)
        ax.scatter(r.ae, yi, s=90, color=TEAL, zorder=3)
        ax.text(r.ae + 0.012, yi, f"{r.ae:.2f}  ({r.wins}/{r.n})", va="center", color=TEAL, fontsize=11, fontweight="bold")
        ax.text(r.gh - 0.012, yi, f"{r.gh:.2f}", va="center", ha="right", color=AMBER, fontsize=11, fontweight="bold")

    ax.set_yticks(y, d["region"].tolist(), fontsize=12, fontweight="bold")
    ax.set_xlim(0.55, 0.92)
    ax.set_xlabel("City-mean score (higher better)", fontsize=10, color=MUTE)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=RULE, lw=0.7)
    ax.set_axisbelow(True)
    ax.text(0.02, -0.12, "AlphaEarth", transform=ax.transAxes, color=TEAL, fontsize=10, fontweight="bold")
    ax.text(0.18, -0.12, "GHSL", transform=ax.transAxes, color=AMBER, fontsize=10, fontweight="bold")

    fig.subplots_adjust(left=0.14, right=0.96, top=0.80, bottom=0.16)
    path = OUT / "03_region_citymean_f1.png"
    fig.savefig(path, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return path


def fig_africa_countries() -> Path:
    """Claim: AlphaEarth Ridge beats GHSL in 3 of 5 African countries on MAE."""
    s = json.loads((ROOT / "outputs/ghsl_built_s_vs_ae_intl/africa_20261113_020114/summary.json").read_text())
    rows = []
    for r in s["mae_by_country"]:
        ae = min(r["ae_ridge"], r["ae_pls"])
        rows.append(dict(country=r["country"], ae=ae, ghsl=r["ghsl_built_s"]))
    d = pd.DataFrame(rows)
    names = {"EGY": "Egypt", "GHA": "Ghana", "KEN": "Kenya", "NGA": "Nigeria", "ZAF": "South Africa"}
    d["name"] = d["country"].map(names)
    d["win"] = d["ae"] < d["ghsl"]
    d = d.sort_values("ae")

    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    n_win = int(d["win"].sum())
    fig.text(
        0.02,
        0.97,
        f"Africa countries: AlphaEarth lower MAE in {n_win} of {len(d)}",
        ha="left",
        va="top",
        fontsize=13,
        fontweight="bold",
        color=NAVY,
    )
    fig.text(
        0.02,
        0.915,
        "Share MAE by country · AlphaEarth = best of Ridge/PLS · lower better",
        ha="left",
        va="top",
        fontsize=10,
        color=MUTE,
    )

    y = np.arange(len(d))
    for i, r in enumerate(d.itertuples()):
        ax.plot([r.ghsl, r.ae], [i, i], color="#C9D0D7", lw=2.5, zorder=1)
        ax.scatter(r.ghsl, i, s=70, color=AMBER, zorder=3)
        ax.scatter(r.ae, i, s=70, color=TEAL, zorder=3)
        ax.text(max(r.ae, r.ghsl) + 0.008, i, f"{r.ae:.2f} vs {r.ghsl:.2f}", va="center", fontsize=10, color=NAVY)

    ax.set_yticks(y, d["name"].tolist(), fontsize=11)
    ax.set_xlim(0.15, 0.30)
    ax.set_xlabel("Share MAE", fontsize=10, color=MUTE)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=RULE, lw=0.7)
    ax.set_axisbelow(True)

    fig.subplots_adjust(left=0.20, right=0.96, top=0.78, bottom=0.14)
    path = OUT / "04_africa_country_mae.png"
    fig.savefig(path, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return path


def main() -> None:
    _style()
    paths = [
        fig_protocol_country(),
        fig_japan_loco_cities(),
        fig_region_f1(),
        fig_africa_countries(),
    ]
    for p in paths:
        dest = DECK / p.name
        shutil.copy2(p, dest)
        print("Wrote", p)
        print("  →", dest)

    # win counts for manifest
    country = pd.read_csv(INTL / "mae_by_country_protocol.csv")
    country["ae"] = country.apply(_best_ae, axis=1)
    loco_j = pd.read_csv(INTL / "mae_by_city_IND_JPN_loco_res_nres.csv")
    loco_j = loco_j[loco_j.country == "JPN"]
    loco_j["ae"] = loco_j[["PLS_mean", "Ridge_mean"]].min(axis=1)
    j_wins_ae = int((loco_j["ae"] < loco_j["BUILT-S_mean"]).sum())

    manifest = {
        "outdir": str(OUT.relative_to(ROOT)),
        "figures": [str(p.relative_to(ROOT)) for p in paths],
        "sources": {
            "ind_jpn_protocols": str(INTL.relative_to(ROOT)),
            "ae_city_board": "outputs/ae_perf_by_region/ae_best_score_by_city.csv",
            "ghsl_city_board": "outputs/ghsl_perf_by_region/ghsl_macro_f1_by_city.csv",
            "africa_intl": "outputs/ghsl_built_s_vs_ae_intl/africa_20261113_020114",
        },
        "claims": {
            "01": "Leave-one-country-out raises AE MAE in Japan; India holds",
            "02": f"Japan LOCO: AE lower MAE in {j_wins_ae}/10 cities",
            "03": "AE city-mean holds across US/India/Africa; GHSL drops outside US",
            "04": "Africa country MAE: AE vs GHSL",
        },
        "country_protocol": country.to_dict(orient="records"),
    }
    (OUT / "snapshot.json").write_text(json.dumps(manifest, indent=2))
    md = [
        "# Cross-country / cross-region generalisation",
        "",
        f"![]({paths[0].name})",
        "",
        f"![]({paths[1].name})",
        "",
        f"![]({paths[2].name})",
        "",
        f"![]({paths[3].name})",
        "",
    ]
    (OUT / "README.md").write_text("\n".join(md))
    print("Wrote", OUT / "snapshot.json")


if __name__ == "__main__":
    main()
