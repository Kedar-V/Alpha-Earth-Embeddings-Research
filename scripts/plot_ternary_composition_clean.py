#!/usr/bin/env python3
"""Clean ternary composition figures for the Kyle deck (slide: mixed-cell simplex).

Claim: scored cells sit on the class–empty edges, almost never between the two classes.

No protocol footnotes, no “never sampled” asides, no long edge essays.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path("/home/kv133/Alpha-Earth-Embeddings-Research")
RUN = ROOT / "outputs/week18_labels_v2_unknown/20261119_073429"
OUT_NB = ROOT / "notebooks/figures/week20_kyle"
OUT_DECK = ROOT / "presentation/figures/deck"
OUT_NB.mkdir(parents=True, exist_ok=True)
OUT_DECK.mkdir(parents=True, exist_ok=True)

NAVY = "#0B2238"
MUTE = "#4B5A6E"
TEAL = "#2B9DB0"
RES = np.array(mpl.colors.to_rgb("#2166c4"))
NRES = np.array(mpl.colors.to_rgb("#C27A2C"))
EPS = 1e-9
H3 = np.sqrt(3) / 2
NT = 30


def composition(tr, tn):
    tr, tn = np.asarray(tr, float), np.asarray(tn, float)
    te = 1 - tr - tn
    hr, hn, he = tr > EPS, tn > EPS, te > EPS
    return np.select(
        [
            ~hr & ~hn,
            hr & ~hn & ~he,
            hr & ~hn & he,
            ~hr & hn & ~he,
            ~hr & hn & he,
            hr & hn & ~he,
        ],
        [
            "none",
            "res_full",
            "res_empty",
            "nres_full",
            "nres_empty",
            "res_nres",
        ],
        "all_three",
    )


def tcolor(sn, d):
    sn, d = np.atleast_1d(sn)[:, None], np.atleast_1d(d)[:, None]
    base = (1 - sn) * RES + sn * NRES
    lo = 1 - (1 - base) * np.clip(d / 0.55, 0, 1)
    return np.where(d <= 0.55, lo, base * (1 - 0.8 * np.clip((d - 0.55) / 0.45, 0, 1)))


def _xy(r, n):
    e = 1 - r - n
    return n + 0.5 * e, H3 * e


def ternary_fig(df: pd.DataFrame, panel: str, out_stem: str) -> Path:
    tr = np.clip(df.tr.to_numpy(float), 0, 1)
    tn = np.clip(df.tn.to_numpy(float), 0, 1)
    s = np.maximum(tr + tn, 1)
    tr, tn = tr / s, tn / s
    te = 1 - tr - tn
    counts = pd.Series(composition(df.tr, df.tn)).value_counts(normalize=True)

    def p(k: str) -> float:
        return float(counts.get(k, 0.0))

    fig = plt.figure(figsize=(8.2, 6.4), facecolor="white")
    fig.text(
        0.02,
        0.96,
        f"{panel} · {len(df):,} cells",
        ha="left",
        va="top",
        fontsize=13,
        fontweight="bold",
        color=MUTE if panel == "GHSL" else TEAL,
    )

    ax = fig.add_axes([0.14, 0.06, 0.72, 0.82])
    hr, hn, he = tr > EPS, tn > EPS, te > EPS
    inner = hr & hn & he
    a, bb = tr[inner] * NT, tn[inner] * NT
    i, j = np.floor(a).astype(int), np.floor(bb).astype(int)
    up = (a - i) + (bb - j) <= 1
    i, j = np.clip(i, 0, NT - 1), np.clip(j, 0, NT - 1)
    tri_counts: dict[tuple, int] = {}
    for key in zip(i, j, up):
        tri_counts[key] = tri_counts.get(key, 0) + 1

    edges_def = [
        ("res_empty", hr & ~hn & he, tr, ((1, 0), (0, 0))),
        ("nres_empty", ~hr & hn & he, tn, ((0, 1), (0, 0))),
        ("res_nres", hr & hn & ~he, tr, ((1, 0), (0, 1))),
    ]
    edge_counts = []
    for _, m, t, _ in edges_def:
        k = np.clip(np.floor(t[m] * NT).astype(int), 0, NT - 1)
        edge_counts.append(np.bincount(k, minlength=NT))

    vmax = max(max(tri_counts.values(), default=1), max(e.max() for e in edge_counts))
    norm = mpl.colors.LogNorm(1, vmax)
    W, CEN = 0.035, np.array([0.5, H3 / 3])
    F = (H3 / 3 - W) / (H3 / 3)
    shrink = lambda q: CEN + F * (np.asarray(q, float) - CEN)

    polys, vals, shares = [], [], []
    for (ii, jj, u), v in tri_counts.items():
        vs = [(ii, jj), (ii + 1, jj), (ii, jj + 1)] if u else [(ii + 1, jj), (ii, jj + 1), (ii + 1, jj + 1)]
        polys.append([shrink(_xy(r / NT, n / NT)) for r, n in vs])
        vals.append(v)
        cr = np.mean([r for r, _ in vs])
        cn = np.mean([n for _, n in vs])
        shares.append(cn / (cr + cn))
    for (nm, _, _, (A, B)), cnt in zip(edges_def, edge_counts):
        A, B = np.array(_xy(*A)), np.array(_xy(*B))
        for k in range(NT):
            if cnt[k] == 0:
                continue
            p0, p1 = B + (A - B) * k / NT, B + (A - B) * (k + 1) / NT
            polys.append([p0, p1, shrink(p1), shrink(p0)])
            vals.append(cnt[k])
            shares.append(
                {"res_empty": 0.0, "nres_empty": 1.0, "res_nres": 1 - (k + 0.5) / NT}[nm]
            )

    fc = tcolor(np.array(shares), norm(np.array(vals, float)))
    ax.add_collection(mpl.collections.PolyCollection(polys, facecolors=fc, edgecolors=fc, linewidths=0.3))
    ax.plot([0, 1, 0.5, 0], [0, 0, H3, 0], color=MUTE, lw=0.9)

    # Short corner + edge labels with percents only
    ax.text(
        -0.02, -0.03, f"Residential\n{p('res_full') * 100:.1f}%",
        ha="right", va="top", color=RES, fontsize=10, fontweight="bold",
    )
    ax.text(
        1.02, -0.03, f"Non-residential\n{p('nres_full') * 100:.1f}%",
        ha="left", va="top", color=NRES, fontsize=10, fontweight="bold",
    )
    ax.text(
        0.5, H3 + 0.025, "Empty",
        ha="center", va="bottom", color=MUTE, fontsize=10, fontweight="bold",
    )
    ax.text(
        0.22, H3 / 2, f"Res + empty\n{p('res_empty') * 100:.1f}%",
        ha="right", va="center", color=RES, fontsize=9.5,
    )
    ax.text(
        0.78, H3 / 2, f"Nres + empty\n{p('nres_empty') * 100:.1f}%",
        ha="left", va="center", color=NRES, fontsize=9.5,
    )
    ax.text(
        0.5, -0.03, f"Res + nres  {p('res_nres') * 100:.1f}%",
        ha="center", va="top", color="#7b3fb0", fontsize=9.5, fontweight="bold",
    )
    ax.text(
        0.5, 0.27, f"All three\n{p('all_three') * 100:.1f}%",
        ha="center", va="center", color="#7b3fb0", fontsize=9,
    )

    ax.set_xlim(-0.08, 1.08)
    ax.set_ylim(-0.14, H3 + 0.10)
    ax.set_aspect("equal")
    ax.axis("off")

    # Compact color key (no essay)
    cax = fig.add_axes([0.70, 0.86, 0.26, 0.045])
    dd = np.linspace(0, 1, 200)
    rows = np.array([0.0, 1.0])
    cax.imshow(np.stack([tcolor(np.full_like(dd, r), dd) for r in rows]), aspect="auto", extent=(0, 1, 1.5, -0.5))
    cax.set_yticks([0, 1], ["residential", "non-res"], fontsize=7)
    tk = [t for t in 10.0 ** np.arange(0, 7) if t <= vmax]
    cax.set_xticks([norm(t) for t in tk], [f"$10^{{{int(np.log10(t))}}}$" for t in tk], fontsize=7)
    cax.tick_params(length=0, colors=MUTE)
    for sp in cax.spines.values():
        sp.set_visible(False)
    cax.set_xlabel("cells / bin", fontsize=7.5, color=MUTE, labelpad=1)

    paths = []
    for dest in (OUT_NB, OUT_NB / "deck", OUT_DECK):
        dest.mkdir(parents=True, exist_ok=True)
        path = dest / f"{out_stem}.png"
        fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white", pad_inches=0.08)
        fig.savefig(path.with_suffix(".svg"), bbox_inches="tight", facecolor="white", pad_inches=0.08)
        paths.append(path)
    plt.close(fig)
    return paths[0]


def main() -> None:
    ae = pd.read_parquet(RUN / "artifacts/ae_tiles.parquet")
    gh = pd.read_parquet(RUN / "artifacts/ghsl_tiles.parquet")
    # match notebook: AE needs bal flag
    print(f"AE bal={int(ae.bal.sum()):,} GHSL bal={int(gh.bal.sum()):,}")
    p1 = ternary_fig(ae[ae.bal], "AlphaEarth", "02_ternary_alphaearth")
    p2 = ternary_fig(gh[gh.bal], "GHSL", "02b_ternary_ghsl")
    print("Wrote", p1)
    print("Wrote", p2)
    # ensure deck copies match
    for stem in ("02_ternary_alphaearth", "02b_ternary_ghsl"):
        src = OUT_NB / "deck" / f"{stem}.png"
        shutil.copy2(src, OUT_DECK / f"{stem}.png")
        shutil.copy2(src.with_suffix(".svg"), OUT_DECK / f"{stem}.svg")
    print("Deck copies →", OUT_DECK)


if __name__ == "__main__":
    main()
