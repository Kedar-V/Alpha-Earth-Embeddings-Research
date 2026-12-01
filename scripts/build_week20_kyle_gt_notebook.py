#!/usr/bin/env python3
"""Build notebooks/week20_kyle_ground_truth.ipynb: answers to Kyle's ground-truth and sampling questions (meeting, Nov 2026).

Data: only the run behind the current ground-truth flow canvas (presentation/canvas/gt_flow.html, section 1):
outputs/week18_labels_v2_unknown/20261119_073429 plus the inputs that run read (Overture box files, building_bbox_grid
embeddings + aef_cells_extra). Figures (PNG + editable SVG) go to notebooks/figures/week20_kyle/; title-free slide versions to notebooks/figures/week20_kyle/deck/.

Figures follow the repo's data-visualization-principles skill: one claim per figure in a left-aligned active title computed
from the data, direct labels instead of side legends, one colour per class kept across figures (teal residential, ochre
non-residential, grey empty, blue for the focal comparison), single-hue ramps for densities, bars from zero.

  python scripts/build_week20_kyle_gt_notebook.py
  jupyter nbconvert --to notebook --execute --inplace notebooks/week20_kyle_ground_truth.ipynb
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks/week20_kyle_ground_truth.ipynb"
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Ground truth, sampling and evaluation: answers for Kyle

Questions from the meeting, answered with **only** the data behind the current ground-truth flow canvas
(week-18 run `outputs/week18_labels_v2_unknown/20261119_073429`, the same run section 1 of the canvas shows).

1. **Ground-truth distribution**: residential vs non-residential share per cell and how often cells are mixed
2. **Sampling procedure and boundaries**: exactly which area each study box covers and how footprints and cells enter
3. **Count vs area balancing**: why balancing by polygon count skewed the data, and what area balancing gives
4. **Correlated samples**: how many cells each building contributes, and how clustered the cells are
5. **Does correlation inflate the scores?** within-box random vs building-grouped vs spatially blocked splits, against leave-one-box-out; reweighted LORO
6. **Classification vs regression metrics** for AlphaEarth and GHSL

Every number below is computed from stored artifacts in this notebook. Figures are saved as PNG and SVG in `notebooks/figures/week20_kyle/`.
""")

code("""
import json, sys, numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
from pathlib import Path
ROOT = Path.cwd().resolve()
while not (ROOT / "scripts").exists(): ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "scripts"))
import build_building_type_dataset as bt

R = ROOT / "outputs/week18_labels_v2_unknown/20261119_073429"
FIG = ROOT / "notebooks/figures/week20_kyle"; FIG.mkdir(parents=True, exist_ok=True)
S = json.loads((R / "summary.json").read_text())
SEED, SHARE_MAX, EPS = S["config"]["seed"], S["config"]["share_max"], 1e-3

# ---- figure style (data-visualization-principles): one hue per class, kept across figures; grey for context
INK, MUTED, GRID = "#15202b", "#5b6875", "#c5ccd3"
RES_C, NRES_C, EMP_C, ACC, ACC2 = "#1f8fa3", "#b8701f", "#9aa5b1", "#2357c6", "#9db5e6"
RAMP = mpl.colors.LinearSegmentedColormap.from_list("ink", ["#dde5ec", "#5b7186", "#15202b"])
plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "svg.fonttype": "none", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                     "axes.titlesize": 10, "legend.frameon": False})
SRC = "Source: Overture 2026-10-21.0 footprints with OSM use tags; AlphaEarth 2024 10 m grid; GHS-BUILT-S 2018. Week-18 run 20261119_073429."
BOX = {"Atlanta_SE": "Atlanta", "Boston_NE": "Boston", "Chicago_MW": "Chicago", "Denver_W": "Denver", "Houston_S": "Houston",
       "LA_W": "Los Angeles", "NYC_NE": "New York", "Phoenix_SW": "Phoenix", "SF_W": "San Francisco", "Seattle_NW": "Seattle"}

def frame(w, h, title, subtitle, foot=SRC):
    \"\"\"Figure with a left-aligned active title, a subtitle, and a source footnote; returns fig and the free area for axes.\"\"\"
    fig = plt.figure(figsize=(w, h)); fig._chrome = []
    fig._chrome.append(fig.text(.012, 1 - .14 / h, title, ha="left", va="top", fontsize=13, weight="bold", color=INK))
    fig._chrome.append(fig.text(.012, 1 - .50 / h, subtitle, ha="left", va="top", fontsize=9.5, color=MUTED))
    if foot: fig._chrome.append(fig.text(.012, .08 / h, foot, ha="left", va="bottom", fontsize=7.5, color=MUTED))
    fig._rect = (0, .42 / h, 1, 1 - .85 / h)
    return fig

DECK_SCALE = 1.35

def save(fig, name, tight=True):
    if tight: fig.tight_layout(rect=fig._rect)
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight"); fig.savefig(FIG / f"{name}.svg", bbox_inches="tight")
    # slide version: the slide title carries the claim, and labels are enlarged because the figure is shown smaller on a slide
    for t in fig._chrome: t.set_visible(False)
    hidden = [t for t in fig.findobj(mpl.text.Text) if t.get_gid() == "deck_hide"]
    for t in hidden: t.set_visible(False)
    txt = [t for t in fig.findobj(mpl.text.Text) if t.get_visible() and t.get_text()]; old = [t.get_fontsize() for t in txt]
    for t, f in zip(txt, old): t.set_fontsize(f * DECK_SCALE)
    if tight: fig.tight_layout(rect=(0, 0, 1, 1))
    (FIG / "deck").mkdir(exist_ok=True); fig.savefig(FIG / "deck" / f"{name}.png", dpi=220, bbox_inches="tight", pad_inches=.08)
    for t, f in zip(txt, old): t.set_fontsize(f)
    for t in fig._chrome + hidden: t.set_visible(True)
    plt.show()

def bare(ax, x=True, y=True):
    for s in ("left", "bottom"): ax.spines[s].set_visible(False)
    if not x: ax.xaxis.set_visible(False)
    if not y: ax.yaxis.set_visible(False)
    ax.tick_params(length=0)

pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
ae = pd.read_parquet(R / "artifacts/ae_tiles.parquet")          # AlphaEarth grid: every cell whose centre is in a kept building
gh = pd.read_parquet(R / "artifacts/ghsl_tiles.parquet")        # GHSL grid, same rule
lab = pd.read_parquet(R / "artifacts/buildings.parquet")        # labelled footprints (row position = building index)
bid = pd.concat([pd.read_parquet(f, columns=["bidx", "region", "utm_x", "utm_y"]) for f in sorted((R / "checkpoints/ae").glob("*.parquet"))])
ae = ae.merge(bid, on=["region", "utm_x", "utm_y"], how="left", validate="one_to_one")
assert ae.bidx.notna().all()
REG = sorted(ae.region.unique())
print(f"run {R.name} · AE cells {len(ae):,} (in scope {ae.scope.sum():,}, balanced {ae.bal.sum():,}) · "
      f"GHSL cells {len(gh):,} (balanced {gh.bal.sum():,}) · labelled footprints {len(lab):,}")
""")

# ---------------------------------------------------------------- 1
md("""
## 1. Ground-truth distribution

Each 10 m cell has two numbers: **tr** = share of the cell covered by residential footprints, **tn** = share covered by
non-residential footprints (area of the union of each class's footprints ∩ cell ÷ cell area). The rest, **1 − tr − tn**, is
not covered by any labelled footprint ("empty part").

How cells enter (week 18): a cell is a sample only if its **centre lies inside a kept labelled footprint**, so fully empty
cells are never sampled, but a cell can be partly empty (a building edge). Cells touching an unknown-use footprint are left out.
The class label is the larger share, or *empty* if tr + tn < 0.15.

Mixed here means **both tr > 0 and tn > 0**. Overture gives each footprint one use, so a mixed cell is one that straddles the
wall between a residential and a non-residential building, not a mixed-use building.
""")

code("""
def composition(tr, tn):
    tr, tn = np.asarray(tr, float), np.asarray(tn, float); te = 1 - tr - tn
    hr, hn, he = tr > EPS, tn > EPS, te > EPS
    return np.select([~hr & ~hn, hr & ~hn & ~he, hr & ~hn & he, ~hr & hn & ~he, ~hr & hn & he, hr & hn & ~he],
                     ["no labelled building", "res only, full", "res + empty part", "non-res only, full", "non-res + empty part", "res + non-res, full"],
                     "res + non-res + empty part")
ORDER = ["res only, full", "res + empty part", "non-res only, full", "non-res + empty part", "res + non-res, full", "res + non-res + empty part", "no labelled building"]
LBL = {"res only, full": "Residential only, fully covered", "res + empty part": "Residential + empty part (building edge)",
       "non-res only, full": "Non-residential only, fully covered", "non-res + empty part": "Non-residential + empty part (building edge)",
       "res + non-res, full": "Residential + non-residential", "res + non-res + empty part": "Residential + non-residential + empty part"}
COMP = {}
for name, df in [("AE in scope", ae[ae.scope]), ("AE balanced (scored)", ae[ae.bal]), ("GHSL balanced (scored)", gh[gh.bal])]:
    c = pd.Series(composition(df.tr, df.tn)).value_counts(normalize=True).reindex(ORDER).fillna(0); COMP[name] = c
    mixed = ((df.tr > EPS) & (df.tn > EPS)).mean() * 100; part_empty = ((1 - df.tr - df.tn) > EPS).mean() * 100
    print(f"{name:24s} n={len(df):>9,} · mixed (both > 0) {mixed:5.2f}% · has an empty part {part_empty:5.1f}%")
    print("   " + " · ".join(f"{k} {v * 100:.1f}%" for k, v in c.items()))
""")

code("""
b = ae[ae.bal]; c = COMP["AE balanced (scored)"].drop("no labelled building")
mixed = c[["res + non-res, full", "res + non-res + empty part"]].sum(); o = c.sort_values()
fig = frame(9.5, 4.3, f"Only {mixed:.1%} of scored cells contain both residential and non-residential area",
            f"Share of {len(b):,} scored 10 m cells by what covers each cell (AlphaEarth grid, ten US study boxes)")
ax = fig.add_subplot(); is_mixed = [k.startswith("res + non-res") for k in o.index]
ax.barh(range(len(o)), o * 100, color=[ACC if m else GRID for m in is_mixed], height=.68)
ax.set_yticks(range(len(o)), [LBL[k] for k in o.index])
for i, (v, m) in enumerate(zip(o * 100, is_mixed)):
    ax.text(v + .6, i, f"{v:.1f}%", va="center", fontsize=9, color=ACC if m else INK, weight="bold" if m else "normal")
ax.text(o.max() * 100 * .1, 0.5, "← mixed: a cell straddling the wall between two buildings of different use", va="center", fontsize=8.5, color=ACC)
ax.set_xlim(0, o.max() * 100 * 1.15); bare(ax, x=False)
save(fig, "01_cell_composition")
""")

code("""
cov = (b.tr + b.tn).clip(0, 1); edges = np.r_[np.arange(0, 1, .1), 1 - EPS, 1 + EPS]
names = [f"{int(lo * 100)}–{int(lo * 100) + 10}" for lo in np.arange(0, 1, .1)] + ["100"]; names[-2] = "90–<100"
part = {c_: (cov[b.tc == c_] < 1 - EPS).mean() for c_ in ("res", "nres")}
fig = frame(10.5, 4.0, f"{part['res']:.0%} of residential cells are building edges, against {part['nres']:.0%} of non-residential cells",
            "Total building cover of each scored cell (residential + non-residential share), by the cell's class; edges are cells under 100% cover")
axs = fig.subplots(1, 2, sharey=True)
for ax, c_, col, nm in [(axs[0], "res", RES_C, "Residential cells"), (axs[1], "nres", NRES_C, "Non-residential cells")]:
    h = np.histogram(cov[b.tc == c_], edges)[0] / (b.tc == c_).sum() * 100
    ax.bar(range(len(h) - 1), h[:-1], width=1, color=col, alpha=.55, edgecolor="white", lw=.6)
    ax.bar(len(h) - 1 + .25, h[-1], width=1, color=col, edgecolor="white", lw=.6)
    ax.text(len(h) - 1 + .25, h[-1] + 1, f"{h[-1]:.0f}%", ha="center", fontsize=9, color=col, weight="bold")
    ax.set_xticks([0, 2, 4, 6, 8, len(h) - 1 + .25], [names[i] for i in (0, 2, 4, 6, 8)] + ["fully\\ncovered"], fontsize=8.5)
    ax.set_title(nm, loc="left", color=col, weight="bold"); ax.set_xlabel("building cover of the cell (%)")
    ax.grid(axis="y", color=GRID, lw=.5); ax.set_axisbelow(True); bare(ax)
axs[0].set_ylabel("% of cells in the class")
save(fig, "01b_cover_by_class")
""")

md("""
**Simplex (ternary) view.** Each cell is a point inside the triangle residential / non-residential / empty part.
Points on the residential–empty edge are building edges; points on the base are mixed cells.
""")

code("""
H3 = np.sqrt(3) / 2
NT = 30                                                                          # simplex subdivisions per side
T_RES, T_NRES, T_MIX = np.array(mpl.colors.to_rgb("#2166c4")), np.array(mpl.colors.to_rgb("#e07b16")), "#7b3fb0"
def tcolor(sn, d):
    \"\"\"Bin colour: hue from non-residential share of the built part sn (0 = blue residential, 1 = orange non-residential),
    darkness from log-scaled count d in [0, 1]: white -> full hue at d = .55 -> near-black of that hue at d = 1.\"\"\"
    sn, d = np.atleast_1d(sn)[:, None], np.atleast_1d(d)[:, None]
    base = (1 - sn) * T_RES + sn * T_NRES
    lo = 1 - (1 - base) * np.clip(d / .55, 0, 1)
    return np.where(d <= .55, lo, base * (1 - .8 * np.clip((d - .55) / .45, 0, 1)))
def _xy(r, n):                                                                   # barycentric (res, non-res) -> plot coords
    e = 1 - r - n; return n + .5 * e, H3 * e
def ternary_fig(df, grid, name):
    tr, tn = np.clip(df.tr.to_numpy(float), 0, 1), np.clip(df.tn.to_numpy(float), 0, 1)
    s = np.maximum(tr + tn, 1); tr, tn = tr / s, tn / s; te = 1 - tr - tn      # (tr + tn can exceed 1 where class footprints overlap)
    c = pd.Series(composition(df.tr, df.tn)).value_counts(normalize=True)
    p = lambda k: c.get(k, 0)
    fig = frame(9.5, 7.2, "Cells lie on the class–empty edges, almost never between the two classes",
                f"{len(df):,} scored 10 m cells on the {grid} grid, placed by residential, non-residential and empty share")
    ax = fig.add_axes([.17, .1, .66, .68])
    # Binning aligned with the simplex (a hexagon grid aliases against the 60° edges and draws a false sawtooth).
    # Cells strictly inside: counted in a triangular grid whose sides run parallel to all three edges.
    # Cells exactly on an edge (one share = 0): a 1-D quantity, counted in NT equal segments drawn as a strip outside that edge.
    # Cells exactly at a corner (single class, fully covered) are reported by the corner labels.
    hr, hn, he = tr > EPS, tn > EPS, te > EPS
    inner = hr & hn & he
    a, bb = tr[inner] * NT, tn[inner] * NT
    i, j = np.floor(a).astype(int), np.floor(bb).astype(int); up = (a - i) + (bb - j) <= 1
    i, j = np.clip(i, 0, NT - 1), np.clip(j, 0, NT - 1)
    tri_counts = {}
    for key in zip(i, j, up): tri_counts[key] = tri_counts.get(key, 0) + 1
    edges_def = [("res + empty", hr & ~hn & he, tr, ((1, 0), (0, 0)), (-1, 0)),   # along left edge, param = res share
                 ("non-res + empty", ~hr & hn & he, tn, ((0, 1), (0, 0)), (1, 0)),  # right edge
                 ("res + non-res", hr & hn & ~he, tr, ((1, 0), (0, 1)), (0, -1))]  # base
    edge_counts = []
    for _, m, t, _, _ in edges_def:
        k = np.clip(np.floor(t[m] * NT).astype(int), 0, NT - 1); edge_counts.append(np.bincount(k, minlength=NT))
    vmax = max(max(tri_counts.values(), default=1), max(e.max() for e in edge_counts))
    norm = mpl.colors.LogNorm(1, vmax)
    # Everything stays inside the triangle: the interior grid is drawn in an inner triangle (inset by W toward the centroid)
    # and the on-edge strips fill the band between it and the outer boundary.
    W, CEN = .035, np.array([.5, H3 / 3]); F = (H3 / 3 - W) / (H3 / 3)
    shrink = lambda q: CEN + F * (np.asarray(q, float) - CEN)
    polys, vals, shares = [], [], []
    for (ii, jj, u), v in tri_counts.items():
        vs = [(ii, jj), (ii + 1, jj), (ii, jj + 1)] if u else [(ii + 1, jj), (ii, jj + 1), (ii + 1, jj + 1)]
        polys.append([shrink(_xy(r / NT, n / NT)) for r, n in vs]); vals.append(v)
        cr, cn = np.mean([r for r, _ in vs]), np.mean([n for _, n in vs]); shares.append(cn / (cr + cn))
    for (nm, _, _, (A, B), _), cnt in zip(edges_def, edge_counts):
        A, B = np.array(_xy(*A)), np.array(_xy(*B))
        for k in range(NT):
            if cnt[k] == 0: continue
            p0, p1 = B + (A - B) * k / NT, B + (A - B) * (k + 1) / NT
            polys.append([p0, p1, shrink(p1), shrink(p0)]); vals.append(cnt[k])
            shares.append({"res + empty": 0., "non-res + empty": 1., "res + non-res": 1 - (k + .5) / NT}[nm])
    fc = tcolor(np.array(shares), norm(np.array(vals, float)))
    ax.add_collection(mpl.collections.PolyCollection(polys, facecolors=fc, edgecolors=fc, linewidths=.3))
    ax.plot([0, 1, .5, 0], [0, 0, H3, 0], color=MUTED, lw=.8)
    ax.text(-.02, -.03, f"Residential,\\nfully covered\\n{p('res only, full'):.1%}", ha="right", va="top", color=T_RES, fontsize=9.5, weight="bold")
    ax.text(1.02, -.03, f"Non-residential,\\nfully covered\\n{p('non-res only, full'):.1%}", ha="left", va="top", color=T_NRES, fontsize=9.5, weight="bold")
    ax.text(.5, H3 + .03, "Empty part only\\n(never sampled: the cell centre must be in a building)", ha="center", va="bottom", color=MUTED, fontsize=9)
    ax.text(.25 - .04, H3 / 2, f"Residential + empty\\n(building edges)\\n{p('res + empty part'):.1%}", ha="right", va="center", color=T_RES, fontsize=9.5)
    ax.text(.75 + .04, H3 / 2, f"Non-residential + empty\\n(building edges)\\n{p('non-res + empty part'):.1%}", ha="left", va="center", color=T_NRES, fontsize=9.5)
    ax.text(.5, -.03, f"Residential + non-residential: {p('res + non-res, full'):.1%}", ha="center", va="top", color=T_MIX, fontsize=9.5, weight="bold")
    ax.text(.5, .27, f"All three\\n{p('res + non-res + empty part'):.1%}", ha="center", va="center", color=T_MIX, fontsize=9)
    ax.set_xlim(-.05, 1.05); ax.set_ylim(-.12, H3 + .08); ax.set_aspect("equal"); ax.axis("off")
    # 2-D key: colour = residential vs non-residential mix, darkness = cells per bin (log)
    cax = fig.add_axes([.72, .80, .24, .06]); dd = np.linspace(0, 1, 200); rows = np.array([0., .5, 1.])
    cax.imshow(np.stack([tcolor(np.full_like(dd, r), dd) for r in rows]), aspect="auto", extent=(0, 1, 2.5, -.5))
    cax.set_yticks([0, 1, 2], ["residential", "mixed", "non-residential"], fontsize=7.5)
    tk = [t for t in 10.0 ** np.arange(0, 7) if t <= vmax]
    cax.set_xticks([norm(t) for t in tk], [f"$10^{{{int(np.log10(t))}}}$" for t in tk], fontsize=7.5)
    cax.tick_params(length=0, colors=MUTED); [sp.set_visible(False) for sp in cax.spines.values()]
    cax.set_title("cells per bin (log scale); bands along the edges = cells exactly on that edge", fontsize=8, color=MUTED, pad=4)
    save(fig, name, tight=False)
ternary_fig(ae[ae.bal], "AlphaEarth", "02_ternary_alphaearth")
ternary_fig(gh[gh.bal], "GHSL", "02b_ternary_ghsl")
""")

code("""
tr_, tn_ = b.tr.clip(0, 1), b.tn.clip(0, 1)
only_r, only_n, both = ((tr_ > EPS) & (tn_ <= EPS)).mean(), ((tn_ > EPS) & (tr_ <= EPS)).mean(), ((tr_ > EPS) & (tn_ > EPS)).mean()
fig = frame(7.6, 7.6, "Residential and non-residential area almost never share a cell",
            f"Residential vs non-residential share of {len(b):,} scored cells (AlphaEarth grid)")
ax = fig.add_axes([.13, .1, .74, .66])
h = ax.hist2d(tr_, tn_, bins=50, range=[[0, 1], [0, 1]], norm=mpl.colors.LogNorm(), cmap=RAMP, cmin=1)
ax.plot([0, 1], [1, 0], color=MUTED, lw=.7, ls=(0, (4, 3))); ax.text(.52, .52, "fully covered\\n(shares add to 1)", rotation=-45, color=MUTED, fontsize=8.5, ha="center")
for k, (txt, col) in enumerate([(f"On the x-axis, residential only: {only_r:.1%}", RES_C), (f"On the y-axis, non-residential only: {only_n:.1%}", NRES_C),
                                 (f"Off both axes, both above zero: {both:.2%}", ACC), ("Above the diagonal: residential and non-residential\\nfootprints overlap in the same cell", MUTED)]):
    ax.text(.97, .97 - k * .06, txt, color=col, fontsize=9 if k < 3 else 8, weight="bold" if k < 3 else "normal", ha="right", va="top")
ax.set_xlabel("residential share of the cell"); ax.set_ylabel("non-residential share of the cell"); ax.set_aspect("equal"); bare(ax)
cax = fig.add_axes([.62, .80, .25, .02]); cb = fig.colorbar(h[3], cax=cax, orientation="horizontal")
cb.set_label("cells per bin (log scale)", fontsize=8, color=MUTED, labelpad=2); cb.ax.xaxis.set_label_position("top"); cb.outline.set_visible(False); cb.ax.tick_params(labelsize=7.5, length=0)
save(fig, "03_res_vs_nres_2d", tight=False)
""")

md("**By study box.** Share of scored cells in each composition, and how much of each box's footprints carry a usable use tag.")

code("""
rows = []
for reg in REG:
    s = ae[ae.bal & (ae.region == reg)]; c = pd.Series(composition(s.tr, s.tn)).value_counts(normalize=True) * 100
    fp = S["footprints"][reg]
    rows.append(dict(box=reg, scored_cells=len(s), mixed_pct=((s.tr > EPS) & (s.tn > EPS)).mean() * 100,
                     has_empty_part_pct=((1 - s.tr - s.tn) > EPS).mean() * 100, **{k: c.get(k, 0) for k in ORDER[:6]},
                     footprints=fp["all"], labelled_pct=100 * fp["labelled"] / fp["all"]))
by_box = pd.DataFrame(rows).set_index("box").round(2); by_box
""")

code("""
o = by_box.sort_values("mixed_pct"); top = o.index[-1]; under1 = int((o.mixed_pct < 1).sum())
fig = frame(9.5, 4.6, f"Mixed cells peak in {BOX[top]} at {o.mixed_pct.iloc[-1]:.1f}% and stay under 1% in {under1} of 10 boxes",
            "Share of scored cells with both residential and non-residential area, by study box (AlphaEarth grid)",
            foot="Tagged: share of the box's Overture footprints whose OSM use tag maps to residential or non-residential. " + SRC)
ax = fig.add_subplot(); ax.barh([BOX[r] for r in o.index], o.mixed_pct, color=ACC, height=.66)
xm = o.mixed_pct.max()
for i, (v, l) in enumerate(zip(o.mixed_pct, o.labelled_pct)):
    ax.text(v + xm * .015, i, f"{v:.2f}%", va="center", fontsize=9, color=ACC, weight="bold")
    ax.text(xm * 1.32, i, f"{l:.0f}%", va="center", fontsize=8.5, color=MUTED)
ax.text(xm * 1.32, len(o) - .35, "footprints with a use tag", fontsize=8, color=MUTED, va="bottom")
ax.set_xlim(0, xm * 1.55); bare(ax, x=False)
save(fig, "04_mixed_by_box")
""")

md("""
**Why so few mixed cells, even in New York?** A cell is mixed only if a labelled residential and a labelled non-residential
footprint touch it. The check below counts, for every cell on a kept building, how many Overture footprints (labelled or
not) it overlaps. Many cells cross a building wall, but neighbours usually share a use, and in boxes with few tagged
footprints most neighbours carry no label at all.
""")

code("""
import shapely, pyproj
from shapely import STRtree
lab_y = lab.drop_duplicates("id").set_index("id").y_res
rows = []
for reg in REG:
    t = ae[ae.region == reg]; crs = lab.crs[lab.region == reg].iloc[0]
    o = pd.read_parquet(ROOT / f"datasets/overture_all_buildings/{reg}.parquet", columns=["id", "wkt"]).drop_duplicates("id")
    tf = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    g = shapely.transform(shapely.from_wkt(o.wkt.to_numpy()), lambda xy: np.column_stack(tf.transform(xy[:, 0], xy[:, 1])))
    y = lab_y.reindex(o.id).to_numpy()
    ux, uy = t.utm_x.to_numpy(float), t.utm_y.to_numpy(float); boxes = np.asarray(shapely.box(ux - 5, uy - 5, ux + 5, uy + 5))
    ti, fi = STRtree(g).query(boxes, predicate="intersects")
    keep = shapely.area(shapely.intersection(boxes[ti], g[fi])) > .01; ti, fi = ti[keep], fi[keep]
    d = pd.DataFrame(dict(t=ti, y=y[fi])); n_any = d.groupby("t").size().reindex(range(len(t)), fill_value=0)
    lb = d.dropna(); n_lab = lb.groupby("t").size().reindex(range(len(t)), fill_value=0); ncls = lb.groupby("t").y.nunique().reindex(range(len(t)), fill_value=0)
    p = (ncls == 2)[n_lab >= 2].mean()
    rows.append(dict(box=reg, cells=len(t), touch_2plus_footprints_pct=100 * (n_any >= 2).mean(), touch_2plus_labelled_pct=100 * (n_lab >= 2).mean(),
                     neighbours_differ_pct=100 * p, mixed_now_pct=100 * (ncls == 2).mean(), mixed_if_all_tagged_pct=100 * (n_any >= 2).mean() * p))
walls = pd.DataFrame(rows).set_index("box").round(2); walls
""")

# ---------------------------------------------------------------- 2
md("""
## 2. Sampling procedure and boundaries

**Boundary.** Each study box is a fixed longitude/latitude rectangle (`US_REGIONS` in `scripts/build_building_type_dataset.py`).
It is **not** a city-proper or metro boundary; it was drawn around a dense urban core of each city. A footprint belongs to a box when
its **centroid** falls inside the rectangle. Areas are measured in the box's UTM zone.

**Pipeline** (counts from the run's `summary.json`, all ten boxes):
""")

code("""
bx = pd.DataFrame(bt.US_REGIONS, index=["lon_min", "lat_min", "lon_max", "lat_max"]).T.loc[REG]
geod = pyproj.Geod(ellps="WGS84")
bx["area_km2"] = [abs(geod.polygon_area_perimeter([a, c, c, a], [b_, b_, d, d])[0]) / 1e6 for a, b_, c, d in bx[["lon_min", "lat_min", "lon_max", "lat_max"]].to_numpy()]
bx["footprints"] = [S["footprints"][r]["all"] for r in REG]; bx["labelled"] = [S["footprints"][r]["labelled"] for r in REG]
display(bx.round(3))
B = S["buildings"]; tot = lambda k, f: sum(B[r][k][f] for r in REG)
steps = pd.DataFrame([
    ("Overture footprints, centroid in box", sum(S["footprints"][r]["all"] for r in REG), None),
    ("1 labelled (OSM use tag → res / non-res)", tot("labelled", "res") + tot("labelled", "nres"), f"res {tot('labelled','res'):,} · non-res {tot('labelled','nres'):,}"),
    ("2-3 usable on both grids (an AE and a GHSL cell centre inside)", tot("passed", "res") + tot("passed", "nres"), f"res {tot('passed','res'):,} · non-res {tot('passed','nres'):,}"),
    ("4 area 1:1 per box (kept)", tot("kept", "res") + tot("kept", "nres"), f"res area {tot('kept','a_res')/1e6:.1f} km² = non-res area {tot('kept','a_nres')/1e6:.1f} km²"),
    ("5 AE cells with centre in a kept footprint", S["ae"]["scope"]["on_kept"], f"left out: touching unknown {S['ae']['scope']['unknown']:,}, no embedding {S['ae']['no_embedding']:,}"),
    ("   in scope", S["ae"]["scope"]["in_scope"], f"res {S['ae']['scope']['res']:,} · non-res {S['ae']['scope']['nres']:,} · empty {S['ae']['scope']['empty']:,}"),
    ("6 cells 1:1 per box (scored)", S["ae"]["score"]["n"], f"{S['ae']['score']['res']['n']:,} per class"),
], columns=["step", "count", "detail"]); steps
""")

# ---------------------------------------------------------------- 3
md("""
## 3. Count vs area balancing

Non-residential footprints are far larger than residential ones, and a building yields roughly one cell per 100 m² of
footprint. Balancing by **polygon count** therefore hands non-residential many more cells. Below: what count balancing
would have produced (same buildings that pass step 3, same seed), against the area balancing the canvas uses.
Cells per building are estimated as footprint area ÷ 100 m²; the check shows this tracks the actual cell count closely.
""")

code("""
ok = lab[lab.ok].copy(); ok["bidx"] = ok.index
act = ae[ae.scope].groupby("bidx").size()
chk = ok.loc[ok.kept].assign(actual=lambda d: d.bidx.map(act).fillna(0), est=lambda d: d.area / 100)
print(f"cells per building: actual vs area/100 · correlation {chk[['actual','est']].corr().iloc[0,1]:.3f} · total actual {chk.actual.sum():,.0f} vs estimate {chk.est.sum():,.0f}")
print(ok.groupby("y_res").area.describe(percentiles=[.5, .9, .99]).rename(index={0: "non-res", 1: "res"}).round(0))
rng = np.random.default_rng(SEED); rows = []
for reg, s in ok.groupby("region"):
    r, n = s[s.y_res == 1], s[s.y_res == 0]; m = min(len(r), len(n))
    rc, nc = r.loc[rng.choice(r.index, m, replace=False)], n.loc[rng.choice(n.index, m, replace=False)]
    k = s[s.kept]
    rows.append(dict(box=reg, count_bal_buildings_each=m, count_bal_res_cells=rc.area.sum() / 100, count_bal_nres_cells=nc.area.sum() / 100,
                     area_bal_res_buildings=int((k.y_res == 1).sum()), area_bal_nres_buildings=int((k.y_res == 0).sum()),
                     area_bal_res_cells=k[k.y_res == 1].area.sum() / 100, area_bal_nres_cells=k[k.y_res == 0].area.sum() / 100))
bal = pd.DataFrame(rows).set_index("box")
bal["count_bal_nres_cell_share"] = bal.count_bal_nres_cells / (bal.count_bal_res_cells + bal.count_bal_nres_cells)
bal["area_bal_nres_cell_share"] = bal.area_bal_nres_cells / (bal.area_bal_res_cells + bal.area_bal_nres_cells)
display(bal.round(2))
""")

code("""
o = bal.sort_values("count_bal_nres_cell_share"); lo, hi = o.count_bal_nres_cell_share.min(), o.count_bal_nres_cell_share.max()
med = ok.groupby("y_res").area.median()
fig = frame(9.5, 4.8, f"Balancing by building count would give non-residential {lo:.0%}–{hi:.0%} of the cells",
            f"Non-residential share of cells under each rule, by study box. Median footprint: non-residential {med[0]:.0f} m², residential {med[1]:.0f} m²")
ax = fig.add_subplot(); yy = np.arange(len(o))
ax.axvline(50, color=GRID, lw=1, zorder=0); ax.text(50, len(o) - .35, "equal cells", ha="center", fontsize=8, color=MUTED)
ax.hlines(yy, o.area_bal_nres_cell_share * 100, o.count_bal_nres_cell_share * 100, color=GRID, lw=2.2, zorder=1)
ax.scatter(o.area_bal_nres_cell_share * 100, yy, s=46, color=MUTED, zorder=2); ax.scatter(o.count_bal_nres_cell_share * 100, yy, s=46, color=NRES_C, zorder=2)
for i, v in enumerate(o.count_bal_nres_cell_share * 100): ax.text(v + 1.5, i, f"{v:.0f}%", va="center", fontsize=9, color=NRES_C, weight="bold")
ax.text(o.count_bal_nres_cell_share.iloc[-1] * 100, len(o) - .45, "by building count", ha="center", fontsize=8.5, color=NRES_C, weight="bold")
ax.text(50 - 1.5, len(o) - 1, "by area (used)", ha="right", va="center", fontsize=8.5, color=MUTED, weight="bold")
ax.set_yticks(yy, [BOX[r] for r in o.index]); ax.set_xlim(0, 100); ax.set_xlabel("non-residential share of cells (%)"); ax.set_ylim(-.6, len(o) + .1); bare(ax)
save(fig, "05_count_vs_area_balancing")
""")

# ---------------------------------------------------------------- 4
md("""
## 4. Correlated samples

Kyle's concern: a few large non-residential buildings supply many cells, residential cells come from many small
buildings. Below: cells per building among the **scored** cells, how concentrated they are, the effective number of
independent buildings (Kish: (Σnᵢ)² / Σnᵢ²), and how many other scored cells of the same class sit within 30 m.
""")

code("""
sc = ae[ae.bal]; per_b = sc.groupby(["tc", "bidx"]).size()
rows = []
for c in ["res", "nres"]:
    n = per_b.loc[c].sort_values(ascending=False).to_numpy()
    rows.append(dict(cls=c, cells=n.sum(), buildings=len(n), median_cells_per_building=np.median(n), p90=np.percentile(n, 90), max=n.max(),
                     top1pct_buildings_share_of_cells=n[:max(1, len(n) // 100)].sum() / n.sum(), top10pct_share=n[:max(1, len(n) // 10)].sum() / n.sum(),
                     effective_buildings_kish=n.sum() ** 2 / (n ** 2).sum()))
conc = pd.DataFrame(rows).set_index("cls").round(3); display(conc)
""")

code("""
t10 = conc.top10pct_share
fig = frame(9, 5.4, f"The largest 10% of non-residential buildings supply {t10['nres']:.0%} of non-residential cells",
            f"Cumulative share of scored cells, buildings taken largest first. Residential: {t10['res']:.0%}. "
            f"Effective independent buildings: {conc.effective_buildings_kish['nres']:,.0f} non-res, {conc.effective_buildings_kish['res']:,.0f} res")
ax = fig.add_subplot()
for c, col, nm in [("res", RES_C, "Residential"), ("nres", NRES_C, "Non-residential")]:
    n = np.sort(per_b.loc[c].to_numpy())[::-1]; xs = np.arange(1, len(n) + 1) / len(n) * 100; ys = np.cumsum(n) / n.sum() * 100
    ax.plot(xs, ys, color=col, lw=2.2)
    xl = 1.0 if c == "nres" else 3.0; yl = 32 if c == "nres" else 12
    ax.text(xl, yl, f"{nm}\\n{len(n):,} buildings", color=col, fontsize=9, weight="bold", ha="center")
eq = np.logspace(-2, 2, 100); ax.plot(eq, eq, color=GRID, lw=1, ls=(0, (3, 3))); ax.text(30, 22, "every building\\ngives the same", color=MUTED, fontsize=8)
ax.axvline(10, color=GRID, lw=.8); ax.text(10.5, 3, "largest 10%", color=MUTED, fontsize=8)
for c, col in [("res", RES_C), ("nres", NRES_C)]: ax.scatter([10], [t10[c] * 100], color=col, s=30, zorder=3); ax.text(11, t10[c] * 100, f"{t10[c]:.0%}", color=col, fontsize=9, va="center", weight="bold")
ax.set_xscale("log"); ax.set_xlim(.01, 100); ax.set_ylim(0, 100)
ax.set_xticks([.01, .1, 1, 10, 100], ["0.01%", "0.1%", "1%", "10%", "100%"]); ax.set_xlabel("share of buildings, largest first"); ax.set_ylabel("share of scored cells (%)")
ax.grid(axis="y", color=GRID, lw=.4); bare(ax)
save(fig, "06_cell_concentration")
""")

code("""
bins = [1, 2, 3, 5, 10, 20, 50, 100, 10 ** 6]; bl = ["1", "2", "3–4", "5–9", "10–19", "20–49", "50–99", "100+"]
mr, mn, mx = np.median(per_b.loc["res"]), np.median(per_b.loc["nres"]), int(per_b.loc["nres"].max())
fig = frame(10.5, 4.0, f"A typical residential building gives {mr:.0f} cells; a non-residential one gives {mn:.0f}, up to {mx:,}",
            "Scored cells per building, by the building's class (share of buildings in each bin)")
axs = fig.subplots(1, 2, sharey=True)
for ax, c, col, nm in [(axs[0], "res", RES_C, "Residential buildings"), (axs[1], "nres", NRES_C, "Non-residential buildings")]:
    h = np.histogram(per_b.loc[c], bins)[0] / len(per_b.loc[c]) * 100
    ax.bar(range(len(h)), h, width=.8, color=col)
    for i, v in enumerate(h):
        if v >= 1: ax.text(i, v + 1, f"{v:.0f}%", ha="center", fontsize=8.5, color=col)
    ax.set_xticks(range(len(h)), bl, fontsize=8.5); ax.set_title(nm, loc="left", color=col, weight="bold"); ax.set_xlabel("scored cells from the building"); bare(ax, y=False)
save(fig, "06b_cells_per_building")
""")

code("""
from scipy.spatial import cKDTree
rows = []
for reg in REG:
    s = sc[sc.region == reg]
    for c in ["res", "nres"]:
        q = s[s.tc == c]; xy = q[["utm_x", "utm_y"]].to_numpy(float); tr_ = cKDTree(xy)
        nn = np.array([len(v) - 1 for v in tr_.query_ball_point(xy, 30.0)])
        d, _ = tr_.query(xy, k=2)
        rows.append(dict(box=reg, cls=c, cells=len(q), mean_same_class_within_30m=nn.mean(), nearest_is_adjacent_pct=100 * (d[:, 1] <= 10.01).mean()))
clus = pd.DataFrame(rows).pivot(index="box", columns="cls"); clus.round(1)
""")

# ---------------------------------------------------------------- 5
md("""
## 5. Does correlation inflate the scores?

Same model as the canvas (week-18 XGBoost on the 64-d AlphaEarth embedding, same settings), same scored cells, four ways to
hold data out:

| split | what can leak |
|---|---|
| within box, random cells (80/20) | neighbouring cells of the same building land on both sides |
| within box, grouped by building | no shared building, but neighbours and the same street remain |
| within box, 500 m spatial blocks | little local leakage; same city |
| **leave one box out** (canvas) | nothing from the test city |

If correlated samples were inflating the reported score, the gap between the first rows and LORO would be large, and
reweighting each building to equal total weight would change LORO. The final row trains LORO with weight 1 / (cells from
that building), so each building counts once.
""")

code("""
import glob
from xgboost import XGBRegressor
from sklearn.model_selection import GroupShuffleSplit
A = [f"A{i:02d}" for i in range(64)]
def cls3(r, n): return np.where(r + n < SHARE_MAX, "empty", np.where(r >= n, "res", "nres"))
def cls2(r, n): return np.where(r + n == 0, "none", np.where(r >= n, "res", "nres"))
# embeddings: the same sources the week-18 run read (building_bbox_grid cells + aef_cells_extra), matched on UTM cell centre
parts = []
for reg in REG:
    crs = lab.crs[lab.region == reg].iloc[0]
    e = pd.read_parquet(ROOT / "datasets/building_bbox_grid/building_cells.parquet", columns=["crs", "utm_x", "utm_y"] + A, filters=[("crs", "==", crs)])
    e = pd.concat([e] + [pd.read_parquet(p) for p in glob.glob(str(ROOT / f"datasets/aef_cells_extra/{reg}/*.parquet"))], ignore_index=True)
    e = e.drop_duplicates(["utm_x", "utm_y"]); e[["utm_x", "utm_y"]] = e[["utm_x", "utm_y"]].round().astype(int)
    parts.append(sc[sc.region == reg].merge(e[["utm_x", "utm_y"] + A], on=["utm_x", "utm_y"], how="left"))
D = pd.concat(parts, ignore_index=True); assert D[A].notna().all().all() and len(D) == len(sc)
X, Y = D[A].to_numpy(np.float32), D[["tr", "tn"]].to_numpy(np.float32)
XGB = dict(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0,
           objective="reg:squarederror", multi_strategy="one_output_per_tree", tree_method="hist", device="cuda", random_state=SEED, n_jobs=8, verbosity=0)
def fitpred(tr, te, w=None): return np.clip(XGBRegressor(**XGB).fit(X[tr], Y[tr], sample_weight=w).predict(X[te]), 0, 1)
def metrics(idx, p):
    t = D.iloc[idx]; tc = t.tc.to_numpy()
    return dict(n=len(idx), right3=(cls3(p[:, 0], p[:, 1]) == tc).mean(), right2=(cls2(p[:, 0], p[:, 1]) == tc).mean(),
                mae=((np.abs(p[:, 0] - t.tr) + np.abs(p[:, 1] - t.tn)) / 2).mean())
print(f"scored cells with embeddings: {len(D):,}")
""")

code("""
res_rows = []
for reg in REG:
    ix = np.flatnonzero((D.region == reg).to_numpy()); rng = np.random.default_rng(SEED)
    splits = {"within box, random cells": None,
              "within box, grouped by building": D.bidx.to_numpy()[ix],
              "within box, 500 m blocks": (D.utm_x.to_numpy()[ix] // 500) * 100000 + D.utm_y.to_numpy()[ix] // 500}
    for nm, grp in splits.items():
        if grp is None:
            perm = rng.permutation(len(ix)); te_, tr_ = ix[perm[: len(ix) // 5]], ix[perm[len(ix) // 5:]]
        else:
            a, b_ = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED).split(ix, groups=grp)); tr_, te_ = ix[a], ix[b_]
        res_rows.append(dict(split=nm, box=reg, **metrics(te_, fitpred(tr_, te_))))
# leave one box out: the canvas predictions, and a reweighted rerun
cnt = D.groupby("bidx").bidx.transform("size").to_numpy()
for reg in REG:
    te_ = np.flatnonzero((D.region == reg).to_numpy()); tr_ = np.flatnonzero((D.region != reg).to_numpy())
    res_rows.append(dict(split="leave one box out (canvas)", box=reg, **metrics(te_, D[["pr", "pn"]].to_numpy()[te_])))
    w = 1.0 / cnt[tr_]; w = w / w.mean()
    res_rows.append(dict(split="leave one box out, each building weighted once", box=reg, **metrics(te_, fitpred(tr_, te_, w))))
R5 = pd.DataFrame(res_rows)
order = ["within box, random cells", "within box, grouped by building", "within box, 500 m blocks", "leave one box out (canvas)", "leave one box out, each building weighted once"]
pooled = R5.assign(r3=R5.right3 * R5.n, r2=R5.right2 * R5.n, m=R5.mae * R5.n).groupby("split")[["n", "r3", "r2", "m"]].sum()
summ5 = pd.DataFrame(dict(cells=pooled.n, right_with_empty=pooled.r3 / pooled.n, right_res_vs_nonres=pooled.r2 / pooled.n, mae=pooled.m / pooled.n)).loc[order]
display(summ5.round(4))
json.dump(dict(pooled=summ5.reset_index().rename(columns={"index": "split"}).to_dict(orient="records"),
               per_box=R5.to_dict(orient="records")), open(FIG / "split_comparison.json", "w"), indent=1, default=float)
display(R5.pivot(index="box", columns="split", values="right3")[order].round(3))
""")

code("""
v = summ5.right_with_empty * 100
g_bld, g_city = v.iloc[0] - v.iloc[1], v.iloc[2] - v.iloc[3]
LB5 = ["Within one box: random cells", "Within one box: no shared building", "Within one box: 500 m blocks",
       "Leave one box out (reported)", "Leave one box out, buildings weighted equally"]
fig = frame(10, 4.6, f"Holding out a whole city costs {g_city:.0f} points; sharing a building adds only {g_bld:.0f}",
            "Scored cells right (3-class rule) for the same XGBoost model under each way of holding data out, ten boxes pooled",
            foot="Within-box models train on 80% of one box; leave-one-box-out models train on the other nine boxes. " + SRC)
ax = fig.add_subplot(); cols = [GRID, GRID, GRID, ACC, ACC2]
ax.barh(range(len(v)), v, color=cols, height=.66); ax.set_yticks(range(len(v)), LB5); ax.invert_yaxis()
notes = ["", f"−{g_bld:.1f} vs random cells", f"−{v.iloc[1] - v.iloc[2]:.1f} vs no shared building", f"−{g_city:.1f} vs 500 m blocks", f"{v.iloc[4] - v.iloc[3]:+.1f} vs reported"]
for i, (x, nt) in enumerate(zip(v, notes)):
    ax.text(x + 1, i, f"{x:.1f}%", va="center", fontsize=9.5, weight="bold", color=ACC if i == 3 else INK)
    if nt: ax.text(104, i, nt, va="center", fontsize=8.5, color=MUTED, gid="deck_hide")   # the slide carries these in its stat stack
ax.set_xlim(0, 140); bare(ax, x=False)
save(fig, "07_split_comparison")
""")

# ---------------------------------------------------------------- 6
md("""
## 6. Classification vs regression metrics

The model predicts two numbers per cell (residential share, non-residential share), so it is a **regression**; every
classification metric comes from turning those two numbers into a class with the same rule as the truth.

- **Regression**: MAE of the residential and non-residential shares (mean of the two absolute errors), per cell
- **Classification, with empty**: class = empty if predicted share < 0.15, else the larger share; % right
- **Classification, res vs non-res only**: the larger predicted share; % right

Both products are scored on their own grid and only counts are compared (cells never pair up across grids).
""")

code("""
def report(df, name):
    s = df[df.bal]; p3 = cls3(s.pr.fillna(0).to_numpy(), s.pn.fillna(0).to_numpy()); p2 = cls2(s.pr.fillna(0).to_numpy(), s.pn.fillna(0).to_numpy()); tc = s.tc.to_numpy()
    mae = ((np.abs(s.pr.fillna(0) - s.tr) + np.abs(s.pn.fillna(0) - s.tn)) / 2)
    out = dict(product=name, cells=len(s), right_with_empty=(p3 == tc).mean(), right_res_vs_nonres=(p2 == tc).mean(), mae=mae.mean(),
               mae_res_cells=mae[tc == "res"].mean(), mae_nres_cells=mae[tc == "nres"].mean(), called_empty=(p3 == "empty").mean())
    cm = pd.crosstab(pd.Series(tc, name="truth"), pd.Series(p3, name="predicted"), normalize="index").reindex(columns=["res", "nres", "empty"]).fillna(0)
    return out, cm
o1, c1 = report(ae, "AlphaEarth (XGBoost, LORO)"); o2, c2 = report(gh, "GHSL (BUILT-S + NRES flag)")
display(pd.DataFrame([o1, o2]).set_index("product").round(4))
print("AlphaEarth, row-normalised confusion"); display(c1.round(3)); print("GHSL, row-normalised confusion"); display(c2.round(3))
""")

md("""
## Takeaways

**Ground-truth distribution**
- Mixed cells (both residential and non-residential share > 0) are **0.94%** of scored AlphaEarth cells (1.12% on the GHSL grid).
  They are cells that straddle a wall between two labelled buildings of different use; Overture has no mixed-use building label.
- The common kind of mixing is with **empty ground**: 65.6% of scored cells are only partly covered (building edges). Fully empty cells are never sampled (only 30 cells fall under the 0.15 empty rule).
- Mixed cells track density and tagging: New York 2.26%, Los Angeles 1.54%, Phoenix 0.06%. New York cells cross a building wall most often (28%), but neighbouring buildings usually share a use, and only 13% of New York footprints carry a usable use tag. With every footprint tagged, the estimate rises only to about 3.2%.

**Sampling and boundaries**
- Each box is a fixed lon/lat rectangle around a dense core (48–402 km²), not a city or metro boundary. A footprint is in a box when its centroid is.
- 1.76 M footprints → 574 k labelled → 444 k usable on both grids → 266 k kept by area 1:1 (56.6 km² per class) → 1.11 M cells in scope → 1.09 M scored (547 k per class).

**Count vs area balancing**
- Non-residential footprints are ~3.6× larger at the median (601 vs 168 m²). Balancing by polygon count would give non-residential **81–90%** of the cells in every box; balancing by area gives 50%.

**Correlated samples**
- Non-residential cells come from fewer buildings: 41 k buildings (median 6 cells, max 996) vs 215 k residential buildings (median 2). The effective number of independent buildings (Kish) is ~7.3 k non-residential vs ~50 k residential.
- Cells are spatially clustered: a scored non-residential cell has ~15 same-class scored cells within 30 m.

**Does it inflate the scores?**
- Within a box, a random cell split scores **89.9%**, a building-grouped split **86.7%**, 500 m spatial blocks **86.3%**: sharing a building is worth ~3 points, local neighbourhoods little more.
- Leave-one-box-out, as reported on the canvas, scores **78.4%**: the city shift costs a further ~8 points. The reported number already excludes the correlated-sample advantage.
- Weighting each building once in training changes LORO by −0.5 points (77.9%), so the implicit up-weighting of large buildings is not what drives the score.
- Caveat: the within-box models train on ~80% of one box, the LORO models on nine boxes, so the gap mixes city shift with training-set size.

**Metrics**
- AlphaEarth (LORO): 78.4% right with or without the empty class (it never calls a cell empty), MAE 0.277.
- GHSL: 76.1% with empty (it calls 8% of building cells empty), 80.5% residential vs non-residential, MAE 0.219.
""")

nb = nbf.v4.new_notebook(); nb.cells = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
OUT.write_text(nbf.writes(nb)); print("wrote", OUT)
