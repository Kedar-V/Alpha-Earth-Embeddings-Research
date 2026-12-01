#!/usr/bin/env python3
"""Static maps of the six ground-truth-flow steps, drawn exactly like the canvas (presentation/canvas/flow_template.html, draw()).

Input: presentation/canvas/data/flow_data.json (the data embedded in gt_flow.html). Output: presentation/figures/canvas_flow/step{1..6}.png
Colours are the canvas's dark-theme tokens; the map is the same NYC window (Greenwich Village / Chelsea), AlphaEarth grid for the tile steps.
  python presentation/make_canvas_flow_maps.py
"""
import base64, io, json
from pathlib import Path

from PIL import Image, ImageDraw

H = Path(__file__).resolve().parent
D = json.loads((H / "canvas/data/flow_data.json").read_text())
OUT = H / "figures/canvas_flow"; OUT.mkdir(parents=True, exist_ok=True)
M = D["meta"]; SIDE = max(M["width_m"], M["height_m"])
PX, SS = 1200, 2                                   # output pixels, supersampling factor
S = PX * SS / SIDE                                 # pixels per metre at supersampled size
RES, NRES, EMPTY, CUT, AE = (67, 182, 201), (217, 147, 74), (111, 123, 135), (111, 123, 135), (111, 156, 255)

def xy(ring): return [(x * S, y * S) for x, y in ring]

def base():
    esri = Image.open(io.BytesIO(base64.b64decode(D["img"]["esri"].split(",", 1)[1]))).convert("RGB")
    w, h = round(M["width_m"] * S), round(M["height_m"] * S)
    im = Image.new("RGB", (PX * SS, PX * SS), (11, 15, 19)); im.paste(esri.resize((w, h), Image.LANCZOS), (0, 0))
    return Image.blend(im, Image.new("RGB", im.size, (11, 15, 19)), .45).convert("RGBA")   # canvas: rgba(11,15,19,.45) over the imagery

def hatch_layer(size):
    lay = Image.new("RGBA", size, (0, 0, 0, 0)); d = ImageDraw.Draw(lay); step = 8 * SS * 1.6
    k = -size[1]
    while k < size[0]:
        d.line([(k, size[1]), (k + size[1], 0)], fill=(255, 255, 255, 190), width=int(1.2 * SS * 1.6)); k += step
    return lay
HATCH = None

def fill(im, ring, rgb=None, a=0.0, hatch=False):
    global HATCH
    mask = Image.new("L", im.size, 0); ImageDraw.Draw(mask).polygon(xy(ring), fill=255)
    if hatch:
        HATCH = HATCH or hatch_layer(im.size); im.paste(HATCH, (0, 0), Image.composite(HATCH.split()[3], Image.new("L", im.size, 0), mask))
    else:
        im.paste(Image.new("RGBA", im.size, rgb + (255,)), (0, 0), mask.point(lambda v: int(v * a)))

def outline(im, ring, rgba, width, dashed=False):
    d = ImageDraw.Draw(im); pts = xy(ring) + [xy(ring)[0]]
    if not dashed: d.line(pts, fill=rgba, width=max(1, int(width * SS * 1.6)), joint="curve"); return
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):          # 3 px dash, 3 px gap (canvas setLineDash([3, 3]))
        L = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** .5; n = max(1, int(L / (6 * SS * 1.6)))
        for i in range(n):
            t0, t1 = i / n, (i + .5) / n
            d.line([(x0 + (x1 - x0) * t0, y0 + (y1 - y0) * t0), (x0 + (x1 - x0) * t1, y0 + (y1 - y0) * t1)], fill=rgba, width=max(1, int(width * SS * 1.6)))

def draw(step):
    im = base(); tile_step = step in ("tiles", "tbal", "right")
    for b in D["buildings"]:
        lab = b["s"] in ("res", "nres"); col = RES if b["s"] == "res" else NRES
        for r in b["rings"]:
            if not tile_step:
                if step == "label": fill(im, r, col, .62) if lab else fill(im, r, hatch=True)
                elif step == "filter" and lab: fill(im, r, col, .62) if b.get("ok") else fill(im, r, CUT, .85)
                elif step == "area" and lab:
                    if not b.get("ok"): fill(im, r, CUT, .85)
                    elif b.get("kept"): fill(im, r, col, .62)
                    else: fill(im, r, hatch=True)
            a = (.9 if b.get("kept") else .28) if tile_step else (.85 if lab else .55)
            outline(im, r, (255, 255, 255, int(255 * a)), 1.3 if tile_step and b.get("kept") else 1, dashed=(not lab and not tile_step))
    if tile_step:
        for t in D["ae"]:
            r = t["ring"]
            if not t["scope"]: fill(im, r, hatch=True); outline(im, r, (255, 255, 255, 90), .6); continue
            if step == "tiles": fill(im, r, RES if t["tc"] == "res" else NRES if t["tc"] == "nres" else EMPTY, .8)
            elif not t["bal"]: fill(im, r, (255, 255, 255), .08)
            elif step == "tbal": fill(im, r, RES if t["tc"] == "res" else NRES, .85)
            elif t["ok"]: fill(im, r, AE, .85)
            else: fill(im, r, hatch=True)
            outline(im, r, (11, 15, 19, 140), .6)
    im = im.convert("RGB").resize((PX, PX), Image.LANCZOS)
    # 50 m scale bar, bottom-left, as on the canvas
    d = ImageDraw.Draw(im); L = 50 / SIDE * PX; x0, y0 = 22, PX - 26
    d.rectangle([x0 - 10, y0 - 34, x0 + L + 10, y0 + 12], fill=(11, 15, 19)); d.rectangle([x0, y0, x0 + L, y0 + 5], fill=(255, 255, 255))
    d.text((x0, y0 - 26), "50 m", fill=(255, 255, 255), font_size=20)
    return im

for i, st in enumerate(["label", "filter", "area", "tiles", "tbal", "right"], 1):
    p = OUT / f"step{i}_{st}.png"; draw(st).save(p, optimize=True); print("wrote", p)
