#!/usr/bin/env python3
"""
Build the tight 15-slide deck (+ 1 GHSL deep-dive appendix) matching Kyle's spine.
Preserves the existing presentation/alphaearth_kyle_deck.pptx untouched and writes
presentation/alphaearth_kyle_15slide.pptx.

Theme & visual language match presentation/build_deck_kyle.js:
  - 16:9 widescreen (13.333 x 7.5 in)
  - Light grey canvas (#EEEEEE), white rounded cards (#FFFFFF, #DDD6C8 hairline border)
  - Deep navy ink (#0B2238), teal accent (#2B9DB0), warm amber (#C27A2C), slate (#4B5A6E)
  - Arial typography throughout

All numbers are loaded directly from presentation/deck_kyle_data.json and
outputs/week18_smod_mix/smod_mix.json.
"""

import json
import os
from pathlib import Path
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
PRES_DIR = ROOT / "presentation"
DATA_PATH = PRES_DIR / "deck_kyle_data.json"
SMOD_PATH = ROOT / "outputs" / "week18_smod_mix" / "smod_mix.json"
EX_PATH = PRES_DIR / "figures" / "inputs" / "inputs_examples.json"
OUT_PATH = PRES_DIR / "alphaearth_kyle_15slide.pptx"

FIG_DIRS = [
    PRES_DIR / "figures" / "deck",
    PRES_DIR / "figures" / "gt_flow_shots",
    ROOT / "notebooks" / "figures" / "week20_kyle" / "deck",
    ROOT / "notebooks" / "figures" / "week20_kyle",
    PRES_DIR / "figures" / "canvas_flow",
    PRES_DIR / "figures" / "inputs",
    ROOT / "outputs" / "presentation_figs",
]

with open(DATA_PATH, "r", encoding="utf-8") as f:
    D = json.load(f)
with open(SMOD_PATH, "r", encoding="utf-8") as f:
    SM = json.load(f)
with open(EX_PATH, "r", encoding="utf-8") as f:
    EX = json.load(f)

# ---------- Palette (identical to build_deck_kyle.js) ----------
C_NAVY = RGBColor(0x0B, 0x22, 0x38)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_SLATE = RGBColor(0x4B, 0x5A, 0x6E)
C_BG = RGBColor(0xEE, 0xEE, 0xEE)
C_TEAL = RGBColor(0x2B, 0x9D, 0xB0)
C_BLUE = RGBColor(0x00, 0x57, 0xA0)
C_SOFT_TEAL = RGBColor(0xCF, 0xE5, 0xE8)
C_AMBER = RGBColor(0xC2, 0x7A, 0x2C)
C_SOFT_AMBER = RGBColor(0xF8, 0xEC, 0xDD)
C_GREY = RGBColor(0x6B, 0x72, 0x80)
C_BORDER = RGBColor(0xDD, 0xD6, 0xC8)
C_RULE = RGBColor(0xE2, 0xE2, 0xE2)
C_FOLD_TRAIN = RGBColor(0xC9, 0xD0, 0xD7)

FONT = "Arial"

# ---------- Unified layout grid (consistent across all content slides 2–20) ----------
SLIDE_W = 13.333
SLIDE_H = 7.500
MX = 0.65                       # Symmetric left & right outer margin
CW = SLIDE_W - 2 * MX           # 12.033 in total content width
GAP = 0.26                      # Standard gutter between cards
CY = 1.50                       # Content top Y (consistent on Slides 2–20)
CH = 5.06                       # Content total height (ends at y = 6.56; 0.94 in bottom margin)

# ---------- Format helpers ----------
def fmt(n):
    return f"{int(round(n)):,}"

def pct(v, d=1):
    return f"{100.0 * v:.{d}f}%"

def fmt_m(n):
    s = f"{n / 1e6:.2f}"
    if s.endswith("0"):
        s = s[:-1]
    return f"{s} M"

def fmt_k(n):
    return f"{int(round(n / 1000.0))} k"

def find_fig(filename):
    for d in FIG_DIRS:
        p = d / filename
        if p.exists():
            return p
    raise FileNotFoundError(f"Figure not found: {filename}")

# ---------- Presentation setup ----------
prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]

def set_bg(slide, color=C_BG):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color

def set_notes(slide, text):
    notes = slide.notes_slide
    tf = notes.notes_text_frame
    tf.text = text

def add_slide_num(slide, num_str):
    tb = _clean_textbox(slide.shapes.add_textbox(Inches(MX + CW - 0.65), Inches(7.00), Inches(0.65), Inches(0.24)))
    tf = tb.text_frame
    tf.word_wrap = False
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.RIGHT
    r = p.add_run()
    r.text = str(num_str)
    r.font.name = FONT
    r.font.size = Pt(10)
    r.font.color.rgb = C_SLATE

def new_slide(title_text=None, kicker=None, page_num=None, title_size=24.5):
    slide = prs.slides.add_slide(BLANK)
    set_bg(slide, C_BG)
    if title_text is not None:
        if kicker:
            kb = _clean_textbox(slide.shapes.add_textbox(Inches(MX), Inches(0.30), Inches(CW), Inches(0.22)))
            ktf = kb.text_frame
            ktf.margin_left = ktf.margin_right = ktf.margin_top = ktf.margin_bottom = 0
            kp = ktf.paragraphs[0]
            kr = kp.add_run()
            kr.text = kicker.upper()
            kr.font.name = FONT
            kr.font.size = Pt(10)
            kr.font.bold = True
            kr.font.color.rgb = C_TEAL
        y_t = 0.58 if kicker else 0.48
        tb = _clean_textbox(slide.shapes.add_textbox(Inches(MX), Inches(y_t), Inches(CW), Inches(0.60)))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.TOP
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        p = tf.paragraphs[0]
        r = p.add_run()
        r.text = title_text
        r.font.name = FONT
        r.font.size = Pt(title_size)
        r.font.bold = True
        r.font.color.rgb = C_NAVY
    if page_num is not None:
        add_slide_num(slide, page_num)
    return slide

def _clean_decor_shape(shp):
    """Strip python-pptx's default <p:style> and empty <p:txBody> so web/IDE
    viewers don't inflate thin bars/dividers or apply theme drop shadows."""
    el = shp._element
    for tag in ("p:style", "p:txBody"):
        child = el.find(qn(tag))
        if child is not None:
            el.remove(child)
    return shp

def _clean_textbox(tb):
    """Remove <a:spAutoFit/> so text boxes keep exact fixed bounds across viewers."""
    bodyPr = tb.text_frame._txBody.find(qn("a:bodyPr"))
    if bodyPr is not None:
        auto = bodyPr.find(qn("a:spAutoFit"))
        if auto is not None:
            bodyPr.remove(auto)
    return tb

def add_card(slide, x, y, w, h, fill=C_WHITE, border=C_BORDER, radius=0.025):
    shp = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h)
    )
    shp.adjustments[0] = radius
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if border is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = border
        shp.line.width = Pt(0.75)
    shp.shadow.inherit = False
    return _clean_decor_shape(shp)

def add_rect(slide, x, y, w, h, fill, border=None):
    shp = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h)
    )
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if border is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = border
        shp.line.width = Pt(0.5)
    shp.shadow.inherit = False
    return _clean_decor_shape(shp)

def add_oval(slide, x, y, w, h, fill):
    shp = slide.shapes.add_shape(
        MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(w), Inches(h)
    )
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    shp.line.fill.background()
    shp.shadow.inherit = False
    return _clean_decor_shape(shp)

def add_line(slide, x, y, w, color=C_RULE, width_pt=0.75):
    conn = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT, Inches(x), Inches(y), Inches(x + w), Inches(y)
    )
    conn.line.color.rgb = color
    conn.line.width = Pt(width_pt)
    conn.shadow.inherit = False
    return _clean_decor_shape(conn)

def add_text(slide, x, y, w, h, text, size=14, bold=False, italic=False,
             color=C_NAVY, align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    _clean_textbox(tb)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = FONT
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.italic = italic
    r.font.color.rgb = color
    return tb

def add_runs(slide, x, y, w, h, runs, valign=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.LEFT):
    """runs: list of (text, size, bold, italic, color)"""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    _clean_textbox(tb)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = align
    for txt, sz, bld, itl, col in runs:
        r = p.add_run()
        r.text = txt
        r.font.name = FONT
        r.font.size = Pt(sz)
        r.font.bold = bld
        r.font.italic = itl
        r.font.color.rgb = col
    return tb

def add_bullets(slide, x, y, w, h, items, size=13.5, color=C_NAVY, space_after=8):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    _clean_textbox(tb)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        # Clean middle-dot bullet via run so it renders identically everywhere
        rb = p.add_run()
        rb.text = "•  "
        rb.font.name = FONT
        rb.font.size = Pt(size)
        rb.font.bold = True
        rb.font.color.rgb = C_TEAL
        if isinstance(item, tuple):
            lead, rest = item
            r1 = p.add_run()
            r1.text = lead
            r1.font.name = FONT
            r1.font.size = Pt(size)
            r1.font.bold = True
            r1.font.color.rgb = color
            r2 = p.add_run()
            r2.text = rest
            r2.font.name = FONT
            r2.font.size = Pt(size)
            r2.font.color.rgb = C_SLATE
        else:
            r1 = p.add_run()
            r1.text = item
            r1.font.name = FONT
            r1.font.size = Pt(size)
            r1.font.color.rgb = color
    return tb

def add_banner(slide, label, text, y=6.30, h=0.60):
    # Bottom navy bars removed across all slides per user request.
    return

def add_stat_stack(slide, x, y, w, h, items):
    add_card(slide, x, y, w, h)
    pad_y = 0.16
    usable_h = h - 2 * pad_y
    row_h = usable_h / len(items)
    for i, (big, label) in enumerate(items):
        ry = y + pad_y + i * row_h
        if i > 0:
            add_line(slide, x + 0.28, ry, w - 0.56, color=C_RULE, width_pt=0.75)
        tb = _clean_textbox(slide.shapes.add_textbox(
            Inches(x + 0.28), Inches(ry + 0.10),
            Inches(w - 0.56), Inches(row_h - 0.20)
        ))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        p1 = tf.paragraphs[0]
        p1.space_after = Pt(4)
        r1 = p1.add_run()
        r1.text = big
        r1.font.name = FONT
        r1.font.size = Pt(21)
        r1.font.bold = True
        r1.font.color.rgb = C_TEAL if i == 0 else C_NAVY
        p2 = tf.add_paragraph()
        r2 = p2.add_run()
        r2.text = label
        r2.font.name = FONT
        r2.font.size = Pt(12)
        r2.font.color.rgb = C_SLATE

def add_image_card(slide, filename, x, y, w, h, caption=None, header=None, header_color=C_NAVY, cap_pad=0.48,
                   autocrop=False, pad_x=0.24):
    add_card(slide, x, y, w, h)
    top_pad = 0.60 if header else (0.10 if autocrop else 0.22)
    bot_pad = cap_pad if caption else (0.10 if autocrop else 0.22)
    if header:
        add_text(slide, x + 0.24, y + 0.18, w - 0.48, 0.34, header,
                 size=13.5, bold=True, color=header_color)
    fig_path = find_fig(filename)
    with Image.open(fig_path) as im:
        iw_px, ih_px = im.size
        crop = (0.0, 0.0, 0.0, 0.0)
        if autocrop:
            from PIL import ImageChops
            rgb = im.convert("RGB")
            diff = ImageChops.difference(rgb, Image.new("RGB", rgb.size, (255, 255, 255)))
            diff = diff.convert("L").point(lambda v: 255 if v > 12 else 0)
            bb = diff.getbbox()
            if bb:
                m = 0.012
                l = max(0.0, bb[0] / iw_px - m); r = max(0.0, 1 - bb[2] / iw_px - m)
                t = max(0.0, bb[1] / ih_px - m * 1.5); b = max(0.0, 1 - bb[3] / ih_px - m * 1.5)
                crop = (l, t, r, b)
                iw_px = iw_px * (1 - l - r)
                ih_px = ih_px * (1 - t - b)
    ar = iw_px / ih_px
    box_w = w - 2 * pad_x
    box_h = h - top_pad - bot_pad
    iw = box_w
    ih = iw / ar
    if ih > box_h:
        ih = box_h
        iw = ih * ar
    ix = x + pad_x + (box_w - iw) / 2.0
    iy = y + top_pad + (box_h - ih) / 2.0
    pic = slide.shapes.add_picture(str(fig_path), Inches(ix), Inches(iy), width=Inches(iw), height=Inches(ih))
    pic.crop_left, pic.crop_top, pic.crop_right, pic.crop_bottom = crop
    if caption:
        add_text(slide, x + 0.24, y + h - bot_pad + 0.06, w - 0.48, bot_pad - 0.14, caption,
                 size=11, italic=True, color=C_SLATE, valign=MSO_ANCHOR.MIDDLE)

def set_cell_borders(cell, color_hex="E2E2E2", sz="6"):
    tcPr = cell._tc.get_or_add_tcPr()
    for edge in ("lnL", "lnR", "lnT", "lnB"):
        ln = OxmlElement(f"a:{edge}")
        ln.set("w", str(int(sz) * 1270))
        ln.set("cap", "flat")
        ln.set("cmpd", "sng")
        ln.set("algn", "ctr")
        solidFill = OxmlElement("a:solidFill")
        srgbClr = OxmlElement("a:srgbClr")
        srgbClr.set("val", color_hex)
        solidFill.append(srgbClr)
        ln.append(solidFill)
        tcPr.append(ln)

def add_arrow_badge(slide, x, y, size=0.24, font_size=14):
    add_text(slide, x, y, size, size, "→", size=font_size, bold=True, color=C_TEAL,
             align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)


# ==============================================================================
# SLIDE 1 — TITLE
# ==============================================================================
def build_s01_title():
    s = new_slide()
    x0 = 0.90
    add_text(s, x0, 1.24, 11.4, 1.40, "AlphaEarth", size=82, bold=True, color=C_NAVY, valign=MSO_ANCHOR.TOP)
    add_text(s, x0, 2.82, 11.4, 0.85, "Building use from embeddings", size=40, bold=True, color=C_TEAL, valign=MSO_ANCHOR.TOP)
    add_text(
        s, x0, 4.02, 10.6, 0.72,
        "Residential vs non-residential at 10 m: ground truth, experimental design, and metrics",
        size=19, color=C_SLATE, valign=MSO_ANCHOR.TOP
    )
    add_line(s, x0, 5.10, 1.10, color=C_TEAL, width_pt=2.5)
    add_text(s, x0, 5.42, 10.0, 0.34, "AlphaEarth Embeddings Research", size=14, bold=True, color=C_NAVY)
    add_text(s, x0, 5.78, 10.0, 0.28, "November 2026", size=12, color=C_SLATE)
    set_notes(
        s,
        "This deck covers the problem and GHSL baseline, data and ground truth, cell definitions and area balancing, "
        "leave-one-city-out folds, input features, held-out classification and regression scores, and a summary of observations."
    )


# ==============================================================================
# SLIDE 2 — AGENDA
# ==============================================================================
def build_s02_agenda():
    s = new_slide("Five sections: problem to summary", kicker="Agenda", page_num=2)
    parts = [
        ("01", "The problem", "What we map at 10 m, building use vs built-up density, and the GHSL baseline"),
        ("02", "Data & ground truth", "Sources, 10 city boxes, sampling pipeline, cell shares, and area balance"),
        ("03", "Experimental design", "Share regression to class call, leave-one-city-out folds, and 464 vs 448 inputs"),
        ("04", "Metrics", "Held-out classification (macro F1) and regression (MAE) across US, India, and Africa"),
        ("05", "Summary", "GHSL limits, AlphaEarth on buildings, cross-city generalisation"),
    ]
    card_h, vgap = 0.84, 0.215
    for i, (num, head, desc) in enumerate(parts):
        y = CY + i * (card_h + vgap)
        add_card(s, MX, y, CW, card_h, radius=0.06)
        add_text(s, MX + 0.32, y, 0.72, card_h, num, size=22, bold=True, color=C_TEAL, valign=MSO_ANCHOR.MIDDLE)
        add_text(s, MX + 1.18, y, 3.05, card_h, head, size=17.5, bold=True, color=C_NAVY, valign=MSO_ANCHOR.MIDDLE)
        add_text(s, MX + 4.38, y, CW - 4.70, card_h, desc, size=13.5, color=C_SLATE, valign=MSO_ANCHOR.MIDDLE)
    set_notes(
        s,
        "Five sections: problem, data and ground truth, experimental design, held-out classification and "
        "regression metrics across US, India, and Africa, and a summary of results."
    )


# ==============================================================================
# SLIDE 3 — PROBLEM(S)
# ==============================================================================
def build_s03_problem():
    s = new_slide("Mapping residential vs non-residential building use at 10 m", kicker="01 · Problem", page_num=3)
    cols = [
        (
            "WHAT WE MAP",
            "Residential vs non-res\nbuilding use at 10 m",
            C_TEAL,
            [
                "Predict residential and non-residential area shares per 10 m cell, then derive the class call.",
                "Inputs come from 64-d AlphaEarth satellite embeddings on 10 m grids.",
                "Evaluation is run on cities held out from training.",
            ],
        ),
        (
            "CONTEXT",
            "Built-up density vs\nbuilding use",
            C_NAVY,
            [
                "Energy, emissions, heat, and exposure models distinguish residential from commercial and industrial buildings.",
                "OpenStreetMap use tags cover under 15% of footprints in half our US boxes and less in most countries.",
                "A 10 m grid resolves individual urban blocks and building edges.",
            ],
        ),
        (
            "REFERENCE BASELINE",
            "GHSL (2018) baseline\non the same rule",
            C_AMBER,
            [
                "GHSL (GHS-BUILT-S + NRES 2018) maps built-up and non-residential shares globally at 10 m with no training.",
                "AlphaEarth and GHSL are scored on held-out cities using the same share-to-class rule.",
                "We report both building cells alone and building plus empty ground.",
            ],
        ),
    ]
    cw = (CW - 2 * GAP) / 3.0
    for i, (tag, head, accent, bullets) in enumerate(cols):
        x = MX + i * (cw + GAP)
        add_card(s, x, CY, cw, CH)
        add_line(s, x + 0.26, CY + 0.22, cw - 0.52, color=accent, width_pt=2.0)
        add_text(s, x + 0.28, CY + 0.38, cw - 0.56, 0.24, tag, size=10.5, bold=True, color=accent)
        add_text(s, x + 0.28, CY + 0.70, cw - 0.56, 0.68, head, size=17.5, bold=True, color=C_NAVY)
        add_line(s, x + 0.28, CY + 1.50, cw - 0.56, color=C_RULE, width_pt=0.75)
        add_bullets(s, x + 0.28, CY + 1.72, cw - 0.56, CH - 1.94, bullets, size=13, space_after=15)
    set_notes(
        s,
        "We evaluate residential vs non-residential building-use mapping at 10 m from AlphaEarth embeddings. "
        "Exposure and emissions models separate residential from non-residential stock, while OSM use tags are sparse. "
        "GHSL serves as the zero-training global reference on the same share-to-class rule."
    )


# ==============================================================================
# SLIDE 4 — DATA SOURCES
# ==============================================================================
def build_s04_sources():
    s = new_slide("Three sources: features, labels, and a baseline", kicker="02 · Data & ground truth", page_num=4)
    cards = [
        (
            "INPUT FEATURES", "AlphaEarth",
            "Google DeepMind · Embedding V1 (2024)",
            C_TEAL,
            [
                "64 numbers per 10 m cell, learned from multi-sensor satellite imagery.",
                "Read on its native 10 m UTM grid inside each study box.",
                "Tested alone (64-d), with 50/100/200 m neighbourhood rings (448-d), or with Sentinel-2 and shape cues.",
            ],
        ),
        (
            "GROUND TRUTH", "Overture Maps",
            f"Overture Maps · release {D['release']}",
            C_NAVY,
            [
                "Building footprints with use tags, mostly from OpenStreetMap.",
                f"Tags map to residential or non-residential across 31 base classes + {D['n_extra_res'] + D['n_extra_nres']} added rules.",
                "Untagged or ambiguous footprints (garage, shed, parking, …) are marked unknown.",
            ],
        ),
        (
            "BASELINE", "GHSL",
            "EU JRC · GHS-BUILT-S 2018 (10 m)",
            C_AMBER,
            [
                "Global built-up surface share per 10 m cell, paired with its non-residential flag.",
                "Splits built-up share into residential and non-residential shares via the same class rule.",
                "Read on its native 10 m Mollweide grid with no training.",
            ],
        ),
    ]
    cw = (CW - 2 * GAP) / 3.0
    for i, (role, name, by, accent, bullets) in enumerate(cards):
        x = MX + i * (cw + GAP)
        add_card(s, x, CY, cw, CH)
        add_line(s, x + 0.26, CY + 0.22, cw - 0.52, color=accent, width_pt=2.0)
        add_text(s, x + 0.28, CY + 0.38, cw - 0.56, 0.24, role, size=10.5, bold=True, color=accent)
        add_text(s, x + 0.28, CY + 0.70, cw - 0.56, 0.42, name, size=21, bold=True, color=C_NAVY)
        add_text(s, x + 0.28, CY + 1.14, cw - 0.56, 0.28, by, size=11.5, color=C_SLATE)
        add_line(s, x + 0.28, CY + 1.54, cw - 0.56, color=C_RULE, width_pt=0.75)
        add_bullets(s, x + 0.28, CY + 1.76, cw - 0.56, CH - 1.98, bullets, size=13, space_after=15)
    add_text(s, MX, CY + CH + 0.14, CW, 0.26, "GHSL = 2018 · AlphaEarth = 2024 · Overture ground truth = 2026",
             size=11.5, color=C_SLATE)
    set_notes(
        s,
        f"Three sources. AlphaEarth gives 64-d 10 m embeddings on its native UTM grid. Overture {D['release']} "
        f"gives building footprints and OSM use tags; ambiguous tags ({', '.join(D['ambiguous'][:5])}) and untagged footprints "
        "are excluded rather than guessed. GHSL GHS-BUILT-S 2018 is the zero-training global baseline on its native Mollweide grid."
    )


# ==============================================================================
# SLIDE 5 — CITIES & BOUNDARIES
# ==============================================================================
def build_s05_boxes():
    s = new_slide("Ten fixed boxes around dense cores, not city limits", kicker="02 · Cities & boundaries", page_num=5)
    left_w = 8.42
    right_w = CW - left_w - GAP
    add_card(s, MX, CY, left_w, CH)
    boxes = D["boxes"]
    n_rows = len(boxes) + 1
    tbl_shape = s.shapes.add_table(n_rows, 6, Inches(MX + 0.22), Inches(CY + 0.22), Inches(left_w - 0.44), Inches(CH - 0.44))
    tbl = tbl_shape.table
    col_widths = [1.30, 2.72, 0.80, 0.98, 0.84, 1.34]
    for ci, cw in enumerate(col_widths):
        tbl.columns[ci].width = Inches(cw)

    headers = ["City", "Box (lon, lat)", "Area", "Footprints", "Tagged", "Scored cells"]
    for ci, h in enumerate(headers):
        cell = tbl.cell(0, ci)
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.10)
        cell.margin_right = Inches(0.10)
        cell.margin_top = Inches(0.05)
        cell.margin_bottom = Inches(0.05)
        set_cell_borders(cell, "0B2238", "4")
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if ci < 2 else PP_ALIGN.RIGHT
        r = p.add_run()
        r.text = h
        r.font.name = FONT
        r.font.size = Pt(11)
        r.font.bold = True
        r.font.color.rgb = C_WHITE

    for ri, b in enumerate(boxes, start=1):
        vals = [
            b["name"],
            f"{b['bbox'][0]:.2f} to {b['bbox'][2]:.2f}, {b['bbox'][1]:.2f} to {b['bbox'][3]:.2f}",
            f"{b['area_km2']} km²",
            fmt(b["footprints"]),
            f"{round(b['tagged_pct'])}%",
            fmt(b["scored_cells"]),
        ]
        row_bg = C_WHITE if ri % 2 == 1 else RGBColor(0xF7, 0xF8, 0xF9)
        for ci, val in enumerate(vals):
            cell = tbl.cell(ri, ci)
            cell.fill.solid()
            cell.fill.fore_color.rgb = row_bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.10)
            cell.margin_right = Inches(0.10)
            cell.margin_top = Inches(0.04)
            cell.margin_bottom = Inches(0.04)
            set_cell_borders(cell, "E2E2E2", "4")
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if ci < 2 else PP_ALIGN.RIGHT
            r = p.add_run()
            r.text = val
            r.font.name = FONT
            r.font.size = Pt(10.5)
            if ci == 0:
                r.font.bold = True
                r.font.color.rgb = C_NAVY
            elif ci == 4 and b["tagged_pct"] < 15:
                r.font.bold = True
                r.font.color.rgb = C_AMBER
            elif ci == 1:
                r.font.color.rgb = C_SLATE
            else:
                r.font.color.rgb = C_NAVY

    areas = [b["area_km2"] for b in boxes]
    tags = [b["tagged_pct"] for b in boxes]
    sc_res = next(r for r in SM["pooled"] if r["stage"] == "scored" and r["cls"] == "res")
    sc_nres = next(r for r in SM["pooled"] if r["stage"] == "scored" and r["cls"] == "nres")

    add_stat_stack(s, MX + left_w + GAP, CY, right_w, CH, [
        (f"{min(areas)}–{max(areas)} km²", "fixed lon/lat box around each city's dense core (neither city proper nor metro)"),
        (f"{pct(sc_res['urban centre'], 1)} · {pct(sc_nres['urban centre'], 1)}", "res · non-res cells in GHS-SMOD urban centres (matched, not rural/suburban)"),
        (f"{round(min(tags))}–{round(max(tags))}%", "footprints with a usable use tag; amber marks boxes under 15%"),
    ])
    set_notes(
        s,
        f"Each study area is a fixed lon/lat rectangle ({min(areas)}–{max(areas)} km²) around the dense urban core. "
        "A footprint belongs to a box if its centroid lies inside. Checked against GHS-SMOD, "
        f"{pct(sc_res['urban centre'])} of residential and {pct(sc_nres['urban centre'])} of non-residential scored cells "
        "sit in urban centres, so classes are matched on urbanisation."
    )


# ==============================================================================
# SLIDE 6 — SAMPLING END-TO-END (BOTH ALPHAEARTH & GHSL GRIDS)
# ==============================================================================
def build_s06_sampling():
    F = D["funnel"]
    s = new_slide(
        f"Sampling end to end: {fmt_m(F['footprints'])} footprints to {fmt_m(F['cells_scored'])} AE · {fmt_m(F['ghsl_cells_scored'])} GHSL cells",
        kicker="02 · Sampling pipeline", page_num=6, title_size=22.5
    )
    stages = [
        ("1", "Label", f"{fmt(F['labelled'])} tagged",
         f"From {fmt_m(F['footprints'])} footprints; {fmt(F['labelled_res'])} res, {fmt(F['labelled_nres'])} nres",
         [("Overture footprints (NYC 400 m)", C_NAVY, "gt_step1_map.png")]),
        ("2", "Filter & area 1:1", f"{fmt(F['kept'])} kept",
         f"{fmt(F['usable'])} scorable; shuffled (seed {D['seed']}) to {F['kept_area_km2_each']} km² each",
         [("Area-balanced (hatched = cut)", C_NAVY, "gt_step3_map.png")]),
        ("3", "Overlay 10 m grids", f"{fmt_m(F['cells_in_scope'])} AE · {fmt_m(F['ghsl_cells_in_scope'])} GHSL",
         f"Centre in kept footprint; drop unknown-touching ({fmt_k(F['cells_unknown'])} AE, 54 k GHSL)",
         [
             ("AlphaEarth (10 m UTM)", C_TEAL, "gt_step4_map_wide.png"),
             ("GHSL (10 m Mollweide)", C_AMBER, "gt_step4_ghsl_map_wide.png"),
         ]),
        ("4", "Balance cells 1:1", f"{fmt_m(F['cells_scored'])} AE · {fmt_m(F['ghsl_cells_scored'])} GHSL",
         "Balanced 1:1 per box (seed 42); cells are never paired across grids",
         [
             ("AlphaEarth 1:1 (547 k / class)", C_TEAL, "gt_step5_map_wide.png"),
             ("GHSL 1:1 (538 k / class)", C_AMBER, "gt_step5_ghsl_map_wide.png"),
         ]),
    ]
    gap = 0.30
    cw = (CW - 3 * gap) / 4.0
    for i, (num, head, count, desc, panels) in enumerate(stages):
        x = MX + i * (cw + gap)
        add_card(s, x, CY, cw, CH)
        add_oval(s, x + 0.16, CY + 0.16, 0.30, 0.30, C_NAVY)
        add_text(s, x + 0.16, CY + 0.16, 0.30, 0.30, num, size=12, bold=True, color=C_WHITE,
                 align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        add_text(s, x + 0.54, CY + 0.16, cw - 0.68, 0.30, head, size=12.8, bold=True, color=C_NAVY,
                 valign=MSO_ANCHOR.MIDDLE)
        add_text(s, x + 0.18, CY + 0.54, cw - 0.36, 0.26, count, size=12.5 if i >= 2 else 14, bold=True, color=C_TEAL)
        add_text(s, x + 0.18, CY + 0.82, cw - 0.36, 0.48, desc, size=9.6, color=C_SLATE)
        add_line(s, x + 0.18, CY + 1.38, cw - 0.36, color=C_RULE, width_pt=0.75)

        if len(panels) == 1:
            lbl, lcol, img_file = panels[0]
            map_sz = 2.34
            mx_img = x + (cw - map_sz) / 2.0
            add_text(s, mx_img, CY + 1.48, map_sz, 0.22, lbl, size=9.5, bold=True, color=lcol)
            s.shapes.add_picture(
                str(find_fig(img_file)), Inches(mx_img), Inches(CY + 1.78),
                width=Inches(map_sz), height=Inches(map_sz)
            )
            add_text(
                s, mx_img, CY + 4.26, map_sz, 0.60,
                "Teal = residential\nAmber = non-residential\nHatched = unknown (1) or cut (2)",
                size=9.4, color=C_SLATE
            )
        else:
            # True aspect ratio of *_map_wide.png is 1486/940 = 1.581
            mh = 1.28
            mw = mh * (1486.0 / 940.0)  # 2.023 in -> generous horizontal & vertical padding
            mx_img = x + (cw - mw) / 2.0
            for pj, (lbl, lcol, img_file) in enumerate(panels):
                py = CY + 1.48 + pj * 1.76
                add_text(s, mx_img, py, mw + 0.16, 0.22, lbl, size=9.5, bold=True, color=lcol)
                s.shapes.add_picture(
                    str(find_fig(img_file)), Inches(mx_img), Inches(py + 0.30),
                    width=Inches(mw), height=Inches(mh)
                )

        if i < 3:
            add_arrow_badge(s, x + cw + (gap - 0.24) / 2.0, CY + CH / 2.0 - 0.12, size=0.24, font_size=14)

    set_notes(
        s,
        f"The sampling flow on a 400 m New York window, with counts across all ten US boxes, showing both the AlphaEarth "
        f"10 m UTM grid and the GHSL 10 m Mollweide grid side by side. Start from {fmt(F['footprints'])} footprints and keep "
        f"{fmt(F['labelled'])} with clear use tags. Keep {fmt(F['usable'])} scorable footprints and area-balance 1:1 per box to "
        f"{fmt(F['kept'])} buildings ({F['kept_area_km2_each']} km² per class). Overlay each product's native 10 m grid and drop "
        f"unknown-touching cells ({fmt(F['cells_unknown'])} AE, 54,013 GHSL) to leave {fmt(F['cells_in_scope'])} AE and "
        f"{fmt(F['ghsl_cells_in_scope'])} GHSL cells in scope. Balance 1:1 per box and grid for {fmt(F['cells_scored'])} AE and "
        f"{fmt(F['ghsl_cells_scored'])} GHSL scored cells. Cells are never paired across grids."
    )


# ==============================================================================
# SLIDE 7 — WHAT A CELL IS (10 m FRACTIONAL AREA SHARES)
# ==============================================================================
def build_s07_what_is_cell():
    P = D["composition"]
    cut = int(round(D["share_max"] * 100))
    s = new_slide(
        "What a cell is: 10 m fractional area shares",
        kicker="02 · What a cell is", page_num=7
    )
    left_w = 5.28
    right_w = CW - left_w - GAP

    # Left card: unified top accent bar + kicker + title + bullets + 3 mini-stats
    add_card(s, MX, CY, left_w, CH)
    add_line(s, MX + 0.26, CY + 0.22, left_w - 0.52, color=C_TEAL, width_pt=2.0)
    add_text(s, MX + 0.28, CY + 0.38, left_w - 0.56, 0.22, "CELL DEFINITION", size=10.5, bold=True, color=C_TEAL)
    add_text(s, MX + 0.28, CY + 0.66, left_w - 0.56, 0.36, "AlphaEarth 10 m UTM cell", size=18, bold=True, color=C_NAVY)
    add_line(s, MX + 0.28, CY + 1.12, left_w - 0.56, color=C_RULE, width_pt=0.75)
    add_bullets(s, MX + 0.28, CY + 1.32, left_w - 0.56, 2.40, [
        "Fixed 10 m UTM pixel overlaid directly on Overture building footprints.",
        "Ground truth is the area share of each class inside the cell: residential + non-residential + empty = 100%.",
        f"Class rule: empty when res + nres < {cut}%, otherwise the larger share.",
        "A cell enters the dataset when its centre falls inside a kept footprint and touches no unknown footprint.",
    ], size=12.8, space_after=11)

    add_line(s, MX + 0.28, CY + 3.88, left_w - 0.56, color=C_RULE, width_pt=0.75)
    mini_stats = [
        (pct(P["has_empty_part"], 2), "building edges"),
        (pct(P["res_full"] + P["nres_full"], 2), "single-class full"),
        (pct(P["mixed_full"], 2), "mixed res + nres"),
    ]
    col_step = (left_w - 0.56) / 3.0
    for mi, (val, lbl) in enumerate(mini_stats):
        mx = MX + 0.28 + mi * col_step
        add_text(s, mx, CY + 4.08, col_step - 0.08, 0.38, val, size=20, bold=True, color=C_TEAL if mi == 0 else C_NAVY)
        add_text(s, mx, CY + 4.50, col_step - 0.08, 0.32, lbl, size=11, color=C_SLATE)

    # Right card: Ground Truth Flow Step 3
    add_image_card(
        s, "gt_step4_clean.png", MX + left_w + GAP, CY, right_w, CH,
        header="Ground Truth Flow · Step 3: 10 m grid on Overture footprints",
        caption=f"Scored cells: {pct(P['has_empty_part'], 2)} building edges, {pct(P['res_full'] + P['nres_full'], 2)} single-class full, {pct(P['mixed_full'], 2)} mixed res + nres"
    )
    set_notes(
        s,
        "Each scored cell is a fixed 10 m AlphaEarth UTM pixel overlaid on Overture building footprints, with fractional "
        "residential, non-residential, and empty area shares. The class is empty below 15% total building cover and "
        f"otherwise the larger share. Across the 1.09 M scored cells, {pct(P['has_empty_part'], 2)} sit on building edges, "
        f"{pct(P['res_full'] + P['nres_full'], 2)} are fully covered by a single class, and {pct(P['mixed_full'], 2)} mix residential and non-residential with no empty share."
    )


# ==============================================================================
# SLIDE 8 — MIXED-CELL DISTRIBUTION
# ==============================================================================
def build_s08_mixed():
    P = D["composition"]
    nyc = next(b for b in D["boxes"] if b["key"] == "NYC_NE")
    phx = next(b for b in D["boxes"] if b["key"] == "Phoenix_SW")
    s = new_slide("Cells sit on class–empty edges, not between classes", kicker="02 · Mixed-cell distribution", page_num=8)
    half_w = (CW - GAP) / 2.0
    add_image_card(s, "02_ternary_alphaearth.png", MX, CY, half_w, CH,
                   header="AlphaEarth 10 m grid (1.09 M cells)", header_color=C_TEAL)
    add_image_card(s, "02b_ternary_ghsl.png", MX + half_w + GAP, CY, half_w, CH,
                   header="GHSL 10 m grid (1.08 M cells)", header_color=C_NAVY)
    set_notes(
        s,
        "Ternary simplex of every scored cell's (residential, non-residential, empty) area shares; darker means higher density. "
        f"Almost all mass sits on the two class–empty edges ({pct(P['has_empty_part'])} of cells are building edges). "
        f"The residential–non-residential base is nearly empty: {pct(P['mixed'], 2)} overall, ranging from {nyc['mixed_pct']:.1f}% in "
        f"New York to {phx['mixed_pct']:.2f}% in Phoenix. Both AlphaEarth (left) and GHSL (right) grids show the same pattern."
    )


# ==============================================================================
# SLIDE 9 — WHY AREA-BALANCE
# ==============================================================================
def build_s09_balancing():
    Bl = D["balancing"]
    Cn = D["concentration"]
    s = new_slide("Area balancing removes the large-building cell skew", kicker="02 · Why area-balance", page_num=9)
    left_w = 8.18
    right_w = CW - left_w - GAP
    add_image_card(
        s, "gt_step3_clean.png", MX, CY, left_w, CH,
        header="Ground Truth Flow · Step 2: Area 1:1 balancing per city box (hatched = cut)"
    )
    add_stat_stack(s, MX + left_w + GAP, CY, right_w, CH, [
        (f"{round(Bl['median_area_nres'])} vs {round(Bl['median_area_res'])} m²",
         "median footprint area, non-residential vs residential"),
        (f"{pct(Bl['count_nres_share_min'], 0)}–{pct(Bl['count_nres_share_max'], 0)}",
         "non-res share of cells if we matched building counts instead of area"),
        (f"{int(Cn['nres']['median_cells'])} vs {int(Cn['res']['median_cells'])} cells",
         f"median cells/building (top 10% of non-res buildings give {pct(Cn['nres']['top10_share'], 0)} of cells)"),
    ])
    set_notes(
        s,
        "Balancing by polygon count created a large cell-level skew: non-residential buildings are 3.6× larger at the median "
        f"({round(Bl['median_area_nres'])} vs {round(Bl['median_area_res'])} m²) and yield {int(Cn['nres']['median_cells'])} vs "
        f"{int(Cn['res']['median_cells'])} cells per building (top 10% of non-res buildings supply {pct(Cn['nres']['top10_share'], 0)} "
        f"of non-res cells). Matching counts gave non-residential {pct(Bl['count_nres_share_min'], 0)}–{pct(Bl['count_nres_share_max'], 0)} "
        "of all cells. Balancing by footprint area first, then 1:1 cells per box, gives a 50/50 split in every city."
    )


# ==============================================================================
# SLIDE 10 — TASK FRAMING & LEAVE-ONE-CITY-OUT FOLDS (MERGED)
# ==============================================================================
def build_s10_task_and_folds():
    cut = int(round(D["share_max"] * 100))
    W = D["week20"]
    s = new_slide(
        "One share-regression framing, tested leave-one-city-out",
        kicker="03 · Experimental design · Task framing & folds", page_num=10
    )

    # Top row: 4-step pipeline
    boxes = [
        ("INPUT", "AlphaEarth 10 m cell", "64-d embedding (+ rings / cues by regime)", False),
        ("MODEL", "Share regression", "Trained on 9 cities (Ridge, PLS, XGB, CNN/ViT)", False),
        ("OUTPUT", "Two area shares", "Predicted res & nres shares in [0, 1]", False),
        ("CLASS RULE", f"Empty if sum < {cut}%", "Else larger share wins (same rule as truth)", True),
    ]
    tgap = 0.32
    bw = (CW - 3 * tgap) / 4.0
    bh = 1.28
    for i, (tag, head, sub, hi) in enumerate(boxes):
        x = MX + i * (bw + tgap)
        add_card(s, x, CY, bw, bh, fill=C_SOFT_TEAL if hi else C_WHITE, radius=0.05)
        add_text(s, x + 0.20, CY + 0.16, bw - 0.40, 0.22, tag, size=10, bold=True, color=C_TEAL)
        add_text(s, x + 0.20, CY + 0.42, bw - 0.40, 0.30, head, size=14.5, bold=True, color=C_NAVY)
        add_text(s, x + 0.20, CY + 0.78, bw - 0.40, 0.40, sub, size=10.5, color=C_SLATE)
        if i < 3:
            add_arrow_badge(s, x + bw + (tgap - 0.24) / 2.0, CY + bh / 2.0 - 0.12, size=0.24, font_size=14)

    # Bottom row: y = CY + bh + GAP = 3.04, h = CH - bh - GAP = 3.52 (ends at 6.56)
    by = CY + bh + GAP
    bh_bot = CH - bh - GAP
    left_w = 7.58
    right_w = CW - left_w - GAP

    # Bottom-left card: 10x10 Leave-one-city-out matrix + legend + TWO REGIMES
    add_card(s, MX, by, left_w, bh_bot)
    names = [b["name"] for b in W["per_box"]]
    n = len(names)
    sq, step = 0.21, 0.27
    gx = MX + 1.92
    gy = by + 0.56
    add_text(s, gx, by + 0.20, n * step + 0.5, 0.24, "Leave-one-city-out: 10 US folds →", size=11.5, bold=True, color=C_NAVY)
    for f_idx, nm in enumerate(names):
        y = gy + f_idx * step
        add_runs(
            s, MX + 0.24, y, 1.62, sq,
            [(f"Fold {f_idx + 1:2d}  ", 9.6, False, False, C_SLATE), (nm, 9.6, True, False, C_NAVY)],
            valign=MSO_ANCHOR.MIDDLE,
        )
        for b_idx in range(n):
            add_rect(s, gx + b_idx * step, y, sq, sq, fill=C_TEAL if b_idx == f_idx else C_FOLD_TRAIN)

    lx = gx + n * step + 0.26
    lw = MX + left_w - lx - 0.24
    for i, (col, txt) in enumerate([
        (C_TEAL, "Held-out test box (scored once)"),
        (C_FOLD_TRAIN, "Training boxes (other 9 cities)"),
    ]):
        add_rect(s, lx, by + 0.60 + i * 0.44, 0.20, 0.20, fill=col)
        add_text(s, lx + 0.28, by + 0.54 + i * 0.44, lw - 0.28, 0.34, txt, size=10.2, color=C_NAVY, valign=MSO_ANCHOR.MIDDLE)

    add_card(s, lx, by + 1.54, lw, 1.72, fill=RGBColor(0xF7, 0xF8, 0xF9), border=C_RULE, radius=0.06)
    add_text(s, lx + 0.16, by + 1.66, lw - 0.32, 0.22, "TWO REGIMES", size=9.8, bold=True, color=C_TEAL)
    add_text(
        s, lx + 0.16, by + 1.92, lw - 0.32, 1.24,
        f"1) Building cells\n{fmt_m(D['week19']['cells'])} cells · 2 classes (AE + rings + cues)\n\n"
        f"2) With empty\n{fmt_m(W['cells_total'])} cells · 3 equal classes (AE + rings)",
        size=9.8, color=C_SLATE
    )

    # Bottom-right stacked cards: Regression & Classification metric views
    views = [
        (
            "Regression metrics (shares)",
            "How close are predicted shares?",
            [
                "Per-cell MAE = ½ (|Δ res share| + |Δ nres share|).",
                "Pooled across 10 held-out boxes and per city.",
            ],
        ),
        (
            "Classification metrics (class)",
            "Does the derived class match truth?",
            [
                "Accuracy, macro F1, recall, and confusion matrix.",
                "Direct classifiers (logistic, XGB) tested on same folds.",
            ],
        ),
    ]
    vgap = 0.24
    vh = (bh_bot - vgap) / 2.0
    rx = MX + left_w + GAP
    for i, (head, q, bullets) in enumerate(views):
        vy = by + i * (vh + vgap)
        add_card(s, rx, vy, right_w, vh)
        add_text(s, rx + 0.24, vy + 0.18, right_w - 0.48, 0.28, head, size=14.5, bold=True, color=C_TEAL)
        add_text(s, rx + 0.24, vy + 0.48, right_w - 0.48, 0.24, q, size=11, italic=True, color=C_SLATE)
        add_bullets(s, rx + 0.24, vy + 0.78, right_w - 0.48, vh - 0.90, bullets, size=11.2, space_after=6)

    set_notes(
        s,
        "Merged task framing and leave-one-city-out fold design. One regression model predicts the two continuous area shares, "
        f"and the class follows the ground-truth rule (empty if sum < {cut}%, else larger share), giving both MAE and classification "
        "metrics on the same cells and folds; GHSL passes through the same rule. Ten US folds hold out one box at a time "
        "(training on nine, standardising on the training boxes only, seed 42) across two regimes: building cells only "
        f"({fmt(D['week19']['cells'])} cells, 2 classes) and 3-class balanced with empty ground ({fmt(W['cells_total'])} cells, "
        "448-d embedding and rings only)."
    )


# ==============================================================================
# SLIDE 11 — WHY NOT WITHIN-CITY
# ==============================================================================
def build_s12_why_not_within():
    sp = {r["split"]: r for r in D["splits"]}
    rnd = sp["within box, random cells"]
    grp = sp["within box, grouped by building"]
    blk = sp["within box, 500 m blocks"]
    lo = sp["leave one box out (canvas)"]
    gap = 100.0 * (rnd["right_with_empty"] - lo["right_with_empty"])
    Cn = D["concentration"]

    s = new_slide(
        f"Within-city splits inflate accuracy by {gap:.0f} points",
        kicker="03 · Why not within-city", page_num=11
    )
    add_image_card(
        s, "07_split_comparison.png", 0.6, 1.46, 8.28, 4.62,
        header="Share of cells right across four split strategies (same model & cells)"
    )
    add_stat_stack(s, 9.12, 1.46, 3.58, 4.62, [
        (pct(rnd["right_with_empty"]), "random cells within a box: same-building neighbours sit in train and test"),
        (f"−{100.0 * (rnd['right_with_empty'] - grp['right_with_empty']):.1f} pts",
         f"grouping by building ({fmt(Cn['nres']['kish'])} effective non-res vs {fmt(Cn['res']['kish'])} res buildings)"),
        (f"−{100.0 * (blk['right_with_empty'] - lo['right_with_empty']):.1f} pts more",
         f"holding out the whole city ({pct(lo['right_with_empty'])}), the cross-city test we report"),
    ])
    add_banner(
        s, "Split effect",
        "Correlated same-building and neighbourhood cells raise within-city scores; leave-one-city-out removes shared buildings and neighbourhoods."
    )
    set_notes(
        s,
        "Effect of spatial correlation across split strategies on the 1.09 M building cells using the same XGBoost model. "
        f"A random within-box split scores {pct(rnd['right_with_empty'])}. Keeping each building on one side drops {100*(rnd['right_with_empty']-grp['right_with_empty']):.1f} pts "
        f"to {pct(grp['right_with_empty'])}; 500 m spatial blocks give {pct(blk['right_with_empty'])}; holding out the whole city drops "
        f"to {pct(lo['right_with_empty'])}. Kish effective sample size is {fmt(Cn['nres']['kish'])} independent non-res buildings "
        f"vs {fmt(Cn['res']['kish'])} residential."
    )


# ==============================================================================
# SLIDE 11 — INPUTS WITHOUT EMPTY CELLS (464 FEATURES)
# ==============================================================================
def build_s13_inputs_buildings():
    W9 = D["week19"]
    n_total = 64 + 384 + len(W9["img"]) + len(W9["shape"]) + 3
    s = new_slide("Without empty cells: embedding plus building cues", kicker="03 · Experimental design · Inputs", page_num=11)
    left_w = 9.02
    right_w = CW - left_w - GAP
    rx = MX + left_w + GAP
    add_image_card(s, "inputs_buildings.png", MX, CY, left_w, CH)
    add_card(s, rx, CY, right_w, CH)
    add_line(s, rx + 0.24, CY + 0.22, right_w - 0.48, color=C_TEAL, width_pt=2.0)
    add_text(s, rx + 0.24, CY + 0.38, right_w - 0.48, 0.22, "INPUT VECTOR", size=10, bold=True, color=C_TEAL)
    add_text(s, rx + 0.24, CY + 0.66, right_w - 0.48, 0.48, f"{n_total} numbers", size=24, bold=True, color=C_NAVY)
    add_text(s, rx + 0.24, CY + 1.16, right_w - 0.48, 0.28, "per building cell", size=12.5, color=C_SLATE)
    add_line(s, rx + 0.24, CY + 1.56, right_w - 0.48, color=C_RULE, width_pt=0.75)
    add_bullets(s, rx + 0.24, CY + 1.80, right_w - 0.48, CH - 2.02, [
        "64 AlphaEarth embedding",
        "384 neighbourhood rings (50, 100, 200 m)",
        f"{len(W9['img'])} Sentinel-2 cues",
        f"{len(W9['shape'])} footprint shape",
        "1 NRES score + 2 flags",
    ], size=12.5, space_after=15)
    set_notes(
        s,
        f"Building-only inputs shown on one non-residential building cell ({fmt(round(EX['area']))} m²) in the NYC window. "
        "Top row: Overture labels on the 10 m grid with 50, 100, and 200 m rings (mean and spread = 384 numbers), "
        "embedding PCs, Sentinel-2 summer-2018 mosaic with the cue window, and the cell's 64 embedding values. "
        f"Bottom row: pixel-wise brightness, blue dominance, NDVI, and texture inside the cue window. "
        f"Total: {n_total} inputs for tabular models; CNN and ViT read a 16 × 16 embedding patch with the footprint mask."
    )


# ==============================================================================
# SLIDE 12 — ALL 464 INPUT FEATURES TABLE
# ==============================================================================
def _add_styled_table(slide, x, y, w, h, headers, rows, col_widths, font_size=9.5, right_cols=()):
    tbl_shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = tbl_shape.table
    for ci, cw in enumerate(col_widths):
        tbl.columns[ci].width = Inches(cw)
    for ci, hd in enumerate(headers):
        cell = tbl.cell(0, ci)
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.09)
        cell.margin_right = Inches(0.09)
        cell.margin_top = Inches(0.04)
        cell.margin_bottom = Inches(0.04)
        set_cell_borders(cell, "0B2238", "4")
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.RIGHT if ci in right_cols else PP_ALIGN.LEFT
        r = p.add_run()
        r.text = hd
        r.font.name = FONT
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = C_WHITE
    for ri, row in enumerate(rows, start=1):
        is_total = (ri == len(rows) and str(row[0]).startswith("Total"))
        bg = C_SOFT_TEAL if is_total else (C_WHITE if ri % 2 == 1 else RGBColor(0xF7, 0xF8, 0xF9))
        for ci, val in enumerate(row):
            cell = tbl.cell(ri, ci)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.09)
            cell.margin_right = Inches(0.09)
            cell.margin_top = Inches(0.03)
            cell.margin_bottom = Inches(0.03)
            set_cell_borders(cell, "E2E2E2", "4")
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.RIGHT if ci in right_cols else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = str(val)
            r.font.name = FONT
            r.font.size = Pt(font_size)
            if is_total or ci == 0:
                r.font.bold = True
                r.font.color.rgb = C_NAVY
            else:
                r.font.color.rgb = C_SLATE

def build_s14_feature_table():
    s = new_slide(
        "All 464 input features: 64 embedding + 384 rings + 16 cues",
        kicker="03 · Experimental design · Feature inventory", page_num=12
    )
    left_w = 5.82
    right_w = CW - left_w - GAP
    rx = MX + left_w + GAP

    # Left card: Block summary (top) + Shape / Score / Flags (bottom)
    add_card(s, MX, CY, left_w, CH)
    add_text(s, MX + 0.22, CY + 0.18, left_w - 0.44, 0.26, "Feature blocks (464 total; 448 with empty cells)", size=11.5, bold=True, color=C_TEAL)
    _add_styled_table(
        s, MX + 0.22, CY + 0.48, left_w - 0.44, 1.96,
        ["Block", "Count", "What"],
        [
            ["AlphaEarth embedding", "64", "Cell's 64-d vector (10 m UTM)"],
            ["Neighbourhood rings", "384", "Mean & std at 50, 100, 200 m (6 × 64)"],
            ["Sentinel-2 cues", "10", "BGRN cue-window means & texture"],
            ["Shape", "3", "Footprint geometry (UTM)"],
            ["Score + flags", "3", "s2_nres_score (1), s2_n_pix & s2_ok (2)"],
            ["Total (building-only)", "464", "448 in 3-class regime (embedding + rings)"],
        ],
        col_widths=[1.72, 0.62, left_w - 0.44 - 2.34],
        font_size=9.4,
        right_cols=(1,),
    )
    add_text(s, MX + 0.22, CY + 2.64, left_w - 0.44, 0.26, "3 shape features + 1 score + 2 quality flags", size=11.5, bold=True, color=C_NAVY)
    _add_styled_table(
        s, MX + 0.22, CY + 2.94, left_w - 0.44, 1.92,
        ["Feature", "Definition"],
        [
            ["fp_area_m2", "Footprint area (m², true UTM)"],
            ["fp_equiv_diam_m", "Equivalent diameter: 2 √(A / π)"],
            ["fp_compactness", "4πA / P² (1 = circle-like)"],
            ["s2_nres_score", "0–1 fuzzy non-res score (GHSL-style mix)"],
            ["s2_n_pix", "Valid Sentinel-2 pixels in cue window"],
            ["s2_ok", "1 if S2 read succeeded (≥ 4 valid pixels), else 0"],
        ],
        col_widths=[1.56, left_w - 0.44 - 1.56],
        font_size=9.4,
    )

    # Right card: All 10 Sentinel-2 cues
    add_card(s, rx, CY, right_w, CH)
    add_text(s, rx + 0.22, CY + 0.18, right_w - 0.44, 0.26, "10 Sentinel-2 cues (BGRN mosaic over building cue window)", size=11.5, bold=True, color=C_TEAL)
    _add_styled_table(
        s, rx + 0.22, CY + 0.48, right_w - 0.44, 4.38,
        ["Feature", "Definition"],
        [
            ["s2_blue", "Mean blue reflectance"],
            ["s2_green", "Mean green reflectance"],
            ["s2_red", "Mean red reflectance"],
            ["s2_nir", "Mean near-infrared (NIR) reflectance"],
            ["s2_brightness", "Mean of (B + G + R) / 3"],
            ["s2_blue_dom", "Blue share of RGB: B / (B + G + R)"],
            ["s2_ndvi", "(NIR − R) / (NIR + R)"],
            ["s2_contrast_small", "Std of luminance (fine texture)"],
            ["s2_contrast_large", "Std of 2 × 2 block means (coarse texture)"],
            ["s2_contrast_ratio", "Large / small contrast"],
        ],
        col_widths=[1.72, right_w - 0.44 - 1.72],
        font_size=10.0,
    )

    set_notes(
        s,
        "Complete inventory of the 464 tabular inputs used on building cells. AlphaEarth supplies 64 cell values plus 384 "
        "neighbourhood ring statistics (mean and standard deviation at 50, 100, and 200 m). The remaining 16 building cues are "
        "10 Sentinel-2 BGRN window averages and texture statistics, 3 UTM footprint shape features (area, equivalent diameter, "
        "compactness), 1 fuzzy GHSL-style non-residential score (mixing brightness, blue dominance, contrast, size, and compactness), "
        "and 2 read-quality flags (s2_n_pix and s2_ok). In the 3-class regime with empty ground, models use the 448 embedding and ring inputs."
    )


# ==============================================================================
# SLIDE 13 — INPUTS WITH EMPTY CELLS (448 FEATURES)
# ==============================================================================
def build_s15_inputs_empty():
    s = new_slide("With empty cells: embedding + neighbourhood rings (448 inputs)", kicker="03 · Experimental design · Inputs", page_num=13, title_size=23)
    top_h = 3.54
    bot_h = CH - top_h - GAP  # 1.26 in
    by = CY + top_h + GAP
    half_w = (CW - GAP) / 2.0

    add_image_card(s, "inputs_empty.png", MX, CY, CW, top_h)
    for i, (tag, col, body) in enumerate([
        ("CELL EMBEDDING · 64", C_TEAL, "The cell's 64-d AlphaEarth vector on the native 10 m UTM grid (values shown at top right)."),
        ("NEIGHBOURHOOD RINGS · 384", C_NAVY, "Mean and standard deviation of the 64-d embedding across 50, 100, and 200 m rings (448 inputs)."),
    ]):
        x = MX + i * (half_w + GAP)
        add_card(s, x, by, half_w, bot_h)
        add_line(s, x + 0.24, by + 0.16, half_w - 0.48, color=col, width_pt=2.0)
        add_text(s, x + 0.26, by + 0.30, half_w - 0.52, 0.22, tag, size=10.5, bold=True, color=col)
        add_text(s, x + 0.26, by + 0.58, half_w - 0.52, 0.54, body, size=12, color=C_SLATE)
    set_notes(
        s,
        f"Example empty cell {round(EX['empty_dist_m'])} m from the NYC window, with {100 * EX['empty_cover']:.1f}% building cover. "
        "In the 3-class regime (residential, non-residential, empty), every cell is represented uniformly by its 448 embedding numbers: "
        "the 64-d cell vector plus mean and spread across the 50, 100, and 200 m neighbourhood rings."
    )


# ==============================================================================
# SLIDE 14 — US CLASSIFICATION METRICS
# ==============================================================================
def build_s16_classification():
    MT = D["metrics"]
    w20 = MT["week20"]
    g20 = MT["ghsl20"]
    bw = w20[max(w20, key=lambda k: w20[k]["macro_f1"])]
    ae20, gh20 = bw["macro_f1"], g20["macro_f1"]

    s = new_slide(
        f"Held-out macro F1: 0.82 vs 0.74 (buildings), {ae20:.2f} vs {gh20:.2f} (with empty)",
        kicker="04 · Classification metrics", page_num=14, title_size=22.5
    )
    half_w = (CW - GAP) / 2.0
    add_image_card(
        s, "f1_us_clf.png", MX, CY, half_w, CH,
        header="Building cells (2-class): beats GHSL in 9/10 US cities",
        caption="ViT + S2: 0.82 vs GHSL 0.74\nembedding + neighbourhood rings + footprint + S2 (464)",
        cap_pad=0.70
    )
    add_image_card(
        s, "f1_us_w20.png", MX + half_w + GAP, CY, half_w, CH,
        header="With empty ground (3-class): beats GHSL in 1/10 US cities",
        caption=f"Macro F1: AlphaEarth {ae20:.2f} vs GHSL {gh20:.2f}\nembedding + neighbourhood rings (448)",
        cap_pad=0.70
    )
    set_notes(
        s,
        "Held-out macro F1 on the ten US leave-one-city-out folds. On building cells (2-class, embedding + neighbourhood rings + "
        "footprint + S2, 464 inputs), AlphaEarth reaches 0.82 vs GHSL 0.74 and wins in 9 of 10 cities. With empty ground "
        f"(3 equal classes, embedding + neighbourhood rings, 448 inputs), GHSL leads on macro F1: {gh20:.2f} vs {ae20:.2f} for AlphaEarth."
    )


# ==============================================================================
# SLIDE 15 — US REGRESSION METRICS
# ==============================================================================
def build_s17_regression():
    MT = D["metrics"]
    m20 = MT["week20"]
    g20 = MT["ghsl20"]
    b20 = m20[min(m20, key=lambda k: m20[k]["mae"])]
    ae_m, gh_m = b20["mae"], g20["mae"]

    s = new_slide(
        f"Share MAE: 0.21 vs 0.24 (buildings), {ae_m:.3f} vs {gh_m:.3f} (with empty)",
        kicker="04 · Regression metrics", page_num=15, title_size=23
    )
    half_w = (CW - GAP) / 2.0
    add_image_card(
        s, "mae_w19.png", MX, CY, half_w, CH,
        header="Building cells: lower MAE in 6/10 US cities",
        caption="ViT + S2: MAE 0.21 vs GHSL 0.24; lower is better\nembedding + neighbourhood rings + footprint + S2 (464)",
        cap_pad=0.70
    )
    add_image_card(
        s, "mae_w20.png", MX + half_w + GAP, CY, half_w, CH,
        header="With empty ground: GHSL lower in 10/10 US cities",
        caption=f"MAE: AlphaEarth {ae_m:.3f} vs GHSL {gh_m:.3f}; lower is better\nembedding + neighbourhood rings (448)",
        cap_pad=0.70
    )
    set_notes(
        s,
        "Share MAE (lower is better) on the ten US leave-one-city-out folds. On building cells (embedding + neighbourhood rings + "
        "footprint + S2, 464 inputs), AlphaEarth reaches 0.21 vs GHSL 0.24 and has lower MAE in 6 of 10 cities. With empty ground "
        f"(embedding + neighbourhood rings, 448 inputs), GHSL has lower MAE in all 10 cities: {gh_m:.3f} vs {ae_m:.3f} for AlphaEarth."
    )


# ==============================================================================
# SLIDE 16 — INDIA & AFRICA: CLASSIFICATION (MACRO F1 PER HELD-OUT CITY)
# ==============================================================================
def build_s18_india_africa_f1():
    s = new_slide(
        "Higher F1 than GHSL in 9 of 10 India cities, 5 of 9 in Africa",
        kicker="04 · Classification · India & Africa", page_num=16
    )
    add_image_card(
        s, "india_africa_f1_by_city.png", MX, CY, CW, CH,
        caption="India 10 cities · Africa 9 cities · leave-one-city-out · building cells."
    )
    set_notes(
        s,
        "India 10 cities, Africa 9 cities, leave-one-city-out, building cells. Higher F1 than GHSL in 9 of 10 India cities (Delhi is the miss) and 5 of 9 in Africa."
    )


# ==============================================================================
# SLIDE 17 — INDIA & AFRICA: REGRESSION (SHARE MAE PER HELD-OUT CITY)
# ==============================================================================
def build_s19_india_africa_mae():
    s = new_slide(
        "Lower share MAE than GHSL in 7 of 10 India cities, 6 of 9 in Africa",
        kicker="04 · Regression · India & Africa", page_num=17
    )
    add_image_card(
        s, "india_africa_mae_by_city.png", MX, CY, CW, CH,
        caption="Lower is better. Teal = AlphaEarth; amber = GHSL."
    )
    set_notes(
        s,
        "Lower is better. Teal = AlphaEarth; amber = GHSL. Lower share MAE than GHSL in 7 of 10 India cities (misses: Kolkata, Bengaluru, Delhi) and 6 of 9 in Africa."
    )


# ==============================================================================
# SLIDE 18 — REGIONAL COMPARISON A: CLASSIFICATION (GHSL VS ALPHAEARTH)
# ==============================================================================
def build_s20_regional_class():
    s = new_slide(
        "City-level macro F1 across US, India, and Africa: GHSL vs AlphaEarth",
        kicker="04 · Regional comparison · Classification · US / India / Africa",
        page_num=18,
        title_size=23.5,
    )
    top_h = 4.00
    vgap = 0.22
    bot_h = CH - top_h - vgap  # 0.84 in
    by = CY + top_h + vgap

    add_image_card(s, "ghsl_vs_ae_class_by_region.png", MX, CY, CW, top_h, autocrop=True, pad_x=0.16)

    regions = [
        (C_AMBER, "US · 10 BOXES · MACRO F1", "GHSL 0.74 (0.67–0.83)", "AE 0.82 (0.68–0.93)"),
        (C_TEAL, "INDIA · 10 CITIES · MACRO F1", "GHSL 0.63 (0.41–0.77)", "AE 0.79 (0.67–0.88)"),
        (C_NAVY, "AFRICA · 9 CITIES · MACRO F1", "GHSL 0.64 (0.44–0.78)", "AE 0.72 (0.47–0.97)"),
    ]
    pw = (CW - 2 * GAP) / 3.0
    for i, (accent, tag, g_txt, ae_txt) in enumerate(regions):
        x = MX + i * (pw + GAP)
        add_card(s, x, by, pw, bot_h, radius=0.06)
        add_line(s, x + 0.20, by + 0.13, pw - 0.40, color=accent, width_pt=2.0)
        add_text(s, x + 0.20, by + 0.24, pw - 0.40, 0.20, tag, size=9.2, bold=True, color=accent)
        tb = add_runs(
            s, x + 0.20, by + 0.48, pw - 0.36, 0.26,
            [
                (g_txt, 10.2, False, False, C_SLATE),
                (" → ", 10.2, True, False, C_SLATE),
                (ae_txt, 10.2, True, False, C_NAVY),
            ],
            valign=MSO_ANCHOR.TOP,
        )
        tb.text_frame.word_wrap = False

    set_notes(
        s,
        "Metric is city macro F1 across leave-one-city-out holdouts in all three regions: "
        "US (10 boxes: GHSL 0.74 vs AlphaEarth 0.82), India (10 cities: GHSL 0.63 vs AlphaEarth 0.79), "
        "and Africa (9 cities across Egypt and Nigeria: GHSL 0.64 vs AlphaEarth 0.72)."
    )


# ==============================================================================
# SLIDE 19 — REGIONAL COMPARISON B: REGRESSION (GHSL VS ALPHAEARTH)
# ==============================================================================
def build_s21_regional_mae():
    s = new_slide(
        "City-level share MAE across US, India, and Africa: GHSL vs AlphaEarth",
        kicker="04 · Regional comparison · Regression · US / India / Africa",
        page_num=19,
        title_size=23.5,
    )
    add_image_card(s, "ghsl_vs_ae_mae_by_region.png", MX, CY, CW, CH, autocrop=True, pad_x=0.18)
    set_notes(
        s,
        "Observed city mean share MAE across leave-one-city-out holdouts: US 0.24 vs 0.21; India 0.31 vs 0.26; Africa 0.24 vs 0.21."
    )


# ==============================================================================
# SLIDE 20 — SUMMARY: GHSL ERRORS · AE GAINS · CROSS-CITY GENERALISATION
# ==============================================================================
def build_s22_takeaways():
    s = new_slide(
        "Summary: GHSL errors, AlphaEarth gains, and cross-city generalisation",
        kicker="05 · Summary",
        page_num=20,
        title_size=22.5,
    )

    cards = [
        (
            C_AMBER,
            "GHSL LIMITS",
            "Misses non-residential use",
            [
                "In the US, GHSL calls 28% of non-res cells residential.",
                "In India, it misses 44–91% of non-res buildings.",
                "City F1 drops outside the US: India mean 0.63 and Africa 0.64, vs 0.74 in the US.",
                "Share MAE stays high in India (mean 0.31).",
            ],
        ),
        (
            C_TEAL,
            "ALPHAEARTH ON BUILDINGS",
            "Higher F1, lower MAE on buildings",
            [
                "US: F1 0.82 vs 0.74 (9/10 cities); MAE 0.21 vs 0.24 (6/10).",
                "India: F1 0.79 vs 0.63 (9/10); MAE 0.26 vs 0.31 (7/10).",
                "Africa: F1 0.72 vs 0.64 (5/9); MAE 0.21 vs 0.24 (6/9).",
                "Largest gains appear where GHSL is weakest (Lucknow, Chennai, Lagos, Port Harcourt).",
            ],
        ),
        (
            C_NAVY,
            "CROSS-CITY GENERALISATION",
            "Held-out cities, three regions",
            [
                "The same leave-one-city-out protocol runs in the US, India, and Africa.",
                "AlphaEarth mean F1 holds across regions (0.82 / 0.79 / 0.72); GHSL falls (0.74 / 0.63 / 0.64).",
                "AlphaEarth lowers share MAE in all three regions.",
                "Reported numbers come from cross-city holdouts, not within-city splits.",
                "With empty ground (US 3-class): GHSL higher F1 (0.71 vs 0.61) and lower MAE (10/10).",
            ],
        ),
    ]

    cw = (CW - 2 * GAP) / 3.0
    for i, (accent, kicker, headline, bullets) in enumerate(cards):
        x = MX + i * (cw + GAP)
        add_card(s, x, CY, cw, CH)
        add_line(s, x + 0.26, CY + 0.22, cw - 0.52, color=accent, width_pt=2.0)
        add_text(s, x + 0.28, CY + 0.38, cw - 0.56, 0.24, kicker, size=10.5, bold=True, color=accent)
        add_text(s, x + 0.28, CY + 0.68, cw - 0.56, 0.68, headline, size=17, bold=True, color=C_NAVY, valign=MSO_ANCHOR.MIDDLE)
        add_line(s, x + 0.28, CY + 1.48, cw - 0.56, color=C_RULE, width_pt=0.75)
        add_bullets(s, x + 0.28, CY + 1.70, cw - 0.56, CH - 1.92, bullets, size=12.4, color=C_NAVY, space_after=10)

    set_notes(
        s,
        "Summary across three themes: (1) GHSL misses non-residential buildings and loses F1 and MAE accuracy outside the US; "
        "(2) AlphaEarth reaches higher F1 and lower share MAE on building cells in the US, India, and Africa; "
        "(3) all reported scores use leave-one-city-out holdouts, where AlphaEarth mean F1 holds across regions while GHSL falls. "
        "With empty ground (US 3-class), GHSL has higher F1 (0.71 vs 0.61) and lower MAE in 10 of 10 cities."
    )


# ==============================================================================
# APPENDIX (SLIDE 16) — GHSL DETAIL: CONFUSION & INDIA ABLATION
# ==============================================================================
def build_s16_appendix_ghsl():
    MT = D["metrics"]
    IN = D["india"]
    cb, cg = MT["confusion20"]["best"], MT["confusion20"]["ghsl"]
    bw = MT["week20"][MT["best20"]]
    in_g = IN["ghsl"]["macro_f1_city_mean"]
    in_ae = IN["trials"]["r_xgb_ae"]["macro_f1_city_mean"]
    in_shape = IN["trials"]["ab_shape"]["macro_f1_city_mean"]
    in_s2 = IN["trials"]["r_xgb_ae_s2"]["macro_f1_city_mean"]

    s = new_slide(
        "GHSL errors: 3-class US confusion & India shape ablation",
        kicker="Appendix · GHSL detail", page_num="A1"
    )
    add_image_card(
        s, "confusion_best_w20.png", 0.6, 1.46, 4.35, 4.62,
        header=f"AlphaEarth ({bw['name']})",
        header_color=C_TEAL,
        caption=f"Splits empty cells (~{pct(cb['empty']['res'], 0)} res / {pct(cb['empty']['nres'], 0)} nres / {pct(cb['empty']['empty'], 0)} empty)"
    )
    add_image_card(
        s, "confusion_ghsl_w20.png", 5.13, 1.46, 4.35, 4.62,
        header="GHSL (2018 baseline)",
        header_color=C_NAVY,
        caption=f"Empty recall {pct(cg['empty']['empty'], 0)}, but calls {pct(cg['nres']['res'], 0)} of non-res residential"
    )
    add_stat_stack(s, 9.66, 1.46, 3.04, 4.62, [
        (f"{in_s2:.3f} vs {in_g:.3f}", "India 10-city F1: AE + S2 beats GHSL in 10/10 held-out cities"),
        (f"{in_shape:.3f} shape only", "footprint area, diameter, and compactness alone drive the India gain over GHSL"),
        (f"{in_ae:.3f} AE only", "without footprint shape, AE imagery alone matches GHSL on average in India"),
    ])
    add_banner(
        s, "GHSL read",
        "Gets 60% of empty cells right, misses non-res (28% called res in US; 44–91% missed in India); shape drives the building-only lift."
    )
    set_notes(
        s,
        "Closer look at GHSL. Left and centre show row-normalised 3-class US confusion matrices. AlphaEarth spreads empty cells "
        f"across all three classes ({pct(cb['empty']['empty'], 0)} empty recall). GHSL reaches {pct(cg['empty']['empty'], 0)} "
        f"empty recall but calls {pct(cg['nres']['res'], 0)} of non-residential cells residential. On the right, in our 10-city India check, "
        f"AlphaEarth + S2 beats GHSL in 10/10 cities ({in_s2:.3f} vs {in_g:.3f}), where GHSL misses 44–91% of non-res buildings. "
        f"Ablation shows footprint shape alone scores {in_shape:.3f} while AE imagery alone scores {in_ae:.3f}, so footprint geometry "
        "(unavailable to GHSL) accounts for most of the building-only advantage."
    )


# ==============================================================================
# APPENDIX A1–A4 — CROSS-COUNTRY TRANSFER (RINGS + S2 XGBOOST)
# ==============================================================================
def build_a01_india_transfer_f1():
    s = new_slide(
        "Train USA → score India cities: AlphaEarth beats GHSL in all 10 cities",
        kicker="Appendix · Cross-country transfer",
        page_num="A1",
        title_size=23,
    )
    add_image_card(
        s, "06_india_cities_loco_rings_s2_f1.png", MX, CY, CW, CH,
        caption="Leave-one-country-out transfer (rings + S2 XGBoost classifier). Teal = AlphaEarth; amber = GHSL.",
        autocrop=True, pad_x=0.22,
    )
    set_notes(
        s,
        "Cross-country transfer: trained on US boxes only, scored on all 10 India cities using the rings + S2 XGBoost classifier. "
        "AlphaEarth scores higher macro F1 than GHSL in all 10 India cities."
    )


def build_a02_conf_usa_to_india():
    s = new_slide(
        "USA → India confusion matrices by city (rings + S2 XGBoost)",
        kicker="Appendix · Cross-country confusion",
        page_num="A2",
        title_size=23.5,
    )
    add_image_card(
        s, "07_confusion_usa_to_india_by_city.png", MX, CY, CW, CH,
        caption="10 India cities, trained on US boxes only. Row-normalised (rows sum to 100%).",
        autocrop=True, pad_x=0.22,
    )
    set_notes(
        s,
        "City-by-city 2x2 row-normalised confusion matrices for train USA to score India cities using the rings + S2 XGBoost classifier. "
        "Both classes transfer across cities; residential recall is lowest in Chennai (54%) and highest in Mumbai (92%)."
    )


def build_a03_conf_india_to_usa():
    s = new_slide(
        "India → USA confusion matrices by city (rings + S2 XGBoost)",
        kicker="Appendix · Cross-country confusion",
        page_num="A3",
        title_size=23.5,
    )
    add_image_card(
        s, "08_confusion_india_to_usa_by_city.png", MX, CY, CW, CH,
        caption="10 US boxes, trained on India cities only. Row-normalised (rows sum to 100%).",
        autocrop=True, pad_x=0.22,
    )
    set_notes(
        s,
        "City-by-city 2x2 row-normalised confusion matrices for train India to score US boxes using the rings + S2 XGBoost classifier. "
        "Non-residential recall stays high (74–99%), while residential recall drops in San Francisco (37%), Houston (49%), Chicago (52%), and Denver (52%)."
    )


def build_a04_transfer_recall():
    s = new_slide(
        "Per-class recall across both transfer directions (USA ↔ India)",
        kicker="Appendix · Cross-country recall",
        page_num="A4",
        title_size=23.5,
    )
    add_image_card(
        s, "09_transfer_recall_matrix.png", MX, CY, CW, CH,
        caption="Diagonal recall from each city's 2×2 confusion matrix (rings + S2 XGBoost, leave-one-country-out).",
        autocrop=True, pad_x=0.22,
    )
    set_notes(
        s,
        "Compact heatmap comparing residential and non-residential recall across both cross-country transfer directions "
        "(train USA to India on the left, train India to USA on the right) under leave-one-country-out evaluation with rings + S2 XGBoost."
    )


def main():
    build_s01_title()
    build_s02_agenda()
    build_s03_problem()
    build_s04_sources()
    build_s05_boxes()
    build_s06_sampling()
    build_s07_what_is_cell()
    build_s08_mixed()
    build_s09_balancing()
    build_s10_task_and_folds()
    build_s13_inputs_buildings()
    build_s14_feature_table()
    build_s15_inputs_empty()
    build_s16_classification()
    build_s17_regression()
    build_s18_india_africa_f1()
    build_s19_india_africa_mae()
    build_s20_regional_class()
    build_s21_regional_mae()
    build_s22_takeaways()
    build_a01_india_transfer_f1()
    build_a02_conf_usa_to_india()
    build_a03_conf_india_to_usa()
    build_a04_transfer_recall()

    prs.save(str(OUT_PATH))
    print(f"Wrote {OUT_PATH} ({len(prs.slides)} slides, {OUT_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
