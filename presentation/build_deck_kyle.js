// Deck for Kyle: problem → data & ground truth → experimental design → metrics → takeaways.
// Same theme and layouts as presentation/build_deck.js (grey ground, navy + teal, Arial, white cards).
// Numbers: presentation/deck_kyle_data.json (build_deck_kyle_data.py, week-18 run behind the ground-truth canvas).
// Figures: notebooks/figures/week20_kyle/deck/ (scripts/build_week20_kyle_gt_notebook.py, data-visualization-principles).
// Run: node presentation/build_deck_kyle.js
const path = require("path");
const fs = require("fs");
const pptxgen = require("pptxgenjs");
const sharp = require("sharp");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const { FaSatellite, FaBuilding, FaCity, FaArrowRight } = require("react-icons/fa");
const { applyTheme } = require("/home/kv133/.claude/skills/synced/13d5e1f2-0768-4c46-aa8a-d16c0e142588_4dbf7dd0-96ad-4a93-a635-70ed48a8e3ab/pptx/scripts/apply_theme.js");

const D = JSON.parse(fs.readFileSync(path.join(__dirname, "deck_kyle_data.json"), "utf8"));
const FIGDIR = path.join(__dirname, "..", "notebooks", "figures", "week20_kyle", "deck");
// degree of urbanisation (scripts/measure_week18_smod_mix.py, GHS-SMOD E2025 1 km)
const SM = JSON.parse(fs.readFileSync(path.join(__dirname, "..", "outputs", "week18_smod_mix", "smod_mix.json"), "utf8"));

const THEME = {
  name: "Weekly Update",
  headFontFace: "Arial",
  bodyFontFace: "Arial",
  colors: {
    dk1: "0B2238", lt1: "FFFFFF", dk2: "4B5A6E", lt2: "EEEEEE",
    accent1: "2B9DB0", accent2: "0057A0", accent3: "0B1F5C", accent4: "CFE5E8", accent5: "C27A2C", accent6: "6B7280",
    hlink: "2B9DB0", folHlink: "0057A0",
  },
};
const HEX = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "AlphaEarth building use: ground truth, design and metrics";
const C = pres.SchemeColor;

// ---------- Layouts (identical to build_deck.js) ----------
pres.defineSlideMaster({
  title: "TITLE",
  background: { color: C.background2 },
  objects: [
    { placeholder: { options: { name: "wordmark", type: "body", x: 0.85, y: 1.3, w: 11.5, h: 1.45,
        fontSize: 96, bold: true, color: C.text1, valign: "bottom", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: 0.85, y: 2.8, w: 11.8, h: 1.0,
        fontSize: 48, bold: true, color: C.accent1, valign: "top", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "subtitle", type: "body", x: 0.94, y: 4.45, w: 10.2, h: 0.8,
        fontSize: 20, color: C.text2, valign: "top", margin: 0 }, text: "" } },
    { line: { x: 0.94, y: 5.45, w: 0.95, h: 0, line: { color: C.accent1, width: 3 } } },
    { placeholder: { options: { name: "team", type: "body", x: 0.94, y: 5.75, w: 10.0, h: 0.35,
        fontSize: 14, bold: true, color: C.text1, margin: 0 }, text: "" } },
    { placeholder: { options: { name: "meta", type: "body", x: 0.94, y: 6.1, w: 10.0, h: 0.3,
        fontSize: 12, color: C.text2, margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "TITLE_ONLY",
  background: { color: C.background2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.55, w: 12.1, h: 0.75,
        fontSize: 28, bold: true, color: C.text1, valign: "middle", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: 12.35, y: 7.0, w: 0.5, h: 0.3, fontSize: 10, color: HEX.dk2 },
});
pres.defineSlideMaster({
  title: "SECTION",
  background: { color: C.background2 },
  objects: [
    { placeholder: { options: { name: "num", type: "body", x: 0.85, y: 1.9, w: 3, h: 0.7,
        fontSize: 32, bold: true, color: C.accent1, margin: 0, valign: "bottom" }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: 0.85, y: 2.7, w: 11.6, h: 1.3,
        fontSize: 48, bold: true, color: C.text1, valign: "top", margin: 0 }, text: "" } },
    { line: { x: 0.94, y: 4.25, w: 0.95, h: 0, line: { color: C.accent1, width: 3 } } },
    { placeholder: { options: { name: "sub", type: "body", x: 0.94, y: 4.5, w: 10.5, h: 1.2,
        fontSize: 20, color: C.text2, valign: "top", margin: 0 }, text: "" } },
  ],
});

// ---------- Helpers (same look as build_deck.js) ----------
const fmt = (n) => Number(n).toLocaleString("en-US");
const pct = (v, d = 1) => (100 * v).toFixed(d) + "%";
const M = (n) => (n / 1e6).toFixed(2).replace(/0$/, "") + " M";
const K = (n) => Math.round(n / 1000) + " k";
async function icon(IconComp, hex) {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(IconComp, { color: "#" + hex, size: 256 }));
  const buf = await sharp(Buffer.from(svg)).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}
function card(s, x, y, w, h, name, fill) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: fill || C.background1 },
    line: { color: "DDD6C8", width: 0.75 }, objectName: name });
}
function banner(s, label, text, y, h) {
  h = h || 0.65;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y, w: 12.1, h, rectRadius: 0.08, fill: { color: C.text1 },
    line: { type: "none" }, objectName: "banner" });
  s.addText([
    { text: label, options: { bold: true, color: C.accent1 } },
    { text: "     " + text, options: { color: C.background1 } },
  ], { x: 0.9, y, w: 11.6, h, fontSize: 16, valign: "middle", margin: 0, isTextBox: true, objectName: "banner-text" });
}
function statStack(s, x, y, w, h, items, prefix) {
  card(s, x, y, w, h, `${prefix}-card`);
  const rowH = h / items.length;
  items.forEach(([big, label], i) => {
    s.addText([
      { text: big, options: { fontSize: 22, bold: true, color: i === 0 ? C.accent1 : C.text1, breakLine: true } },
      { text: label, options: { fontSize: 13, color: C.text2 } },
    ], { x: x + 0.25, y: y + i * rowH + 0.08, w: w - 0.45, h: rowH - 0.16, valign: "middle", margin: 0,
         paraSpaceAfter: 2, isTextBox: true, objectName: `${prefix}-stat-${i + 1}` });
    if (i > 0) s.addShape(pres.shapes.LINE, { x: x + 0.25, y: y + i * rowH, w: w - 0.5, h: 0,
      line: { color: "E2E2E2", width: 0.75 }, objectName: `${prefix}-rule-${i}` });
  });
}
const ASPECT = {}, FIGPATH = {};
const INPUTDIR = path.join(__dirname, "figures", "inputs");
async function loadAspects() {
  for (const dir of [FIGDIR, INPUTDIR, path.join(__dirname, "figures", "deck")]) for (const f of fs.readdirSync(dir).filter((f) => f.endsWith(".png"))) {
    const m = await sharp(path.join(dir, f)).metadata(); ASPECT[f] = m.width / m.height; FIGPATH[f] = path.join(dir, f);
  }
  // notebook versions of the two ternaries (with their own titles), as requested
  for (const [k, f] of [["ternary_full", "02_ternary_alphaearth.png"], ["ternary_ghsl_full", "02b_ternary_ghsl.png"]]) {
    const full = path.join(__dirname, "..", "notebooks", "figures", "week20_kyle", f);
    const fm = await sharp(full).metadata(); ASPECT[k] = fm.width / fm.height; FIGPATH[k] = full;
  }
}
// figure on a white card, fitted without stretching; optional caption under it
function imageCard(s, file, x, y, w, h, alt, name, cap) {
  const capH = cap ? 0.5 : 0;
  card(s, x, y, w, h, `${name}-card`);
  const bw = w - 0.3, bh = h - 0.26 - capH, ar = ASPECT[file];
  if (!ar) throw new Error("missing figure " + file);
  let iw = bw, ih = bw / ar;
  if (ih > bh) { ih = bh; iw = bh * ar; }
  s.addImage({ path: FIGPATH[file], x: x + 0.15 + (bw - iw) / 2, y: y + 0.13 + (bh - ih) / 2, w: iw, h: ih, altText: alt, objectName: name });
  if (cap) s.addText(cap, { x: x + 0.2, y: y + h - capH - 0.06, w: w - 0.4, h: capH, fontSize: 12, italic: true,
    color: C.text2, valign: "middle", margin: 0, isTextBox: true, objectName: `${name}-caption` });
}
function draftChip(s) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 10.6, y: 1.8, w: 1.8, h: 0.42, rectRadius: 0.08, fill: { color: C.accent5 },
    line: { type: "none" }, objectName: "draft-chip" });
  s.addText("DRAFT", { x: 10.6, y: 1.8, w: 1.8, h: 0.42, fontSize: 14, bold: true, color: C.background1, align: "center",
    valign: "middle", margin: 0, charSpacing: 2, isTextBox: true, objectName: "draft-chip-text" });
}

// ---------- Sections ----------
const SECTIONS = [
  ["01", "The problem", "Problem", "What we want to map, and the bar we have to clear"],
  ["02", "Data and ground truth", "Data and ground truth", "Sources, sampling end to end, cities and boundaries, and what we predict"],
  ["03", "Experimental design", "Experimental design", "Train on nine cities, test on the tenth, and how the folds are built"],
  ["04", "Metrics", "Metrics", "How we score the class call and the predicted shares"],
  ["05", "Key takeaways", "Takeaways", "What the evidence supports, and what comes next"],
];
function divider(i) {
  const [num, title, section, sub] = SECTIONS[i];
  pres.addSection({ title: section });
  const s = pres.addSlide({ masterName: "SECTION", sectionTitle: section });
  s.addText(num, { placeholder: "num" }); s.addText(title, { placeholder: "title" }); s.addText(sub, { placeholder: "sub" });
  s.addNotes(`Section ${num}: ${title}. ${sub}.`);
  return section;
}

function buildTitle() {
  pres.addSection({ title: "Introduction" });
  const s = pres.addSlide({ masterName: "TITLE", sectionTitle: "Introduction" });
  s.addText("AlphaEarth", { placeholder: "wordmark" });
  s.addText("Building use from embeddings", { placeholder: "title" });
  s.addText("Residential vs non-residential at 10 m: ground truth, experimental design and metrics", { placeholder: "subtitle" });
  s.addText("AlphaEarth Embeddings Research", { placeholder: "team" });
  s.addText("November 2026", { placeholder: "meta" });
  s.addNotes("This deck lays out the problem, how the ground truth is built, how we test across cities, and how we score " +
    "the models, in that order, so each result later can be read against an explicit setup.");
}
function buildAgenda() {
  const s = pres.addSlide({ masterName: "TITLE_ONLY", sectionTitle: "Introduction" });
  s.addText("The story in five parts", { placeholder: "title" });
  const rowH = 0.82, y0 = 1.6;
  SECTIONS.forEach(([num, title, , sub], i) => {
    const y = y0 + i * rowH;
    card(s, 0.6, y, 12.1, rowH - 0.12, `agenda-row-${i + 1}`);
    s.addText(num, { x: 0.85, y, w: 0.8, h: rowH - 0.12, fontSize: 22, bold: true, color: C.accent1, valign: "middle", margin: 0, isTextBox: true, objectName: `agenda-num-${i + 1}` });
    s.addText(title, { x: 1.7, y, w: 3.9, h: rowH - 0.12, fontSize: 18, bold: true, color: C.text1, valign: "middle", margin: 0, isTextBox: true, objectName: `agenda-title-${i + 1}` });
    s.addText(sub, { x: 5.7, y, w: 6.8, h: rowH - 0.12, fontSize: 14, color: C.text2, valign: "middle", margin: 0, isTextBox: true, objectName: `agenda-sub-${i + 1}` });
  });
  s.addNotes("Problem first, then the data and ground truth, then the cross-city design, then the metrics for the class " +
    "call and for the predicted shares, and finally what the evidence supports.");
}

// Draft slide for a section still to build: planned content from the meeting brief
function draftSlide(section, title, planned, notes) {
  const s = pres.addSlide({ masterName: "TITLE_ONLY", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  card(s, 0.6, 1.6, 12.1, 4.3, "draft-card");
  draftChip(s);
  s.addText("Planned content", { x: 0.95, y: 1.85, w: 9.4, h: 0.4, fontSize: 18, bold: true, color: C.accent1, margin: 0, isTextBox: true, objectName: "draft-head" });
  s.addText(planned.map((t, j) => ({ text: t, options: { bullet: true, paraSpaceAfter: 12, breakLine: j < planned.length - 1 } })),
    { x: 0.95, y: 2.4, w: 11.4, h: 3.3, fontSize: 16, color: C.text1, valign: "top", margin: 0, isTextBox: true, objectName: "draft-list" });
  banner(s, "Status", "Structure agreed with Kyle; content to be built after the Data and ground truth section.", 6.2);
  s.addNotes(notes);
}

// ---------- 02 Data and ground truth ----------
async function buildSources(sec) {
  const s = pres.addSlide({ masterName: "TITLE_ONLY", sectionTitle: sec });
  s.addText("Three sources: features, labels and a baseline", { placeholder: "title" });
  const cards = [
    { role: "INPUT FEATURES", icon: FaSatellite, name: "AlphaEarth", by: "Google DeepMind · Satellite Embedding V1, 2024 layer",
      bullets: ["64 numbers per 10 m cell, learned from many satellite sensors", "Read on its own UTM grid in each study box", "The only input to the models in this deck"] },
    { role: "GROUND TRUTH", icon: FaBuilding, name: "Overture Maps", by: `Overture Maps Foundation · release ${D.release}`,
      bullets: ["Footprints with use tags, mostly from OpenStreetMap",
        "Use tags map to residential or non-residential",
        "No tag or an ambiguous one (garage, shed, parking …) = unknown"] },
    { role: "BASELINE", icon: FaCity, name: "GHSL", by: "EU Joint Research Centre · GHS-BUILT-S 2018, 10 m",
      bullets: ["Built-up share of each 10 m cell", "Its non-residential flag splits that share into the two classes", "Read on its own Mollweide grid; needs no training"] },
  ];
  const x0 = 0.6, cw = 3.83, gap = 0.3, y0 = 1.6, ch = 4.3;
  for (let i = 0; i < cards.length; i++) {
    const c = cards[i], x = x0 + i * (cw + gap);
    card(s, x, y0, cw, ch, `source-card-${i + 1}`);
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: x + 0.15, y: y0 + 0.15, w: cw - 0.3, h: 0.55, rectRadius: 0.08, fill: { color: C.accent4 }, line: { type: "none" }, objectName: `source-chip-${i + 1}` });
    s.addShape(pres.shapes.OVAL, { x: x + 0.27, y: y0 + 0.24, w: 0.37, h: 0.37, fill: { color: C.text1 }, line: { type: "none" }, objectName: `source-icon-bg-${i + 1}` });
    s.addImage({ data: await icon(c.icon, "FFFFFF"), x: x + 0.355, y: y0 + 0.325, w: 0.2, h: 0.2, altText: c.role.toLowerCase() + " icon", objectName: `source-icon-${i + 1}` });
    s.addText(c.role, { x: x + 0.78, y: y0 + 0.15, w: cw - 1.0, h: 0.55, fontSize: 16, bold: true, color: C.text1, valign: "middle", margin: 0, isTextBox: true, objectName: `source-role-${i + 1}` });
    s.addText(c.name, { x: x + 0.3, y: y0 + 0.95, w: cw - 0.6, h: 0.4, fontSize: 20, bold: true, color: C.accent1, valign: "top", margin: 0, isTextBox: true, objectName: `source-name-${i + 1}` });
    s.addText(c.by, { x: x + 0.3, y: y0 + 1.38, w: cw - 0.6, h: 0.48, fontSize: 12, color: C.text2, valign: "top", margin: 0, isTextBox: true, objectName: `source-by-${i + 1}` });
    s.addText(c.bullets.map((b, j) => ({ text: b, options: { bullet: true, paraSpaceAfter: 10, breakLine: j < c.bullets.length - 1 } })),
      { x: x + 0.3, y: y0 + 1.95, w: cw - 0.55, h: ch - 2.1, fontSize: 14, color: C.text1, valign: "top", margin: 0, isTextBox: true, objectName: `source-bullets-${i + 1}` });
  }
  banner(s, "Rule", "Unknown-use footprints are never counted as either class, and any cell they touch is left out.", 6.2);
  s.addNotes("Three sources. AlphaEarth is the only model input: a 64-number embedding per 10 m cell, 2024 layer, read on its " +
    `own UTM grid. Labels come from Overture ${D.release} building footprints; their OpenStreetMap use tags map to residential ` +
    `or non-residential through 31 classes plus ${D.n_extra_res + D.n_extra_nres} added in week 18. Footprints with no tag, or an ` +
    `ambiguous tag such as ${D.ambiguous.slice(0, 5).join(", ")}, are unknown. GHSL's GHS-BUILT-S 2018 built-up share, split by its ` +
    "non-residential flag, is the baseline, read on its own Mollweide grid. Unknown footprints are never treated as either class.");
}

function buildBoxes(sec) {
  const s = pres.addSlide({ masterName: "TITLE_ONLY", sectionTitle: sec });
  s.addText("Ten fixed boxes around dense cores, not city limits", { placeholder: "title" });
  const hdr = ["City", "Box (lon, lat)", "Area", "Footprints", "Tagged", "Scored"].map((t, i) => ({
    text: t, options: { bold: true, color: HEX.lt1, fill: { color: HEX.dk1 }, align: i < 2 ? "left" : "right" } }));
  const rows = D.boxes.map((b) => [
    { text: b.name, options: { bold: true, color: HEX.dk1 } },
    { text: `${b.bbox[0].toFixed(2)} to ${b.bbox[2].toFixed(2)}, ${b.bbox[1].toFixed(2)} to ${b.bbox[3].toFixed(2)}`, options: { color: HEX.dk2 } },
    { text: `${b.area_km2} km²`, options: { align: "right" } },
    { text: fmt(b.footprints), options: { align: "right" } },
    { text: `${Math.round(b.tagged_pct)}%`, options: { align: "right", bold: b.tagged_pct < 15, color: b.tagged_pct < 15 ? HEX.accent5 : HEX.dk1 } },
    { text: fmt(b.scored_cells), options: { align: "right" } },
  ]);
  card(s, 0.6, 1.55, 8.55, 4.5, "box-table-card");
  s.addTable([hdr, ...rows], { x: 0.75, y: 1.68, w: 8.25, colW: [1.35, 3.05, 0.85, 1.0, 0.95, 1.05], rowH: 0.385,
    fontSize: 11, fontFace: "Arial", color: HEX.dk1, border: { type: "solid", pt: 0.5, color: "E2E2E2" }, valign: "middle", margin: [0, 0.08, 0, 0.08],   // inches in pptxgenjs 3.12 table cells
    objectName: "box-table" });
  const areas = D.boxes.map((b) => b.area_km2), tags = D.boxes.map((b) => b.tagged_pct);
  statStack(s, 9.4, 1.55, 3.3, 4.5, [
    [`${Math.min(...areas)}–${Math.max(...areas)} km²`, "per box, drawn around each city's dense core"],
    ["Centroid rule", "a footprint belongs to a box when its centroid is inside the rectangle"],
    [`${Math.round(Math.min(...tags))}–${Math.round(Math.max(...tags))}%`, "of footprints carry a usable use tag (Tagged); amber: under 15%"],
  ], "box-stats");
  banner(s, "Boundary", "One lon/lat rectangle per city, not city proper or metro, in every experiment.", 6.3);
  s.addNotes("Kyle asked exactly which boundary we use. It is neither city proper nor the metro area. Each study box is a fixed " +
    "longitude/latitude rectangle (US_REGIONS in scripts/build_building_type_dataset.py) drawn around a dense urban core, " +
    `${Math.min(...areas)} to ${Math.max(...areas)} km². A footprint is in a box when its centroid falls inside. Tag coverage varies ` +
    `a lot: ${Math.round(Math.max(...tags))}% of footprints in Los Angeles carry a usable use tag, under 15% in Boston, Chicago, Houston, ` +
    "New York and San Francisco. Areas are measured in each box's UTM zone.");
}

// ---- The ground-truth flow, as on the canvas (presentation/canvas/gt_flow.html): one NYC window, six steps
const CANVAS_URL = "https://claude.ai/artifact/PaeX3r8w8fnmGBS4NhM9TQ";
const FLOWDIR = path.join(__dirname, "figures", "canvas_flow");
async function flowSlide(sec, title, steps, legend, notes) {
  const s = pres.addSlide({ masterName: "TITLE_ONLY", sectionTitle: sec });
  s.addText(title, { placeholder: "title" });
  const arrow = await icon(FaArrowRight, HEX.accent1);
  const cw = 3.85, gap = 0.275, y = 1.5, ch = 4.62, map = 2.9;
  steps.forEach(([k, head, count, body, file], i) => {
    const x = 0.6 + i * (cw + gap);
    card(s, x, y, cw, ch, `flow-card-${k}`);
    s.addShape(pres.shapes.OVAL, { x: x + 0.2, y: y + 0.18, w: 0.42, h: 0.42, fill: { color: C.text1 }, line: { type: "none" }, objectName: `flow-dot-${k}` });
    s.addText(String(k), { x: x + 0.2, y: y + 0.18, w: 0.42, h: 0.42, fontSize: 15, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: `flow-num-${k}` });
    s.addText(head, { x: x + 0.75, y: y + 0.18, w: cw - 0.95, h: 0.42, fontSize: 16, bold: true, color: C.text1, valign: "middle", margin: 0, isTextBox: true, objectName: `flow-head-${k}` });
    s.addText(count, { x: x + 0.22, y: y + 0.68, w: cw - 0.44, h: 0.36, fontSize: 16, bold: true, color: C.accent1, valign: "middle", margin: 0, isTextBox: true, objectName: `flow-count-${k}` });
    s.addText(body, { x: x + 0.22, y: y + 1.06, w: cw - 0.44, h: 0.46, fontSize: 12, color: C.text2, valign: "top", margin: 0, isTextBox: true, objectName: `flow-body-${k}` });
    s.addImage({ path: path.join(FLOWDIR, file), x: x + (cw - map) / 2, y: y + 1.6, w: map, h: map, altText: `Step ${k}, ${head}: NYC window map`, objectName: `flow-map-${k}` });
    if (i < 2) s.addImage({ data: arrow, x: x + cw + 0.03, y: y + ch / 2 - 0.1, w: 0.2, h: 0.2, altText: "next step", objectName: `flow-arrow-${k}` });
  });
  s.addText(legend, { x: 0.6, y: 6.17, w: 12.1, h: 0.3, fontSize: 12, color: C.text2, margin: 0, isTextBox: true, objectName: "flow-legend" });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 6.52, w: 12.1, h: 0.45, rectRadius: 0.08, fill: { color: C.text1 }, line: { type: "none" }, objectName: "flow-banner" });
  s.addText([
    { text: "Interactive", options: { bold: true, color: C.accent1 } },
    { text: "     Step through the same flow, hover any building or tile: ", options: { color: C.background1 } },
    { text: "ground-truth canvas", options: { color: C.accent4, underline: true, hyperlink: { url: CANVAS_URL, tooltip: "Ground truth flow canvas" } } },
  ], { x: 0.9, y: 6.52, w: 11.6, h: 0.45, fontSize: 14, valign: "middle", margin: 0, isTextBox: true, objectName: "flow-banner-text" });
  s.addNotes(notes);
}
async function buildFlow(sec) {
  const F = D.funnel, Sc = D.scores;
  await flowSlide(sec, `From ${M(F.footprints)} footprints to ${K(F.kept)} balanced buildings`, [
    [1, "Label", `${fmt(F.labelled)} buildings`, `use tag → residential or non-residential; no or ambiguous tag = unknown`, "step1_label.png"],
    [2, "Filter", `${fmt(F.usable)} scorable`, "an AlphaEarth and a GHSL 10 m cell centre lie inside; grey = dropped", "step2_filter.png"],
    [3, "Area 1:1", `${fmt(F.kept)} kept`, `larger class shuffled (seed ${D.seed}) until its area matches; hatched = cut`, "step3_area.png"],
  ], "One 400 m NYC window · teal residential · amber non-residential · hatched unknown (1) or cut (3) · grey dropped · counts: all ten boxes",
  `The same flow as the ground-truth canvas, shown on one 400 m window in New York; the counts are for all ten study boxes. ` +
  `Step 1: ${fmt(F.footprints)} Overture footprints have their centroid in a box; ${fmt(F.labelled)} carry a use tag that maps to ` +
  `residential (${fmt(F.labelled_res)}) or non-residential (${fmt(F.labelled_nres)}); the hatched ones have no tag or an ambiguous tag and are unknown. ` +
  `Step 2: a footprint stays only when both an AlphaEarth and a GHSL 10 m cell centre lie inside it, so both products can be scored; ` +
  `${fmt(F.usable)} pass, the grey ones are dropped. Step 3: in each box the class with more footprint area is shuffled and kept until ` +
  `its area reaches the other's: ${fmt(F.kept)} buildings, ${F.kept_area_km2_each} km² per class. Here the hatched residential buildings are the ones cut.`);
  await flowSlide(sec, `From kept buildings to ${M(F.cells_scored)} scored 10 m cells`, [
    [4, "Tiles", `${fmt(F.cells_in_scope)} · ${fmt(F.ghsl_cells_in_scope)}`, "AE · GHSL cells with centre in a kept footprint; hatched = touches unknown", "step4_tiles.png"],
    [5, "Tiles 1:1", `${fmt(F.cells_scored)} · ${fmt(F.ghsl_cells_scored)}`, "AE · GHSL; equal res and non-res cells per box; faint = not drawn", "step5_tbal.png"],
    [6, "Count right", `${pct(Sc.ae_right3)} · ${pct(Sc.ghsl_right3)}`, "AE · GHSL cells right; blue = AlphaEarth right, hatched = wrong", "step6_right.png"],
  ], "AlphaEarth grid · cell colour = truth class · white outlines = kept buildings · each product is scored on its own grid",
  `Each grid on its own: an AlphaEarth or GHSL 10 m cell counts when its centre lies in a kept footprint. Its truth is the share of the cell ` +
  `each class covers; the class is the larger share, or empty under ${Math.round(D.share_max * 100)}%. Cells touching any unknown footprint are left out ` +
  `(hatched): ${fmt(F.cells_unknown)} on the AlphaEarth grid. In scope: ${fmt(F.cells_in_scope)} AlphaEarth and ${fmt(F.ghsl_cells_in_scope)} GHSL cells. ` +
  `Step 5 balances residential and non-residential cells 1:1 per box and grid: ${fmt(F.cells_scored)} AlphaEarth and ${fmt(F.ghsl_cells_scored)} GHSL cells ` +
  `are scored. Step 6 previews the result: AlphaEarth (XGBoost, trained on the other nine boxes) gets ${pct(Sc.ae_right3)} right, GHSL ${pct(Sc.ghsl_right3)}. ` +
  `Cells never pair up across grids; only counts are compared. The metrics section explains the scoring.`);
}

function buildTarget(sec) {
  const s = pres.addSlide({ masterName: "TITLE_ONLY", sectionTitle: sec });
  const P = D.composition;
  s.addText(`Two shares per cell; only ${pct(P.mixed)} contain both uses`, { placeholder: "title" });
  card(s, 0.6, 1.55, 4.4, 4.5, "target-def-card");
  const defs = [
    ["Residential share", "area of residential footprints inside the 10 m cell ÷ cell area"],
    ["Non-residential share", "the same for non-residential footprints"],
    ["Empty part", "the rest of the cell: yard, street, gap between buildings"],
    ["Class", `empty if the two shares add to under ${Math.round(D.share_max * 100)}%, otherwise the larger share`],
  ];
  defs.forEach(([h, b], i) => s.addText([
    { text: h, options: { bold: true, fontSize: 16, color: i === 3 ? C.accent1 : C.text1, breakLine: true } },
    { text: b, options: { fontSize: 14, color: C.text2 } },
  ], { x: 0.9, y: 1.8 + i * 1.0, w: 3.85, h: 0.95, valign: "top", margin: 0, paraSpaceAfter: 3, isTextBox: true, objectName: `target-def-${i + 1}` }));
  imageCard(s, "01_cell_composition.png", 5.25, 1.55, 7.45, 4.5,
    `Share of scored cells by composition: residential edge ${pct(P.res_edge)}, non-residential full ${pct(P.nres_full)}, non-residential edge ${pct(P.nres_edge)}, residential full ${pct(P.res_full)}, mixed ${pct(P.mixed)}`,
    "target-fig", `Share of ${fmt(D.funnel.cells_scored)} scored cells by what covers them`);
  banner(s, "Mixed", "A mixed cell straddles the wall between two buildings of different use.", 6.3);
  s.addNotes(`The target for every cell is two numbers: the residential share and the non-residential share of its area. The class ` +
    `follows from them: empty under ${Math.round(D.share_max * 100)}% total, otherwise the larger share. Only ${pct(P.mixed, 2)} of scored ` +
    `cells contain both: ${pct(P.mixed_edge)} with an empty part and ${pct(P.mixed_full)} fully covered. They straddle a wall between two ` +
    "labelled buildings of different use; Overture gives each building a single use, so this is not mixed-use buildings. " +
    `Mixing with empty ground is common: ${pct(P.has_empty_part)} of cells are building edges.`);
}

function buildDistribution(sec) {
  const s = pres.addSlide({ masterName: "TITLE_ONLY", sectionTitle: sec });
  const P = D.composition, nyc = D.boxes.find((b) => b.key === "NYC_NE"), phx = D.boxes.find((b) => b.key === "Phoenix_SW");
  s.addText("Cells sit on class–empty edges, not between classes", { placeholder: "title" });
  imageCard(s, "ternary_full", 0.6, 1.5, 5.95, 4.65,
    "Ternary density of scored cells on the AlphaEarth grid: mass on the residential–empty and non-residential–empty edges, almost none on the residential–non-residential edge", "dist-fig-ae");
  imageCard(s, "ternary_ghsl_full", 6.75, 1.5, 5.95, 4.65,
    "The same ternary on the GHSL grid: the same pattern", "dist-fig-ghsl");
  banner(s, "Both grids", `${pct(P.has_empty_part, 1)} of cells are building edges; ${pct(P.mixed, 2)} mixed (New York ${nyc.mixed_pct.toFixed(1)}%, Phoenix ${phx.mixed_pct.toFixed(2)}%).`, 6.3);
  s.addNotes("Kyle asked for the distribution of residential vs non-residential shares per cell. Each point in the triangle is " +
    "a cell placed by its residential, non-residential and empty share; darker means more cells. Almost all cells sit on the two " +
    `edges that run from a class to empty: building edges, ${pct(P.has_empty_part)} of cells. The base, residential with ` +
    `non-residential, is nearly bare: ${pct(P.mixed, 2)}. New York has the most mixed cells, ${nyc.mixed_pct}%, Phoenix the fewest. ` +
    "Fully empty cells never enter because a cell is sampled only when its centre is inside a labelled footprint. The GHSL grid " +
    "looks the same (backup figure 02b).");
}

function buildBalancing(sec) {
  const s = pres.addSlide({ masterName: "TITLE_ONLY", sectionTitle: sec });
  const Bl = D.balancing;
  s.addText("Balancing by area gives each class half the cells", { placeholder: "title" });
  imageCard(s, "05_count_vs_area_balancing.png", 0.6, 1.55, 8.3, 4.5,
    `Non-residential share of cells per box: ${pct(Bl.count_nres_share_min, 0)}–${pct(Bl.count_nres_share_max, 0)} when balancing by building count, 50% when balancing by area`, "bal-fig");
  statStack(s, 9.15, 1.55, 3.55, 4.5, [
    [`${Math.round(Bl.median_area_nres)} vs ${Math.round(Bl.median_area_res)} m²`, "median footprint, non-residential vs residential"],
    [`${pct(Bl.count_nres_share_min, 0)}–${pct(Bl.count_nres_share_max, 0)}`, "non-residential share of cells if we matched building counts"],
    ["50%", "with equal footprint area per class in every box"],
  ], "bal-stats");
  banner(s, "Two steps", `Equal footprint area per class per box, then equal cells per class per box (seed ${D.seed}).`, 6.3);
  s.addNotes("Our first balancing matched building counts. Non-residential footprints are much larger, median " +
    `${Math.round(Bl.median_area_nres)} m² against ${Math.round(Bl.median_area_res)} m², and a building yields roughly one cell per 100 m², ` +
    `so matching counts gave non-residential ${pct(Bl.count_nres_share_min, 0)} to ${pct(Bl.count_nres_share_max, 0)} of the cells in every ` +
    "box. That explained the earlier oddity of non-residential cells outnumbering residential ones. We now balance by area: in each " +
    "box the class with more footprint area is shuffled and kept until its area reaches the other class's; then the cells are " +
    "balanced 1:1 per box.");
}

function buildCorrelation(sec) {
  const s = pres.addSlide({ masterName: "TITLE_ONLY", sectionTitle: sec });
  const Cn = D.concentration;
  s.addText(`10% of non-residential buildings give ${pct(Cn.nres.top10_share, 0)} of cells`, { placeholder: "title" });
  imageCard(s, "06_cell_concentration.png", 0.6, 1.55, 8.3, 4.5,
    `Cumulative share of scored cells by building, largest first: top 10% of buildings give ${pct(Cn.nres.top10_share, 0)} of non-residential and ${pct(Cn.res.top10_share, 0)} of residential cells`, "corr-fig");
  statStack(s, 9.15, 1.55, 3.55, 4.5, [
    [`${Cn.nres.median_cells} vs ${Cn.res.median_cells}`, "median cells per building, non-residential vs residential"],
    [`${K(Cn.nres.buildings)} vs ${K(Cn.res.buildings)}`, "buildings behind each class's cells"],
    [`${fmt(Math.round(Cn.nres.kish))} vs ${fmt(Math.round(Cn.res.kish))}`, "effective independent buildings (Kish)"],
  ], "corr-stats");
  banner(s, "Our answer", "Same-building cells are correlated, so we never test in a city we trained on.", 6.3);
  s.addNotes("Kyle's concern: a few large non-residential buildings supply many cells, residential cells come from many small " +
    `buildings. True: non-residential cells come from ${fmt(Cn.nres.buildings)} buildings, median ${Cn.nres.median_cells} cells each and up ` +
    `to ${fmt(Cn.nres.max_cells)}; residential from ${fmt(Cn.res.buildings)}, median ${Cn.res.median_cells}. The largest 10% of non-residential ` +
    `buildings give ${pct(Cn.nres.top10_share, 0)} of non-residential cells. The effective number of independent buildings is about ` +
    `${fmt(Math.round(Cn.nres.kish))} non-residential against ${fmt(Math.round(Cn.res.kish))} residential. Nearby, same-building cells ` +
    "would flatter a within-city test, which is why every reported score holds out a whole city. The experimental design section " +
    "quantifies how much that matters.");
}

function buildUrbanisation(sec) {
  const s = pres.addSlide({ masterName: "TITLE_ONLY", sectionTitle: sec });
  const sc = (c) => SM.pooled.find((r) => r.stage === "scored" && r.cls === c);
  const res = sc("res"), nres = sc("nres");
  const NAME = Object.fromEntries(D.boxes.map((b) => [b.key, b.name]));
  const pb = [...SM.per_box].sort((a, b) => b.res_urban_centre - a.res_urban_centre);   // bar charts list bottom-up: lowest at the top
  const atl = SM.per_box.find((r) => r.box === "Atlanta_SE");
  const others = SM.per_box.filter((r) => r.box !== "Atlanta_SE").map((r) => Math.abs(r.gap_urban_centre_pts));
  s.addText(`${pct(Math.min(res["urban centre"], nres["urban centre"]), 0)}+ of both classes sit in urban centres`, { placeholder: "title" });
  imageCard(s, "urban_by_box.png", 0.6, 1.55, 8.3, 4.5,
    `Share of scored cells in urban centres per box: 95-100% for both classes except Atlanta, residential ${pct(atl.res_urban_centre)} vs non-residential ${pct(atl.nres_urban_centre)}`, "urban-fig");
  statStack(s, 9.15, 1.55, 3.55, 4.5, [
    [`${pct(res["urban centre"])} · ${pct(nres["urban centre"])}`, "of residential · non-residential cells in urban centres"],
    [`${atl.gap_urban_centre_pts.toFixed(1)} pts`, `gap in Atlanta, where ${pct(atl.res_urban_cluster, 0)} of residential cells are suburban`],
    [`≤ ${Math.max(...others).toFixed(1)} pts`, "gap in every other box (Phoenix the largest)"],
  ], "urban-stats");
  banner(s, "Limitation", "Not balanced on urbanisation, but matched; results describe urban cores, not suburbs.", 6.3);
  s.addNotes("Kyle: did we balance on degree of urbanisation? No. Balancing is per box and class only. We checked the result " +
    "against GHS-SMOD (2025 epoch, 1 km): " + pct(res["urban centre"]) + " of residential and " + pct(nres["urban centre"]) + " of " +
    "non-residential scored cells fall in urban centres, so the two classes are already matched and a model cannot learn " +
    "urban versus rural as a proxy for use. Area balancing did not shift the mix. The exception is Atlanta, where " +
    pct(atl.res_urban_cluster, 0) + " of residential cells sit in suburban urban clusters against " + pct(atl.nres_urban_cluster, 0) +
    " of non-residential, a " + atl.gap_urban_centre_pts.toFixed(1) + "-point gap. Note GHS-SMOD is built from resident population, " +
    "so low-population industrial zones can read as rural, as in Phoenix. The real limitation is coverage: the boxes are urban " +
    "cores, so the results say nothing about suburban or rural areas.");
}

async function buildTask(sec) {
  const s = pres.addSlide({ masterName: "TITLE_ONLY", sectionTitle: sec });
  s.addText("Both: two predicted shares, then the same class rule", { placeholder: "title" });
  const arrow = await icon(FaArrowRight, HEX.accent1);
  const boxes = [
    ["Input", "AlphaEarth embedding of the 10 m cell", "64 numbers"],
    ["Model", "Regression, trained on nine cities", "e.g. ridge, PLS, XGBoost"],
    ["Output", "Residential share and non-residential share", "two numbers, 0 to 1"],
    ["Class", `Empty if the shares add to under ${Math.round(D.share_max * 100)}%, else the larger`, "same rule as the truth"],
  ];
  const bw = 2.7, gap = 0.43, y = 1.6, bh = 1.95;
  boxes.forEach(([k, h, sub], i) => {
    const x = 0.6 + i * (bw + gap);
    card(s, x, y, bw, bh, `task-box-${i + 1}`, i === 3 ? HEX.accent4 : undefined);
    s.addText([
      { text: k.toUpperCase(), options: { fontSize: 12, bold: true, color: C.accent1, charSpacing: 1, breakLine: true } },
      { text: h, options: { fontSize: 15, bold: true, color: C.text1, breakLine: true } },
      { text: sub, options: { fontSize: 12, color: C.text2 } },
    ], { x: x + 0.22, y: y + 0.15, w: bw - 0.44, h: bh - 0.3, valign: "top", margin: 0, paraSpaceAfter: 4, isTextBox: true, objectName: `task-text-${i + 1}` });
    if (i < 3) s.addImage({ data: arrow, x: x + bw + 0.1, y: y + bh / 2 - 0.11, w: 0.22, h: 0.22, altText: "then", objectName: `task-arrow-${i + 1}` });
  });
  const cols = [
    ["Regression view", "How close are the predicted shares?", ["Mean absolute error of the two shares, per cell", "Reported per class and per held-out city"]],
    ["Classification view", "Is the class call right?", ["Share of cells with the right class (with and without empty)", "Confusion matrix and per-class F1"]],
  ];
  cols.forEach(([h, q, items], i) => {
    const x = 0.6 + i * 6.15;
    card(s, x, 3.8, 5.95, 2.25, `task-view-${i + 1}`);
    s.addText(h, { x: x + 0.3, y: 3.95, w: 5.4, h: 0.4, fontSize: 18, bold: true, color: C.accent1, margin: 0, isTextBox: true, objectName: `task-view-head-${i + 1}` });
    s.addText(q, { x: x + 0.3, y: 4.37, w: 5.4, h: 0.35, fontSize: 14, italic: true, color: C.text2, margin: 0, isTextBox: true, objectName: `task-view-q-${i + 1}` });
    s.addText(items.map((t, j) => ({ text: t, options: { bullet: true, paraSpaceAfter: 8, breakLine: j < items.length - 1 } })),
      { x: x + 0.3, y: 4.8, w: 5.4, h: 1.15, fontSize: 14, color: C.text1, valign: "top", margin: 0, isTextBox: true, objectName: `task-view-list-${i + 1}` });
  });
  banner(s, "One model", "Class metrics come from the regression output; GHSL goes through the same rule.", 6.3);
  s.addNotes("Kyle asked whether this is classification, regression or both. Both, from one model. The model regresses the two " +
    "shares of each cell from its AlphaEarth embedding. The class is derived with exactly the rule used for the truth: empty " +
    `if the two shares add to under ${Math.round(D.share_max * 100)}%, otherwise whichever share is larger. So we can report regression ` +
    "metrics (mean absolute error of the shares) and classification metrics (share right, F1, confusion) on the same cells. GHSL " +
    "gives a built-up share and a non-residential flag, which yields the same two shares, so it goes through the identical rule.");
}

// ---------- 03 Experimental design (week 20: 3-way balanced cells, leave one box out, AlphaEarth-only regression) ----------
const W = D.week20;
function buildLoro(sec) {
  const s = pres.addSlide({ masterName: "TITLE_ONLY", sectionTitle: sec });
  s.addText("Every score comes from a city the model never saw", { placeholder: "title" });
  card(s, 0.6, 1.55, 8.3, 4.5, "loro-card");
  const names = W.per_box.map((b) => b.name), n = names.length, sq = 0.3, step = 0.37, gx = 2.95, gy = 2.05;
  s.addText("Study boxes →", { x: gx, y: 1.68, w: n * step, h: 0.3, fontSize: 12, color: C.text2, margin: 0, isTextBox: true, objectName: "loro-axis" });
  names.forEach((nm, f) => {
    const y = gy + f * step;
    s.addText([{ text: `Fold ${f + 1}  `, options: { color: C.text2 } }, { text: nm, options: { bold: true, color: C.text1 } }],
      { x: 0.85, y, w: 2.05, h: sq, fontSize: 11, valign: "middle", margin: 0, isTextBox: true, objectName: `loro-label-${f + 1}` });
    for (let b = 0; b < n; b++) {
      s.addShape(pres.shapes.RECTANGLE, { x: gx + b * step, y, w: sq, h: sq, fill: { color: b === f ? C.accent1 : "C9D0D7" },
        line: { type: "none" }, objectName: `loro-cell-${f + 1}-${b + 1}` });
    }
  });
  const lx = gx + n * step + 0.35;
  [[C.accent1, "Scored: the held-out box"], ["C9D0D7", "Trains the model: the other nine"]].forEach(([col, t], i) => {
    s.addShape(pres.shapes.RECTANGLE, { x: lx, y: 2.1 + i * 0.5, w: 0.26, h: 0.26, fill: { color: col }, line: { type: "none" }, objectName: `loro-key-${i + 1}` });
    s.addText(t, { x: lx + 0.38, y: 2.04 + i * 0.5, w: 1.75, h: 0.4, fontSize: 12, color: C.text1, valign: "middle", margin: 0, isTextBox: true, objectName: `loro-key-text-${i + 1}` });
  });
  statStack(s, 9.15, 1.55, 3.55, 4.5, [
    ["10 folds", "one per US study box; every box is scored exactly once"],
    ["9 boxes", "train each model; the tenth is only predicted"],
    ["0 cells", "from the test city are seen in training"],
  ], "loro-stats");
  banner(s, "Baseline", "GHSL needs no training: it is read directly on each held-out box.", 6.3);
  s.addNotes("The cross-domain setup. Ten folds, one per study box. In each fold every model is trained on the balanced cells of the " +
    "other nine boxes and predicts the held-out box, so every reported number comes from a city the model has never seen. Each " +
    "box is scored exactly once, and scores are pooled over the ten held-out boxes and also reported per box. The folds are identical " +
    "for every model. GHSL is a fixed global product with no training step, so it is simply read on each held-out box.");
}

function buildWhyCities(sec) {
  const s = pres.addSlide({ masterName: "TITLE_ONLY", sectionTitle: sec });
  const sp = Object.fromEntries((D.splits || []).map((r) => [r.split, r]));
  const rnd = sp["within box, random cells"], grp = sp["within box, grouped by building"], blk = sp["within box, 500 m blocks"], lo = sp["leave one box out (canvas)"];
  const gap = 100 * (rnd.right_with_empty - lo.right_with_empty);
  s.addText(`A within-city split would flatter the score by ${gap.toFixed(0)} points`, { placeholder: "title" });
  imageCard(s, "07_split_comparison.png", 0.6, 1.55, 8.3, 4.5,
    `Share of cells right by split: random cells ${pct(rnd.right_with_empty)}, no shared building ${pct(grp.right_with_empty)}, 500 m blocks ${pct(blk.right_with_empty)}, leave one box out ${pct(lo.right_with_empty)}`, "why-fig");
  statStack(s, 9.15, 1.55, 3.55, 4.5, [
    [pct(rnd.right_with_empty), "random cells within one box: neighbours of the same building on both sides"],
    [`−${(100 * (rnd.right_with_empty - grp.right_with_empty)).toFixed(1)} pts`, "when no building is shared between train and test"],
    [`−${(100 * (blk.right_with_empty - lo.right_with_empty)).toFixed(1)} pts`, "when the whole city is held out, as we report"],
  ], "why-stats");
  banner(s, "Test run", "Week-18 cells, XGBoost on the embedding; within-box models train on 80% of one box.", 6.3);
  s.addNotes("Kyle's concern was correlated samples: cells from the same building or street on both sides of a split would let the " +
    `model memorise. We measured it with the same model and cells. A random cell split inside one box scores ${pct(rnd.right_with_empty)}; ` +
    `keeping each building on one side drops it to ${pct(grp.right_with_empty)}; 500 m spatial blocks give ${pct(blk.right_with_empty)}. ` +
    `Holding out the whole city, our design, gives ${pct(lo.right_with_empty)}. So sharing a building is worth about ` +
    `${(100 * (rnd.right_with_empty - grp.right_with_empty)).toFixed(0)} points and a new city costs about ` +
    `${(100 * (blk.right_with_empty - lo.right_with_empty)).toFixed(0)} more. Caveat: the within-box models train on 80% of one box ` +
    "while leave-one-box-out trains on nine, so the last gap mixes city shift and training size. This test used the week-18 cells " +
    "(residential and non-residential only).");
}

function buildTrainData(sec) {
  const s = pres.addSlide({ masterName: "TITLE_ONLY", sectionTitle: sec });
  s.addText("Three equal classes per box, empty ground included", { placeholder: "title" });
  const pb = [...W.per_box].sort((a, b) => a.cells_per_class - b.cells_per_class);
  imageCard(s, "cells_per_box_w20.png", 0.6, 1.55, 6.6, 4.5,
    "Cells per class per box, from " + fmt(pb[0].cells_per_class) + " in " + pb[0].name + " to " + fmt(pb[pb.length - 1].cells_per_class) + " in " + pb[pb.length - 1].name, "train-fig");
  const cls = [
    [HEX.accent1, "Residential", "cells with their centre in a kept residential footprint (data section)"],
    [HEX.accent5, "Non-residential", "the same for kept non-residential footprints"],
    [HEX.accent6, "Empty", `random cells anywhere in the box with under ${Math.round(D.share_max * 100)}% building cover and no unknown footprint; ${pct(W.empty_accepted / W.empty_tried, 0)} of draws qualify`],
  ];
  cls.forEach(([col, h, b], i) => {
    const y = 1.55 + i * 1.53;
    card(s, 7.45, y, 5.25, 1.38, `train-class-${i + 1}`);
    s.addShape(pres.shapes.OVAL, { x: 7.7, y: y + 0.25, w: 0.24, h: 0.24, fill: { color: col }, line: { type: "none" }, objectName: `train-dot-${i + 1}` });
    s.addText([{ text: h, options: { bold: true, fontSize: 16, color: C.text1, breakLine: true } }, { text: b, options: { fontSize: 13, color: C.text2 } }],
      { x: 8.1, y: y + 0.15, w: 4.4, h: 1.1, valign: "top", margin: 0, paraSpaceAfter: 3, isTextBox: true, objectName: `train-text-${i + 1}` });
  });
  banner(s, "Balanced", `${M(W.cells_total)} cells, ${K(W.cells_per_class)} per class; the held-out box is scored on its own equal classes.`, 6.3);
  s.addNotes(`The latest design (week 20) adds a third class. In every box the residential and non-residential cells are the balanced ` +
    `cells from the data section; to them we add the same number of empty cells, drawn at random from anywhere in the box. An empty cell ` +
    `must have under ${Math.round(D.share_max * 100)}% labelled-building cover and touch no unknown or out-of-box footprint; ` +
    `${pct(W.empty_accepted / W.empty_tried, 0)} of random draws qualify. Training uses the three equal classes of nine boxes, and the held-out ` +
    `box is scored on its own three equal classes: ${fmt(W.cells_total)} cells in total, ${fmt(W.cells_per_class)} per class. GHSL is ` +
    `scored on its own grid with empty cells drawn the same way (${fmt(W.ghsl_cells_total)} cells).`);
}

// The two input slides show real inputs (presentation/make_input_examples.py): an actual NYC building cell and an actual empty cell
const EX = JSON.parse(fs.readFileSync(path.join(INPUTDIR, "inputs_examples.json"), "utf8"));
function buildInputsBuildings(sec) {
  const W9 = D.week19, s = pres.addSlide({ masterName: "TITLE_ONLY", sectionTitle: sec });
  s.addText("Without empty cells: embedding plus building cues", { placeholder: "title" });
  imageCard(s, "inputs_buildings.png", 0.6, 1.45, 8.75, 4.7,
    "One real non-residential building cell in the NYC canvas window: its label raster with 50, 100 and 200 m rings, embedding, Sentinel-2 cue window, its 64 embedding values, and per-pixel brightness, blue dominance, NDVI and luminance inside the cue window",
    "inputs-fig");
  statStack(s, 9.55, 1.45, 3.15, 4.7, [
    [`${64 + 384 + W9.img.length + W9.shape.length + 3} numbers`, `embedding 64 + rings 384 + ${W9.img.length} Sentinel-2 cues + ${W9.shape.length} shape + score + 2 flags`],
    [`${EX.chip_m[0]} × ${EX.chip_m[1]} m`, "cue window here: the building's bounding box, at least 160 m square"],
    [`${M(W9.cells)} · ${W9.n_reg}`, "building cells · regression models (week 19)"],
  ], "inputs-stats");
  banner(s, "Fair here", "Every cell has a building, so its cues describe it rather than reveal the class.", 6.3);
  s.addNotes("Week 19, residential versus non-residential regression. This is one real cell in the canvas window, on a non-residential " +
    `building of ${fmt(Math.round(EX.area))} m². Top row: the Overture labels rasterised on the AlphaEarth 10 m grid with the 50, 100 and 200 m rings ` +
    "whose embedding mean and spread are inputs; the embedding itself, shown as its first three principal components; the Sentinel-2 " +
    "summer-2018 mosaic with the footprint and the dashed window the cues are read from; and the cell's actual 64 embedding values. " +
    "Bottom row: the four Sentinel-2 cues computed pixel by pixel inside that window; the number under each is the window average, which is " +
    `exactly what the model received (the script asserts this against the stored inputs). The window is the building's bounding box; when that ` +
    `is under 80 m on a side, as here, it is padded to a ${EX.chip_m[0]} m square. Shape: compactness ${EX.compactness.toFixed(2)}; GHSL-style score ` +
    `${EX.score.toFixed(2)}. In all, ${64 + 384 + W9.img.length + W9.shape.length + 3} numbers per cell for the tabular models; the CNN and ViT read ` +
    `a 16 by 16 embedding patch with the footprint mask instead. ${W9.n_reg} regression models ran on ${fmt(W9.cells)} building cells.`);
}

function buildInputsEmpty(sec) {
  const s = pres.addSlide({ masterName: "TITLE_ONLY", sectionTitle: sec });
  s.addText("With empty cells: the embedding only", { placeholder: "title" });
  imageCard(s, "inputs_empty.png", 0.6, 1.45, 12.1, 3.6,
    "One real empty cell from the week-20 run next to the NYC canvas window: label raster with rings, embedding, Sentinel-2 context and its 64 embedding values",
    "inputs-empty-fig");
  [["USED", C.accent1, "448 numbers: the cell's embedding (64) and its mean and spread in the three rings (384)"],
   ["LEFT OUT", C.accent5, "Sentinel-2 cues, footprint shape and footprint masks: an empty cell has none of them"]].forEach(([k, col, t], i) => {
    const x = 0.6 + i * 6.15;
    card(s, x, 5.2, 5.95, 0.95, `inputs-empty-card-${i + 1}`);
    s.addText([{ text: k + "   ", options: { bold: true, color: col, charSpacing: 1 } }, { text: t, options: { color: C.text1 } }],
      { x: x + 0.25, y: 5.2, w: 5.5, h: 0.95, fontSize: 13, valign: "middle", margin: 0, isTextBox: true, objectName: `inputs-empty-text-${i + 1}` });
  });
  banner(s, "Why", "Building inputs exist only for building cells, so they would reveal the class.", 6.3);
  s.addNotes(`Week 20 adds empty cells. This is a real empty cell from that run, ${Math.round(EX.empty_dist_m)} m from the canvas window, with ` +
    `${(100 * EX.empty_cover).toFixed(1)}% building cover. It has an embedding and ring statistics like any other cell, shown here with its actual 64 ` +
    "values. It has no footprint, so there is no cue window, no Sentinel-2 cues and no shape. If we kept those inputs, they would be missing " +
    "exactly for the empty class and the model would learn 'no building means empty' instead of reading the image. So the week-20 models " +
    "use the 448 embedding numbers only; the Sentinel-2 panel here is context, not an input.");
}

function buildModels(sec) {
  const s = pres.addSlide({ masterName: "TITLE_ONLY", sectionTitle: sec });
  s.addText("With empty cells: seven models against GHSL", { placeholder: "title" });
  const rows = [
    ["Ridge", "Embedding (64)", "α = 1"],
    ["PLS", "Embedding (64)", "12 components"],
    ["XGBoost, joint", "Embedding (64)", "300 trees, both shares in one model"],
    ["XGBoost", "Embedding (64)", "300 trees per share"],
    ["Ridge", "Embedding + rings (448)", "α = 10"],
    ["XGBoost", "Embedding + rings (448)", "300 trees per share"],
    ["XGBoost, scaled", "Embedding + rings (448)", "1,800 trees, slower learning (0.025)"],
  ];
  if (Object.keys(W.trials).length !== rows.length) throw new Error("week-20 trial count changed: " + Object.keys(W.trials).length);
  const hdr = ["Model", "Inputs", "Settings"].map((t) => ({ text: t, options: { bold: true, color: HEX.lt1, fill: { color: HEX.dk1 } } }));
  const body = rows.map((r) => r.map((t, j) => ({ text: t, options: { bold: j === 0, color: j === 0 ? HEX.dk1 : HEX.dk2 } })));
  body.push(["GHSL (baseline)", "Built-up share and NRES flag", "no training; its own 10 m grid"].map((t, j) => ({
    text: t, options: { bold: j === 0, color: j === 0 ? HEX.accent1 : HEX.dk2, fill: { color: HEX.accent4 } } })));
  card(s, 0.6, 1.55, 8.3, 4.5, "models-card");
  s.addTable([hdr, ...body], { x: 0.75, y: 1.7, w: 8.0, colW: [1.9, 2.55, 3.55], rowH: 0.45, fontSize: 12, fontFace: "Arial",
    border: { type: "solid", pt: 0.5, color: "E2E2E2" }, valign: "middle", margin: [0, 0.08, 0, 0.08], objectName: "models-table" });
  statStack(s, 9.15, 1.55, 3.55, 4.5, [
    ["2 shares", "every model predicts the residential and non-residential share of each cell"],
    ["Same folds", "same cells, same seed (42); inputs standardised on the nine training boxes"],
    ["Same rule", "class and scores derived identically for GHSL and every model"],
  ], "models-stats");
  banner(s, "Next", "How the class call and the shares are scored, then the results by model.", 6.3);
  s.addNotes("Seven regression models, all trained on the same ten folds with the same seed: ridge and PLS as linear baselines, and " +
    "XGBoost in three variants, on the embedding alone and with the neighbourhood rings. Settings follow the earlier weeks' scripts. " +
    "Every model predicts the two shares; inputs are standardised on the training boxes only. GHSL is the baseline: its built-up share, " +
    "split by its non-residential flag, gives the same two shares, read on its own 10 m grid with no training. The metrics section " +
    "defines the scores and shows results by model.");
}

// ---------- 04 Metrics: classification and regression (weeks 19 and 20, against GHSL) ----------
const MT = D.metrics, CLS = { res: "Residential", nres: "Non-residential", empty: "Empty" };
function subDivider(num, title, section, sub) {
  pres.addSection({ title: section });
  const s = pres.addSlide({ masterName: "SECTION", sectionTitle: section });
  s.addText(num, { placeholder: "num" }); s.addText(title, { placeholder: "title" }); s.addText(sub, { placeholder: "sub" });
  s.addNotes(`${num} ${title}: ${sub}`);
  return section;
}
const role = (k, best) => (k === best ? "best" : "other");

function buildClassHow(sec) {
  const s = pres.addSlide({ masterName: "TITLE_ONLY", sectionTitle: sec });
  s.addText("The class call follows from the two predicted shares", { placeholder: "title" });
  const ex = MT.examples, cut = Math.round(D.share_max * 100);
  const cases = [
    ["The building cell (slide 19)", ex.building, "Non-residential, 100% covered"],
    ["The empty cell (slide 21)", ex.empty, "Empty, 0% covered"],
  ];
  cases.forEach(([head, e, truthTxt], i) => {
    const x = 0.6 + i * 6.15, ok = e.pred === e.tc;
    card(s, x, 1.5, 5.95, 3.0, `class-ex-${i + 1}`);
    s.addText(head, { x: x + 0.3, y: 1.65, w: 3.8, h: 0.38, fontSize: 16, bold: true, color: C.text1, margin: 0, isTextBox: true, objectName: `class-ex-head-${i + 1}` });
    const lines = [
      ["Predicted", `residential ${e.pr.toFixed(2)} · non-residential ${e.pn.toFixed(2)}`],
      ["Rule", `${(e.pr + e.pn).toFixed(2)} ≥ 0.${cut}: not empty; larger share wins`],
      ["Called", CLS[e.pred]],
      ["Truth", truthTxt],
    ];
    lines.forEach(([k, v], j) => s.addText([{ text: k + "   ", options: { bold: true, color: C.text2 } }, { text: v, options: { color: C.text1 } }],
      { x: x + 0.3, y: 2.2 + j * 0.52, w: 5.35, h: 0.42, fontSize: 14, valign: "middle", margin: 0, isTextBox: true, objectName: `class-ex-line-${i + 1}-${j + 1}` }));
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: x + 4.25, y: 1.62, w: 1.4, h: 0.42, rectRadius: 0.08, fill: { color: ok ? C.accent1 : C.accent5 }, line: { type: "none" }, objectName: `class-ex-chip-${i + 1}` });
    s.addText(ok ? "RIGHT" : "WRONG", { x: x + 4.25, y: 1.62, w: 1.4, h: 0.42, fontSize: 13, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0, charSpacing: 1, isTextBox: true, objectName: `class-ex-chip-text-${i + 1}` });
  });
  const defs = [
    ["Share right", "cells whose class matches the truth; chance is 50% with two classes, 33% with three"],
    ["Recall · precision", "of the true class, the share called it · of the cells called it, the share truly it"],
    ["Macro F1", "the average of the per-class F1, so no class can hide behind another"],
  ];
  defs.forEach(([h, b], i) => {
    const x = 0.6 + i * 4.1;
    card(s, x, 4.65, 3.9, 1.5, `class-def-${i + 1}`);
    s.addText([{ text: h, options: { bold: true, fontSize: 16, color: C.accent1, breakLine: true } }, { text: b, options: { fontSize: 13, color: C.text1 } }],
      { x: x + 0.25, y: 4.78, w: 3.4, h: 1.3, valign: "top", margin: 0, paraSpaceAfter: 4, isTextBox: true, objectName: `class-def-text-${i + 1}` });
  });
  banner(s, "Same rule", "GHSL's built-up share and non-residential flag give two shares, then the same call.", 6.3);
  s.addNotes(`How a class is scored, on the two real cells from the inputs slides, with the best week-20 model's actual predictions. The building ` +
    `cell gets residential ${ex.building.pr.toFixed(2)} and non-residential ${ex.building.pn.toFixed(2)}: together above ${cut}%, so it is a building, and the ` +
    `larger share says non-residential, which is right. The empty cell gets ${ex.empty.pr.toFixed(2)} and ${ex.empty.pn.toFixed(2)}: together ${(ex.empty.pr + ex.empty.pn).toFixed(2)}, ` +
    "well above the cut-off, so the model calls it a building, non-residential, which is wrong. That is the typical week-20 error. Metrics: " +
    "share right (all classes are balanced, so this equals balanced accuracy), per-class recall and precision, and macro F1.");
}

function buildClfResults(sec) {
  const s = pres.addSlide({ masterName: "TITLE_ONLY", sectionTitle: sec });
  const c = MT.week19_clf, g = MT.ghsl19, best = Object.keys(c).reduce((a, b) => (c[a].macro_f1 >= c[b].macro_f1 ? a : b));
  const d = (a, b) => (c[a] && c[b] ? 100 * (c[a].macro_f1 - c[b].macro_f1) : null);
  const dLr = d("c_lr_ae_s2", "c_lr_ae"), dXg = d("c_xgbclf_ae_s2", "c_xgbclf_ae");
  const lo = Math.min(dLr, dXg), hi = Math.max(dLr, dXg);
  s.addText(`Sentinel-2 cues add ${lo.toFixed(0)}–${hi.toFixed(0)} F1 points to the classifiers`, { placeholder: "title" });
  imageCard(s, "class_f1_clf_w19.png", 0.6, 1.5, 8.3, 4.65, `Macro F1 of classifiers: best ${c[best].name} ${c[best].macro_f1.toFixed(3)}, GHSL ${g.macro_f1.toFixed(3)}`, "clf19-fig");
  statStack(s, 9.15, 1.5, 3.55, 4.65, [
    [`${c[best].macro_f1.toFixed(3)} vs ${g.macro_f1.toFixed(3)}`, `${c[best].name} vs GHSL, macro F1`],
    [`+${dLr.toFixed(1)} · +${dXg.toFixed(1)} pts`, "from adding S2: logistic regression · XGBoost classifier"],
    c.c_xgbclf_s2 ? [c.c_xgbclf_s2.macro_f1.toFixed(3), "S2 and shape alone, no embedding: above the embedding alone"] : ["–", "S2-only run pending"],
  ], "clf19-stats");
  banner(s, "Setup", "US only · trained on the class label · building cells · leave one box out.", 6.3);
  s.addNotes(`Models trained directly as classifiers, residential versus non-residential, on the week-19 building cells, leave one box out ` +
    `(week-19 run plus the week-21 Sentinel-2 classification runs). Best: ${c[best].name}, macro F1 ${c[best].macro_f1.toFixed(3)}, against GHSL's ` +
    `${g.macro_f1.toFixed(3)}. Adding the Sentinel-2 and shape features lifts logistic regression by ${dLr.toFixed(1)} points and the XGBoost classifier by ` +
    `${dXg.toFixed(1)}. The 16 S2 and shape features alone reach ${c.c_xgbclf_s2 ? c.c_xgbclf_s2.macro_f1.toFixed(3) : "n/a"}, more than the embedding ` +
    "alone; footprint size likely drives much of that. Trials with the neighbourhood rings are still running and will be added.");
}

function buildClass19(sec) {
  const s = pres.addSlide({ masterName: "TITLE_ONLY", sectionTitle: sec });
  const m = MT.week19, g = MT.ghsl19, best = Object.keys(m).reduce((a, b) => (m[a].right >= m[b].right ? a : b));
  s.addText(`Regression models read as classes: ${pct(m[best].right, 0)} vs ${pct(g.right, 0)}`, { placeholder: "title" });
  imageCard(s, "class_right_w19.png", 0.6, 1.5, 8.3, 4.65, `Share right by model without empty cells: best ${m[best].name} ${pct(m[best].right)}, GHSL ${pct(g.right)}`, "c19-fig");
  const cnn = m.d_cnn_ae, cnn2 = m.d_cnn_ae_s2, xg = m.r_xgb_ae, xg2 = m.r_xgb_ae_s2;
  statStack(s, 9.15, 1.5, 3.55, 4.65, [
    [pct(m[best].right), `${m[best].name}: residential ${pct(m[best].res.recall, 0)}, non-residential ${pct(m[best].nres.recall, 0)} right`],
    [pct(g.right_res_vs_nres), `GHSL when its ${pct(g.called_empty, 0)} empty calls are ignored`],
    [`+${(100 * (cnn2.right - cnn.right)).toFixed(1)} to +${(100 * (xg2.right - xg.right)).toFixed(1)} pts`, "from adding the Sentinel-2 cues (CNN, XGBoost)"],
  ], "c19-stats");
  banner(s, "Read with care", "Building cues help, but they only exist for building cells.", 6.3);
  s.addNotes(`Week 19, residential versus non-residential, every cell on a building. Best: ${m[best].name} at ${pct(m[best].right)}. GHSL scores ` +
    `${pct(g.right)} with the three-class rule because it calls ${pct(g.called_empty, 0)} of these building cells empty; ignoring that, ${pct(g.right_res_vs_nres)}. ` +
    `Adding the Sentinel-2 building cues lifts the CNN from ${pct(cnn.right)} to ${pct(cnn2.right)} and XGBoost from ${pct(xg.right)} to ${pct(xg2.right)}. ` +
    "The ablations (not shown) found footprint shape does much of that work. These cues only exist for building cells.");
}

function buildClass20(sec) {
  const s = pres.addSlide({ masterName: "TITLE_ONLY", sectionTitle: sec });
  const m = MT.week20, g = MT.ghsl20, best = MT.best20, b = m[best];
  s.addText(`With empty cells, GHSL leads: ${pct(g.right, 0)} vs ${pct(b.right, 0)}`, { placeholder: "title" });
  imageCard(s, "class_right_w20.png", 0.6, 1.5, 8.3, 4.65, `Share right by model with empty cells: GHSL ${pct(g.right)}, best ${b.name} ${pct(b.right)}`, "c20-fig");
  statStack(s, 9.15, 1.5, 3.55, 4.65, [
    [`${g.macro_f1.toFixed(2)} vs ${b.macro_f1.toFixed(2)}`, "macro F1, GHSL vs the best AlphaEarth model"],
    [`${pct(b.empty.recall, 0)} vs ${pct(g.empty.recall, 0)}`, "of empty cells called empty, AlphaEarth vs GHSL"],
    [`${pct(b.nres.recall, 0)} vs ${pct(g.nres.recall, 0)}`, "of non-residential cells found; AlphaEarth's one lead"],
  ], "c20-stats");
  banner(s, "Inputs", "Embedding only, against a product built on built-up surface.", 6.3);
  s.addNotes(`Week 20, three equal classes, embedding-only inputs. GHSL gets ${pct(g.right)} right, the best AlphaEarth model (${b.name}) ` +
    `${pct(b.right)}; macro F1 ${g.macro_f1.toFixed(2)} against ${b.macro_f1.toFixed(2)}. The gap is the empty class: AlphaEarth calls only ${pct(b.empty.recall, 0)} ` +
    `of empty cells empty, GHSL ${pct(g.empty.recall, 0)}. AlphaEarth still finds more non-residential cells (${pct(b.nres.recall, 0)} against ${pct(g.nres.recall, 0)}), ` +
    `but at lower precision (${pct(b.nres.precision, 0)} against ${pct(g.nres.precision, 0)}).`);
}

function buildConfusion(sec) {
  const s = pres.addSlide({ masterName: "TITLE_ONLY", sectionTitle: sec });
  const cb = MT.confusion20.best, cg = MT.confusion20.ghsl, b = MT.week20[MT.best20];
  s.addText(`AlphaEarth calls ${pct(1 - cb.empty.empty, 0)} of empty cells built; GHSL ${pct(1 - cg.empty.empty, 0)}`, { placeholder: "title" });
  [["confusion_best_w20.png", `AlphaEarth: ${b.name}`, true], ["confusion_ghsl_w20.png", "GHSL", false]].forEach(([file, head, isBest], i) => {
    const x = 0.6 + i * 6.15;
    card(s, x, 1.5, 5.95, 4.65, `conf-card-${i + 1}`);
    s.addText(head, { x: x + 0.3, y: 1.62, w: 5.35, h: 0.4, fontSize: 16, bold: true, color: isBest ? C.accent1 : C.text1, margin: 0, isTextBox: true, objectName: `conf-head-${i + 1}` });
    s.addImage({ path: FIGPATH[file], x: x + 0.3, y: 2.25, w: 5.35, h: 5.35 / ASPECT[file], altText: `${head} confusion matrix, row-normalised`, objectName: `conf-fig-${i + 1}` });
  });
  banner(s, "Errors", `AlphaEarth splits empty cells evenly; GHSL calls ${pct(cg.nres.res, 0)} of non-residential cells residential.`, 6.3);
  s.addNotes(`Confusion matrices, week 20, each row normalised. AlphaEarth's best model calls empty cells residential ${pct(cb.empty.res, 0)}, non-residential ` +
    `${pct(cb.empty.nres, 0)} and empty ${pct(cb.empty.empty, 0)}: it spreads them across all three, so it does not learn that empty ground is empty. ` +
    `It also calls ${pct(cb.res.nres, 0)} of residential cells non-residential. GHSL calls ${pct(cg.empty.empty, 0)} of empty cells empty; its main error ` +
    `is calling ${pct(cg.nres.res, 0)} of non-residential cells residential, and ${pct(cg.res.empty, 0)} of residential cells empty.`);
}

function buildReg(sec) {
  const s = pres.addSlide({ masterName: "TITLE_ONLY", sectionTitle: sec });
  const m19 = MT.week19, m20 = MT.week20, g19 = MT.ghsl19, g20 = MT.ghsl20;
  const b19 = Object.keys(m19).reduce((a, b) => (m19[a].mae <= m19[b].mae ? a : b)), b20 = Object.keys(m20).reduce((a, b) => (m20[a].mae <= m20[b].mae ? a : b));
  s.addText(`US MAE: ${m19[b19].mae.toFixed(3)} vs GHSL ${g19.mae.toFixed(3)}, then ${m20[b20].mae.toFixed(3)} vs ${g20.mae.toFixed(3)}`, { placeholder: "title" });
  [["mae_w19.png", "Share error by model without empty cells"], ["mae_w20.png", "Share error by model with empty cells"]].forEach(([file, alt], i) => {
    imageCard(s, file, 0.6 + i * 6.15, 1.5, 5.95, 4.65, alt, `reg-fig-${i + 1}`);
  });
  banner(s, "MAE", "Per cell: ½ (|Δ residential share| + |Δ non-residential share|), averaged over ten held-out boxes.", 6.3);
  s.addNotes(`Share error by model, lower is better, both setups. On building cells only, the best AlphaEarth model (${m19[b19].name}) has an error of ` +
    `${m19[b19].mae.toFixed(3)} against GHSL's ${g19.mae.toFixed(3)}. With empty cells and embedding-only inputs, the best (${m20[b20].name}) is at ` +
    `${m20[b20].mae.toFixed(3)} and GHSL at ${g20.mae.toFixed(3)}: predicting some building on empty ground costs AlphaEarth across the board.`);
}


function buildF1(sec) {
  const s = pres.addSlide({ masterName: "TITLE_ONLY", sectionTitle: sec });
  const c = MT.week19_clf, w = MT.week20, bc = Object.keys(c).reduce((a, b) => (c[a].macro_f1 >= c[b].macro_f1 ? a : b)), bw = Object.keys(w).reduce((a, b) => (w[a].macro_f1 >= w[b].macro_f1 ? a : b));
  s.addText(`US F1: ${c[bc].macro_f1.toFixed(2)} vs GHSL ${MT.ghsl19.macro_f1.toFixed(2)}, then ${w[bw].macro_f1.toFixed(2)} vs ${MT.ghsl20.macro_f1.toFixed(2)}`, { placeholder: "title" });
  [["f1_us_clf.png", "Macro F1 of classifiers, US"], ["f1_us_w20.png", "Macro F1 with empty cells, US"]].forEach(([file, alt], i) => imageCard(s, file, 0.6 + i * 6.15, 1.5, 5.95, 4.65, alt, `f1-fig-${i + 1}`));
  banner(s, "Macro F1", "Mean of the per-class F1, pooled over the ten held-out US boxes.", 6.3);
  s.addNotes(`Country level, US: macro F1 pooled over the ten held-out boxes. Trained as classifiers on building cells, the best is ${c[bc].name} at ` +
    `${c[bc].macro_f1.toFixed(3)} against GHSL's ${MT.ghsl19.macro_f1.toFixed(3)}. With empty cells and embedding-only inputs, the best (${w[bw].name}) ` +
    `reaches ${w[bw].macro_f1.toFixed(3)} against GHSL's ${MT.ghsl20.macro_f1.toFixed(3)} over three classes.`);
}
function buildF1Box(sec) {
  const s = pres.addSlide({ masterName: "TITLE_ONLY", sectionTitle: sec });
  const c = MT.week19_clf, w = MT.week20, bc = Object.keys(c).reduce((a, b) => (c[a].macro_f1 >= c[b].macro_f1 ? a : b)), bw = Object.keys(w).reduce((a, b) => (w[a].macro_f1 >= w[b].macro_f1 ? a : b));
  const n = (A, G) => Object.keys(A).filter((r) => A[r] > G[r]).length;
  const n1 = n(c[bc].f1_by_box, MT.ghsl19.f1_by_box), n2 = n(w[bw].f1_by_box, MT.ghsl20.f1_by_box);
  s.addText(`Higher F1 than GHSL in ${n1} of 10 US cities, then in ${n2}`, { placeholder: "title" });
  imageCard(s, "f1_by_box.png", 0.6, 1.5, 12.1, 4.65, `Macro F1 per held-out US box: AlphaEarth higher than GHSL in ${n1} of 10 without empty cells and ${n2} with them`, "f1box-fig");
  banner(s, "Per city", "Each dot is one study box scored by a model trained on the other nine.", 6.3);
  s.addNotes(`Macro F1 for each held-out US box, best AlphaEarth model against GHSL. Without empty cells (${c[bc].name}) AlphaEarth is higher in ${n1} of 10 ` +
    `boxes; with empty cells (${w[bw].name}) in ${n2}.`);
}

function buildRegBox(sec) {
  const s = pres.addSlide({ masterName: "TITLE_ONLY", sectionTitle: sec });
  const bm = (m) => Object.keys(m).reduce((a, b) => (m[a].mae <= m[b].mae ? a : b));
  const m19 = MT.week19, m20 = MT.week20, k19 = bm(m19), k20 = bm(m20);
  const n = (m, k, g) => Object.keys(m[k].mae_by_box).filter((r) => m[k].mae_by_box[r] < g.mae_by_box[r]).length;
  const n19 = n(m19, k19, MT.ghsl19), n20 = n(m20, k20, MT.ghsl20);
  s.addText(`Lower MAE than GHSL in ${n19} of 10 US cities, then in ${n20}`, { placeholder: "title" });
  imageCard(s, "mae_by_box.png", 0.6, 1.5, 12.1, 4.65,
    `Share error per held-out box: AlphaEarth closer than GHSL in ${n19} of 10 boxes without empty cells and ${n20} of 10 with them`, "regbox-fig");
  banner(s, "Per city", "Each dot is one study box scored by a model trained on the other nine.", 6.3);
  s.addNotes(`Share error for each held-out US box. Without empty cells, the best AlphaEarth model (${m19[k19].name}) is closer than GHSL in ${n19} of ` +
    `the ten boxes; with empty cells, the best (${m20[k20].name}) is closer in ${n20}: GHSL has the lower error in every city once empty ground is scored.`);
}

// ---------- 04c India (week 21): the week-19 trials on 10 India cities, leave one city out within India, GHSL on the same tiles ----------
const IN = D.india;
function buildIndiaTable(sec) {
  const s = pres.addSlide({ masterName: "TITLE_ONLY", sectionTitle: sec });
  const T = IN.trials, G = IN.ghsl, ae = T.r_xgb_ae, ae2 = T.r_xgb_ae_s2, clf = T.c_xgbclf_ae_s2;
  const cities = Object.keys(G.macro_f1_by_city).sort();
  const nBeat = cities.filter((c) => ae2.macro_f1_by_city[c] > G.macro_f1_by_city[c]).length;
  const nAe = cities.filter((c) => ae.macro_f1_by_city[c] > G.macro_f1_by_city[c]).length;
  s.addText(`India: AlphaEarth + S2 beats GHSL in ${nBeat} of 10 held-out cities`, { placeholder: "title" });
  const hdr = ["Held-out city", "Tiles", "GHSL", "AlphaEarth", "AlphaEarth + S2"].map((t, j) => ({ text: t,
    options: { bold: true, color: HEX.lt1, fill: { color: HEX.dk1 }, align: j ? "right" : "left" } }));
  const cell = (v, best) => ({ text: v.toFixed(3), options: { align: "right", bold: best, color: best ? HEX.accent1 : HEX.dk2 } });
  const row = (name, n, g, a, a2, opt) => {
    const top = Math.max(g, a, a2);
    return [{ text: name, options: { bold: true, color: HEX.dk1, ...opt } }, { text: n, options: { align: "right", color: HEX.dk2, ...opt } },
      { ...cell(g, g === top), options: { ...cell(g, g === top).options, ...opt } }, { ...cell(a, a === top), options: { ...cell(a, a === top).options, ...opt } },
      { ...cell(a2, a2 === top), options: { ...cell(a2, a2 === top).options, ...opt } }];
  };
  const body = cities.map((c) => row(c, fmt(IN.cities[c].tiles), G.macro_f1_by_city[c], ae.macro_f1_by_city[c], ae2.macro_f1_by_city[c], {}));
  body.push(row("Mean of 10 cities", K(IN.n_tiles), G.macro_f1_city_mean, ae.macro_f1_city_mean, ae2.macro_f1_city_mean, { fill: { color: HEX.accent4 } }));
  card(s, 0.6, 1.5, 8.3, 4.65, "india-table-card");
  s.addTable([hdr, ...body], { x: 0.75, y: 1.6, w: 8.0, colW: [2.2, 1.2, 1.4, 1.5, 1.7], rowH: 0.365, fontSize: 12, fontFace: "Arial",
    border: { type: "solid", pt: 0.5, color: "E2E2E2" }, valign: "middle", margin: [0, 0.08, 0, 0.08], objectName: "india-table" });
  statStack(s, 9.15, 1.5, 3.55, 4.65, [
    ["XGBoost", "not logistic regression: 300 trees per share predict the two shares; the share rule gives the class"],
    [clf.macro_f1_city_mean.toFixed(3), "XGBoost trained as a classifier (logistic loss), same inputs: the same answer"],
    [`${nAe} of 10`, `cities where AlphaEarth alone beats GHSL (mean ${ae.macro_f1_city_mean.toFixed(2)} vs ${G.macro_f1_city_mean.toFixed(2)})`],
  ], "india-table-stats");
  banner(s, "Macro F1", "Train on nine Indian cities, test on the tenth; GHSL scored on the same balanced tiles.", 6.3);
  s.addNotes(`Week 21: the week-19 experiments re-run on ten Indian cities, leave one city out within India, ${fmt(IN.n_tiles)} balanced building ` +
    `tiles (Overture labels, week-18 rules). Macro F1, residential versus non-residential. AlphaEarth + S2 averages ${ae2.macro_f1_city_mean.toFixed(3)} ` +
    `against GHSL's ${G.macro_f1_city_mean.toFixed(3)} and beats it in ${nBeat} of 10 cities. AlphaEarth alone averages ${ae.macro_f1_city_mean.toFixed(3)}, ` +
    `beating GHSL in ${nAe} cities and losing in the rest. Models: XGBoost regressors, 300 trees per share (MultiOutputRegressor), predicting the two ` +
    `shares, then the share rule; no logistic regression was run on India. An XGBoost classifier with the logistic loss on the same inputs reaches ` +
    `${clf.macro_f1_city_mean.toFixed(3)}, so the framing does not change the result. GHSL BUILT-S + NRES 2018 is sampled at each tile centre.`);
}
function buildIndiaCities(sec) {
  const s = pres.addSlide({ masterName: "TITLE_ONLY", sectionTitle: sec });
  const T = IN.trials, G = IN.ghsl, ae2 = T.r_xgb_ae_s2.macro_f1_by_city, g = G.macro_f1_by_city;
  const gaps = Object.keys(g).map((c) => [c, ae2[c] - g[c]]).sort((a, b) => a[1] - b[1]);
  s.addText(`Every city gains over GHSL, from +${(100 * gaps[0][1]).toFixed(0)} pts (${gaps[0][0]}) to +${(100 * gaps[9][1]).toFixed(0)} (${gaps[9][0]})`, { placeholder: "title" });
  imageCard(s, "india_city_f1.png", 0.6, 1.5, 12.1, 4.65, "Macro F1 per held-out India city: AlphaEarth + S2, GHSL and AlphaEarth alone", "india-city-fig");
  banner(s, "Read", "GHSL misses non-residential buildings: it gets 9–56% of them right per city.", 6.3);
  s.addNotes("Each row is one held-out city, scored by models trained on the other nine. Teal: AlphaEarth + S2; navy: GHSL; grey: AlphaEarth " +
    `alone. The smallest gain over GHSL is ${gaps[0][0]} (+${(100 * gaps[0][1]).toFixed(1)} points), the largest ${gaps[9][0]} (+${(100 * gaps[9][1]).toFixed(1)}). ` +
    "GHSL's weakness is the non-residential class: per city it calls between 9% (Chennai) and 56% (Mumbai) of non-residential tiles right.");
}
function buildIndiaAblation(sec) {
  const s = pres.addSlide({ masterName: "TITLE_ONLY", sectionTitle: sec });
  const T = IN.trials, G = IN.ghsl, f = (k) => T[k].macro_f1_city_mean;
  s.addText("The gain comes from footprint shape, not from Sentinel-2 imagery", { placeholder: "title" });
  imageCard(s, "india_ablation.png", 0.6, 1.5, 8.3, 4.65, `Mean macro F1 by input set: shape only ${f("ab_shape").toFixed(3)}, GHSL ${G.macro_f1_city_mean.toFixed(3)}`, "india-abl-fig");
  statStack(s, 9.15, 1.5, 3.55, 4.65, [
    [`${f("ab_shape").toFixed(3)} vs ${G.macro_f1_city_mean.toFixed(3)}`, "footprint area, diameter and compactness alone vs GHSL"],
    [`${f("ab_ae_shape").toFixed(3)} ≈ ${f("r_xgb_ae_s2").toFixed(3)}`, "AlphaEarth + shape matches AlphaEarth + all 16 S2 features"],
    [`${f("ab_ae_img").toFixed(3)} ≈ ${f("r_xgb_ae").toFixed(3)}`, "adding S2 imagery to AlphaEarth changes almost nothing"],
  ], "india-abl-stats");
  banner(s, "Caveat", "Shape comes from the labelled footprint, which GHSL never sees.", 6.3);
  s.addNotes(`Ablation on the same India tiles, XGBoost, mean macro F1 over the ten held-out cities. The 16 'S2' features include three ` +
    `footprint-shape features from the building polygon. Shape alone scores ${f("ab_shape").toFixed(3)}, above GHSL (${G.macro_f1_city_mean.toFixed(3)}) and ` +
    `AlphaEarth alone (${f("r_xgb_ae").toFixed(3)}). AlphaEarth + shape (${f("ab_ae_shape").toFixed(3)}) matches AlphaEarth + S2 (${f("r_xgb_ae_s2").toFixed(3)}); ` +
    `S2 imagery alone gets ${f("ab_img").toFixed(3)}, and adding it to AlphaEarth gives ${f("ab_ae_img").toFixed(3)}. So the lead over GHSL rests on ` +
    "knowing the footprint, information GHSL does not use; on imagery alone, neither S2 nor AlphaEarth beats GHSL on average.");
}

// ---- 03a / 03b: models trained as classifiers vs as regressions (week 19 run, building cells)
function modelTable(s, rows, objName, colW, rowH, fontSize) {
  const hdr = ["Model", "Inputs", "Settings"].map((t) => ({ text: t, options: { bold: true, color: HEX.lt1, fill: { color: HEX.dk1 } } }));
  const body = rows.map((r) => r.map((t, j) => ({ text: t, options: { bold: j === 0, color: j === 0 ? HEX.dk1 : HEX.dk2 } })));
  s.addTable([hdr, ...body], { x: 0.75, y: 1.65, w: 8.0, colW, rowH, fontSize, fontFace: "Arial",
    border: { type: "solid", pt: 0.5, color: "E2E2E2" }, valign: "middle", margin: [0, 0.08, 0, 0.08], objectName: objName });
}
function buildClassifiers(sec) {
  const W9 = D.week19, s = pres.addSlide({ masterName: "TITLE_ONLY", sectionTitle: sec });
  const nClf = Object.keys(MT.week19_clf).length;
  s.addText(`${nClf} models trained to predict the class directly`, { placeholder: "title" });
  card(s, 0.6, 1.5, 8.3, 4.65, "clf-card");
  modelTable(s, [
    ["Logistic regression", "Embedding (64)", "C = 1"],
    ["Logistic regression", "Embedding + S2 (80)", "C = 1 · week 21"],
    ["Logistic regression", "Embedding + rings + S2 (464)", "C = 1 · week 21"],
    ["PLS + logistic", "Embedding (64)", "1 or 2 PLS components"],
    ["XGBoost classifier", "Embedding (64)", "400 trees · week 21"],
    ["XGBoost classifier", "S2 + shape only (16)", "400 trees · week 21"],
    ["XGBoost classifier", "Embedding + S2 (80)", "400 trees, class-weighted"],
    ["XGBoost classifier", "Embedding + rings + S2 (464)", "400 trees; scaled 1,800 · week 21"],
  ], "clf-table", [2.0, 2.85, 3.15], 0.47, 12);
  statStack(s, 9.15, 1.5, 3.55, 4.65, [
    ["Class label", "target: residential or non-residential, the larger share in the cell"],
    ["p ≥ 0.5", "the predicted probability of residential decides the call"],
    [`${M(W9.cells)} cells`, "US building cells (weeks 19 and 21); no empty class"],
  ], "clf-stats");
  banner(s, "Also scored", "Regression models get a class too, through the share rule (section 04a).", 6.3);
  s.addNotes(`Classification framing, week 19. Four models are trained on the class label itself, residential versus non-residential: ` +
    "logistic regression on the 64-number embedding; PLS reduced to one or two components followed by logistic regression; and an " +
    "XGBoost classifier on the embedding plus the 16 Sentinel-2 and shape features, with 400 trees and classes weighted by the training " +
    `balance. Each outputs a probability of residential; 0.5 or more is called residential. Same ten folds, same ${fmt(W9.cells)} balanced ` +
    "building cells. There is no empty class in this framing. The regression models in the next sub-section are also turned into a class " +
    "with the share rule, so both framings appear in the classification metrics.");
}
function buildRegModels19(sec) {
  const W9 = D.week19, s = pres.addSlide({ masterName: "TITLE_ONLY", sectionTitle: sec });
  s.addText(`${W9.n_reg} regression models on building cells`, { placeholder: "title" });
  card(s, 0.6, 1.5, 8.3, 4.65, "reg19-card");
  modelTable(s, [
    ["Ridge · PLS", "Embedding (64)", "α = 1 · 12 components"],
    ["XGBoost, joint", "Embedding (64)", "300 trees, both shares in one model"],
    ["Ridge", "Embedding + rings (448)", "α = 10"],
    ["XGBoost", "Embedding + S2 (80)", "300 trees per share"],
    ["XGBoost", "Embedding + rings + S2 (464)", "300 trees; scaled: 1,800 trees"],
    ["CNN", "Embedding patch + mask", "with or without the 16 S2 features"],
    ["ViT", "Embedding patch + mask", "with or without the 16 S2 features"],
    ["Ablations", "Embedding, S2, shape, score", `${W9.n_ablation} single and paired input sets`],
  ], "reg19-table", [1.75, 2.75, 3.5], 0.47, 12);
  statStack(s, 9.15, 1.5, 3.55, 4.65, [
    ["2 shares", "target: residential and non-residential share of each cell"],
    ["MSE", "trained to minimise squared error of the shares"],
    [`${M(W9.cells)} cells`, "building cells only (week 19)"],
  ], "reg19-stats");
  banner(s, "Next", "The same idea with empty cells added, which removes every building input.", 6.3);
  s.addNotes(`Regression framing, week 19: ${W9.n_reg} models predict the residential and non-residential share of each building cell. ` +
    "Ridge and PLS on the embedding; XGBoost on the embedding alone, with the neighbourhood rings, with the Sentinel-2 and shape features, " +
    "and with both, plus a scaled version with 1,800 trees; a CNN and a ViT reading a 16 by 16 embedding patch with the building's footprint " +
    `mask, each with and without the S2 features; and ${W9.n_ablation} input ablations. All on the same folds and cells. The next slides add ` +
    "empty cells, the week-20 design.");
}

(async () => {
  await loadAspects();
  buildTitle();
  buildAgenda();

  let sec = divider(0);
  draftSlide(sec, "The problem we are solving", [
    "Map residential vs non-residential building use at 10 m, with a method that can run globally",
    "The existing global product, GHSL, gives built-up surface plus a coarse non-residential flag",
    "Question: can AlphaEarth embeddings tell the two uses apart in a city the model has never seen?",
    "What a useful answer looks like: beat GHSL on held-out cities, on both the class call and the shares",
  ], "Draft. State the problem in one line, why it matters (emissions and exposure models need building use), and the bar: GHSL.");

  sec = divider(1);
  await buildSources(sec);
  buildBoxes(sec);
  await buildFlow(sec);
  buildTarget(sec);
  buildDistribution(sec);
  buildBalancing(sec);
  buildUrbanisation(sec);
  buildCorrelation(sec);
  await buildTask(sec);

  sec = divider(2);
  buildLoro(sec);
  buildWhyCities(sec);
  buildInputsBuildings(sec);
  sec = subDivider("03a", "Classification", "Design: classification", "Models trained on the class label");
  buildClassifiers(sec);
  sec = subDivider("03b", "Regression", "Design: regression", "Models trained on the two shares, without and with empty cells");
  buildRegModels19(sec);
  buildTrainData(sec);
  buildInputsEmpty(sec);
  buildModels(sec);

  sec = divider(3);
  sec = subDivider("04a", "Classification", "Metrics: classification", "Macro F1, US level and per city");
  buildF1(sec);
  buildF1Box(sec);
  sec = subDivider("04b", "Regression", "Metrics: regression", "MAE of the two shares, US level and per city");
  buildReg(sec);
  buildRegBox(sec);
  sec = subDivider("04c", "India", "Metrics: India", "The same experiments on ten Indian cities");
  buildIndiaTable(sec);
  buildIndiaCities(sec);
  buildIndiaAblation(sec);

  sec = divider(4);
  draftSlide(sec, "What the evidence supports", [
    "Ground truth: under 1% of cells mix the two uses; area balancing removes the non-residential skew",
    "Design: holding out whole cities removes the correlated-sample advantage",
    "Results and what comes next: to be written once sections 03 and 04 are built",
  ], "Draft. Three to four findings, each with the number that supports it, then next steps.");

  pres.addSection({ title: "Close" });
  const q = pres.addSlide({ masterName: "TITLE", sectionTitle: "Close" });
  q.addText("Questions?", { placeholder: "wordmark" });
  q.addText("Thank you", { placeholder: "title" });
  q.addText("AlphaEarth Embeddings Research", { placeholder: "team" });
  q.addText("November 2026", { placeholder: "meta" });

  const out = path.join(__dirname, "alphaearth_kyle_deck.pptx");
  await pres.writeFile({ fileName: out });
  await applyTheme(out, THEME);
  console.log("wrote", out);
})().catch((e) => { console.error(e); process.exit(1); });
