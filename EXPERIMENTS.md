# Experiment Checklist (`clean-modular-pipeline`)

All experiments use the 10 US study regions (with SF `wide_c`), Leave-One-Region-Out (LORO) cross-validation, and the shared `ae_landuse` preprocessing + evaluation pipeline (ViT + S2, no XGB).

> **Protocol invariant:** `level="footprint"` + `task="3way"` is intentionally disallowed (empty tiles have no building polygon mask; masking res/nres without masking empty would leak the `empty` label).

---

## 0. Data Prerequisites

- [x] **Overture footprints** — 10/10 regions in `datasets/overture_all_buildings/` (incl. SF `wide_c`)
- [x] **AlphaEarth 2024 rasters** — 10/10 regions in `datasets/aef_box_rasters/` + tile index
- [x] **GHSL 2018 tiles** — 25 BUILT-S + 25 NRES tiles in `data/ghsl/`
- [ ] **Sentinel-2 mosaics (`datasets/s2_mosaics/`)** — symlink the 9 existing mosaics from `outputs/week9_ae_s2_nres_loro/20261113_055624/artifacts/s2_mosaics/` + SF `wide_c` from `outputs/sf_s2_refetch/latest/SF_W_bgrn.tif` (or run `ae-landuse fetch --sources s2`)

---

## 1. GHSL Baselines (2-Way & 3-Way)

- [x] **GHSL 2-way (res vs nres)** — Pooled Macro-F1 **0.815**, Share MAE **0.219** *(legacy artifact: `outputs/ghsl_2way/latest/`)*
  - [ ] Re-verify under `ae-landuse ghsl --task 2way` on clean preprocessed checkpoints
- [x] **GHSL 3-way (res vs nres vs empty)** — Pooled Macro-F1 **0.717**, Share MAE **0.171** *(legacy artifact: `outputs/week20_three_way_reg/20261201_232954/ghsl_score.json`)*
  - [ ] Re-verify under `ae-landuse ghsl --task 3way` on clean preprocessed checkpoints

---

## 2. Footprint-Level Experiments (`LEVEL="footprint"`, `TASK="2way"`)

Inputs: 16×16 AE grid + building polygon mask + AE mean (64) + building-chip S2 (16).

- [x] **Footprint ViT + S2 (no rings)** (`USE_RINGS=False`)
  - Legacy benchmark: Pooled Macro-F1 **0.856**, Share MAE **0.189** (beats GHSL on 10/10 cities for MAE, 8/10 for F1)
  - [ ] Reproduce under `ae-landuse` clean pipeline for canonical artifacts
- [ ] **Footprint ViT + S2 + Rings** (`USE_RINGS=True`, +384 ring features) — **HIGH PRIORITY (not yet run)**
  - Hypothesis: adding 50/100/200 m AE rings pushes footprint-ViT above F1 0.856 / MAE 0.189
  - Command:
    ```bash
    ae-landuse preprocess --level footprint --task 2way
    ae-landuse train --level footprint --task 2way --preprocess-dir outputs/clean_pipeline/preprocess_footprint_2way/latest
    ```

---

## 3. Tile-Level 2-Way Experiments (`LEVEL="tile"`, `TASK="2way"`)

Inputs: 16×16 AE grid + all-ones mask + AE mean (64) + tile-centric S2 (10: centre + 50 m window).

- [x] **Tile ViT + Tile-S2 + Rings (2-way)** (`USE_RINGS=True`)
  - Legacy benchmark: Pooled Macro-F1 **0.777**, Share MAE **0.259**
  - Post-hoc footprint aggregation (270,925 buildings): Acc **0.816**, Macro-F1 **0.722**, Share MAE **0.219**
  - Post-hoc 100 m cell aggregation (85,185 cells): Acc **0.788**, Macro-F1 **0.778**, Share MAE **0.221**
  - [ ] Reproduce under `ae-landuse` clean pipeline (optional — numbers already recorded)
- [ ] **Tile ViT + Tile-S2 (no rings, 2-way)** (`USE_RINGS=False`) — ablation only if needed to isolate ring gain on 2-way tiles

---

## 4. Tile-Level 3-Way Experiments (`LEVEL="tile"`, `TASK="3way"`)

Inputs: 16×16 AE grid + all-ones mask + AE mean (64) + tile-centric S2 (10) + 1:1:1 balanced `res : nres : empty`.

- [x] **Tile ViT + Tile-S2 (no rings, 3-way)** (`USE_RINGS=False`)
  - Legacy benchmark: Pooled Macro-F1 **0.661**, Share MAE **0.211** (vs GHSL 3-way F1 **0.717**, MAE **0.171**)
- [ ] **Tile ViT + Tile-S2 + Rings (3-way)** (`USE_RINGS=True`, +384 ring features) — **HIGH PRIORITY (not yet run)**
  - Hypothesis: 50/100/200 m AE rings close the gap to GHSL 3-way (0.717 / 0.171)
  - Command:
    ```bash
    ae-landuse preprocess --level tile --task 3way
    ae-landuse ghsl --task 3way --preprocess-dir outputs/clean_pipeline/preprocess_tile_3way/latest
    ae-landuse train --level tile --task 3way --preprocess-dir outputs/clean_pipeline/preprocess_tile_3way/latest
    ```

---

## 5. Diagnostics & Follow-Up Analyses

- [x] **Grouped permutation importance — Tile ViT + Tile-S2 + Rings (2-way)**
  - Top groups: `ring50_mean` (+0.0283 ΔMAE), `ae_mean` (+0.0236), `s2_window` (+0.0154), `ring50_std` (+0.0152)
- [ ] **Grouped permutation importance — Footprint ViT + S2 + Rings (2-way)** (after Section 2 run completes)
- [ ] **End-to-end verification in `notebooks/end_to_end_pipeline.ipynb`** (run full notebook, confirm `DONE` markers, `manifest.csv`, `resources.jsonl`, and `vit_vs_ghsl.png` plot)
