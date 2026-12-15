"""Decision-offset (threshold) tuning applied equally to every method, then compared on the test split.

For each method (models' saved per-tile predictions + the frozen GHSL baseline of the cohort) and each target cohort:
  untuned   delta = 0 (argmax: res iff pr - pn >= 0)
  own_val   delta tuned on the same cohort's val split (max pooled val macro F1), applied unchanged to test
  ind_val   delta tuned on target_IND_v1 val, applied to the cohort's test (Africa: no Africa labels used at all)
Soft MAE does not depend on delta; it is reported once per method. Writes CSVs + summary.json + DONE to --out.

Usage: python scripts/compare_tuned_offsets.py --out DIR --method NAME=RUN_DIR [--method ...] [--ghsl]
  RUN_DIR holds target_eval/preds (India) and target_eval_AFRICA_v1/preds (Africa), as written by run_target_transfer.sh.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from ae_landuse.config import PathsConfig
from ae_landuse.eval import scoring

COHORTS = {"target_IND_v1": "target_eval", "target_AFRICA_v1": "target_eval_AFRICA_v1"}
LABEL = {"target_IND_v1": "India", "target_AFRICA_v1": "Africa"}
KEEP = ["n", "soft_mae", "macro_f1", "acc", "res_recall", "nres_recall", "mae_res", "mae_nres"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--method", action="append", default=[], help="NAME=RUN_DIR")
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    logf = open(out / "job.log", "a")

    def log(msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} [{time.time() - t0:7.1f}s] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    def progress(stage: str, done: int, total: int) -> None:
        tmp = out / "progress.tmp"
        tmp.write_text(json.dumps({"status": "running", "stage": stage, "completed": done, "total": total,
                                   "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S")}))
        tmp.replace(out / "progress.json")

    paths = PathsConfig().resolved()
    methods = [m.split("=", 1) for m in args.method]
    # frames[(method, cohort)] = per-tile frame with split, tc, tr, tn, pr, pn, region, smod_l1
    frames: dict[tuple[str, str], pd.DataFrame] = {}
    total = len(COHORTS) * (len(methods) + 1)
    for c, sub in COHORTS.items():
        for name, rd in methods:
            d = pd.concat([pd.read_parquet(p) for p in sorted((Path(rd) / sub / "preds").glob("*.parquet"))],
                          ignore_index=True)
            frames[(name, c)] = d
            log(f"loaded {name} {c}: {len(d):,} tiles")
            progress("load", len(frames), total)
        g = pd.read_parquet(paths.data_root / "eval_cohorts" / c / "baseline_ghsl_2way.parquet")
        n0 = len(g)
        g = g.dropna(subset=["pr", "pn"])
        frames[("GHSL", c)] = g
        log(f"loaded GHSL {c}: {len(g):,} tiles ({n0 - len(g)} without GHSL dropped)")
        progress("load", len(frames), total)

    # same tile set for every method in a cohort (headline protocol: identical IDs)
    for c in COHORTS:
        ids = [set(frames[(m, c)]["tile_id"]) for m in [*(n for n, _ in methods), "GHSL"]]
        if any(i != ids[0] for i in ids):
            raise SystemExit(f"{c}: methods cover different tiles")

    deltas: dict[tuple[str, str], dict] = {}
    for (m, c), d in frames.items():
        deltas[(m, c)] = scoring.tune_offset(d[d["split"] == "val"])
        log(f"tuned {m} on {c} val: delta={deltas[(m, c)]['delta']:+.3f} "
            f"val F1 {deltas[(m, c)]['val_macro_f1_at_0']:.4f} -> {deltas[(m, c)]['val_macro_f1']:.4f}")

    pooled, grouped = [], []
    for (m, c), d in frames.items():
        te = d[d["split"] == "test"].assign(country=lambda x: x["region"].str.split("_").str[0])
        protos = {"untuned": 0.0, "own_val": deltas[(m, c)]["delta"]}
        if c != "target_IND_v1":
            protos["ind_val"] = deltas[(m, "target_IND_v1")]["delta"]
        for proto, dl in protos.items():
            p, _ = scoring.score_frame(te, None, delta=dl)
            pooled.append({"cohort": LABEL[c], "method": m, "protocol": proto, "delta": dl, **{k: p[k] for k in KEEP}})
            for grp in ("country", "region", "smod_l1"):
                _, rows = scoring.score_frame(te, grp, delta=dl)
                for r in rows:
                    grouped.append({"cohort": LABEL[c], "method": m, "protocol": proto, "delta": dl, "group": grp,
                                    "value": r[grp], **{k: r[k] for k in KEEP}})
    pooled_df, grouped_df = pd.DataFrame(pooled), pd.DataFrame(grouped)
    pooled_df.to_csv(out / "test_pooled.csv", index=False)
    grouped_df.to_csv(out / "test_grouped.csv", index=False)
    summary = {"status": "completed", "runtime_seconds": round(time.time() - t0, 1),
               "methods": {n: rd for n, rd in methods} | {"GHSL": "eval_cohorts/<cohort>/baseline_ghsl_2way.parquet"},
               "deltas": {f"{m}|{LABEL[c]}": v for (m, c), v in deltas.items()},
               "pooled": pooled}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    log("\n" + pooled_df[["cohort", "method", "protocol", "delta", "soft_mae", "macro_f1", "res_recall", "nres_recall"]]
        .to_string(index=False))
    (out / "DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S"))
    progress("done", total, total)


if __name__ == "__main__":
    main()
