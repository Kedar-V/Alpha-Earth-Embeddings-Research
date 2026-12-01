#!/usr/bin/env python3
"""Fetch every Overture building (any class, including none) touching each study box + 0.003° margin.

Same release as the labelled set (2026-10-21.0). Needed for (1) the extended class mapping and
(2) treating untagged / ambiguous footprints as unknown when scoring tiles.

Output: datasets/overture_all_buildings/<box>.parquet  (id, class, subtype, wkt, lon, lat, centroid_in_box)
Run dir: outputs/fetch_overture_all_buildings/<ts>/ {job.log, progress.json, manifest.csv, failures.jsonl, summary.json, DONE}
Resumable: boxes whose parquet exists and matches the manifest row count are skipped.
"""
from __future__ import annotations

import json, os, sys, time, traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_building_type_dataset as bt  # noqa: E402

OUT = ROOT / "datasets/overture_all_buildings"; OUT.mkdir(parents=True, exist_ok=True)
run = ROOT / "outputs/fetch_overture_all_buildings" / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
run.mkdir(parents=True, exist_ok=True)
(run / "job.pid").write_text(str(os.getpid()))
MARGIN = 0.003
T0 = time.time(); STARTED = datetime.now(timezone.utc).isoformat()
boxes = list(bt.US_REGIONS.items())
man_path = OUT / "manifest.csv"
manifest = {}
if man_path.exists():
    for line in man_path.read_text().splitlines()[1:]:
        k, n, a, s = line.split(","); manifest[k] = dict(rows=int(n), attempts=int(a), status=s)


def now():
    return datetime.now(timezone.utc).isoformat()


def log(m):
    line = f"[{now()}] [{time.time() - T0:7.1f}s] {m}"; print(line, flush=True)
    with open(run / "job.log", "a") as f: f.write(line + "\n")


def progress(status, done, failed, cur=None):
    el = time.time() - T0; rate = done / el if done else None
    obj = dict(status=status, stage="fetch", current=cur, started_at=STARTED, updated_at=now(), last_progress_at=now(), completed=done,
               failed=failed, total=len(boxes), percent_complete=round(100 * done / len(boxes), 1), rate_per_second=rate,
               eta_seconds=round((len(boxes) - done) / rate) if rate else None, output=str(OUT))
    tmp = run / "progress.tmp"; tmp.write_text(json.dumps(obj, indent=1)); tmp.replace(run / "progress.json")


def save_manifest():
    tmp = man_path.with_suffix(".tmp")
    tmp.write_text("box,rows,attempts,status\n" + "".join(f"{k},{v['rows']},{v['attempts']},{v['status']}\n" for k, v in manifest.items()))
    tmp.replace(man_path)


con = bt.duck()
done = failed = 0
for name, (x0, y0, x1, y1) in boxes:
    f = OUT / f"{name}.parquet"
    if f.exists() and manifest.get(name, {}).get("status") == "done":
        import pyarrow.parquet as pq
        if pq.ParquetFile(f).metadata.num_rows == manifest[name]["rows"]:
            log(f"{name}: reuse ({manifest[name]['rows']:,} rows)"); done += 1; progress("running", done, failed, name); continue
    X0, Y0, X1, Y1 = x0 - MARGIN, y0 - MARGIN, x1 + MARGIN, y1 + MARGIN
    for attempt in range(1, 5):
        try:
            t = time.time()
            df = con.execute(f"""
              SELECT id, class, subtype, ST_AsText(geometry) AS wkt,
                     ST_X(ST_Centroid(geometry)) AS lon, ST_Y(ST_Centroid(geometry)) AS lat
              FROM read_parquet('{bt.BUILDINGS}', hive_partitioning=1)
              WHERE bbox.xmax >= {X0} AND bbox.xmin <= {X1} AND bbox.ymax >= {Y0} AND bbox.ymin <= {Y1}
                AND geometry IS NOT NULL""").df()
            df["centroid_in_box"] = df.lon.between(x0, x1) & df.lat.between(y0, y1)
            tmp = f.with_suffix(".tmp.parquet"); df.to_parquet(tmp, index=False); tmp.replace(f)
            manifest[name] = dict(rows=len(df), attempts=attempt, status="done"); save_manifest()
            log(f"{name}: {len(df):,} footprints ({int(df.centroid_in_box.sum()):,} with centroid in box) · {time.time() - t:.0f}s")
            done += 1; break
        except Exception as e:
            wait = 5 * 2 ** (attempt - 1)
            log(f"{name}: attempt {attempt} failed: {e!r}; retry in {wait}s")
            with open(run / "failures.jsonl", "a") as fh: fh.write(json.dumps(dict(box=name, attempt=attempt, error=repr(e), at=now())) + "\n")
            time.sleep(wait)
    else:
        manifest[name] = dict(rows=0, attempts=4, status="failed"); save_manifest(); failed += 1
    progress("running", done, failed, name)

status = "completed" if failed == 0 else "failed"
(run / "summary.json").write_text(json.dumps(dict(status=status, boxes_done=done, boxes_failed=failed, rows=sum(v["rows"] for v in manifest.values()),
                                                   runtime_seconds=round(time.time() - T0, 1), output=str(OUT), manifest=str(man_path)), indent=1))
progress(status, done, failed)
(run / ("DONE" if failed == 0 else "FAILED")).write_text(now())
log(f"{status}: {done}/{len(boxes)} boxes")
