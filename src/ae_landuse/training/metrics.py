"""Shared evaluation metrics for both GHSL and ViT+S2 (2-way and 3-way)."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from ae_landuse.config import EMPTY_SHARE_THRESHOLD, Task
from ae_landuse.preprocessing.labels import classify_share_3way


class Evaluator:
    """Computes per-city and pooled accuracy, macro-F1, and share MAE."""

    def __init__(self, task: Task, empty_threshold: float = EMPTY_SHARE_THRESHOLD, clip: bool = False) -> None:
        """`clip=True` clips pr/pn to [0, 1] before the MAE (balanced_eval headline); classes use raw preds."""
        self.task = task
        self.empty_threshold = empty_threshold
        self.clip = clip

    def predict_class(self, pr: np.ndarray, pn: np.ndarray) -> np.ndarray:
        pr_a = np.asarray(pr, dtype=np.float64)
        pn_a = np.asarray(pn, dtype=np.float64)
        if self.task == "2way":
            return np.where(pr_a >= pn_a, "res", "nres")
        return classify_share_3way(pr_a, pn_a, threshold=self.empty_threshold)

    @property
    def labels(self) -> tuple[str, ...]:
        return ("res", "nres") if self.task == "2way" else ("res", "nres", "empty")

    def score_frame(self, df: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
        """Score a predictions DataFrame with columns (region, tc, tr, tn, pr, pn)."""
        pred = self.predict_class(df["pr"].to_numpy(), df["pn"].to_numpy())
        work = df.assign(pred=pred)
        pr_s, pn_s = (work["pr"].clip(0, 1), work["pn"].clip(0, 1)) if self.clip else (work["pr"], work["pn"])
        work["mae_res"] = (work["tr"] - pr_s).abs()
        work["mae_nres"] = (work["tn"] - pn_s).abs()
        work["mae_mean"] = 0.5 * (work["mae_res"] + work["mae_nres"])

        per_city_rows = []
        for region, grp in work.groupby("region", sort=True):
            row: dict[str, Any] = {
                "region": region,
                "n": int(len(grp)),
                "acc": round(float((grp["pred"] == grp["tc"]).mean()), 4),
                "macro_f1": round(
                    float(f1_score(grp["tc"], grp["pred"], labels=list(self.labels), average="macro", zero_division=0)),
                    4,
                ),
                "mae_mean": round(float(grp["mae_mean"].mean()), 4),
                "mae_res": round(float(grp["mae_res"].mean()), 4),
                "mae_nres": round(float(grp["mae_nres"].mean()), 4),
            }
            for cls in self.labels:
                m = grp["tc"] == cls
                row[f"{cls}_recall"] = round(float((grp.loc[m, "pred"] == cls).mean()), 4) if m.any() else None
            per_city_rows.append(row)

        per_city = pd.DataFrame(per_city_rows)
        pooled: dict[str, Any] = {
            "task": self.task,
            "n": int(len(work)),
            "acc": round(float((work["pred"] == work["tc"]).mean()), 4),
            "macro_f1": round(
                float(f1_score(work["tc"], work["pred"], labels=list(self.labels), average="macro", zero_division=0)),
                4,
            ),
            "mae_mean": round(float(work["mae_mean"].mean()), 4),
            "mae_res": round(float(work["mae_res"].mean()), 4),
            "mae_nres": round(float(work["mae_nres"].mean()), 4),
        }
        for cls in self.labels:
            m = work["tc"] == cls
            pooled[f"{cls}_recall"] = round(float((work.loc[m, "pred"] == cls).mean()), 4) if m.any() else None
        return pooled, per_city
