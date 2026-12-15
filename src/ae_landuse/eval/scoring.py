"""2-way scoring from additive sums, so per-rank / per-region partial results can be all-reduced.

Headline metrics are BOTH (balanced_eval + user decision 2026-12-02):
  * soft MAE  = 0.5 * (MAE_res + MAE_nres), predictions clipped to [0, 1]   (lower is better)
  * macro F1  over {res, nres}, class = res if pr - pn >= delta (raw preds)  (higher is better)
`delta` is the decision offset (default 0 = argmax). A nonzero delta must be tuned on a val split only
(`tune_offset`) and reported as target-validated; it changes classes, never the share predictions/MAE.
Model selection uses `selection_score = macro_f1 - soft_mae` (higher is better), which moves one-for-one
with either headline metric; both are always reported alongside it.
"""
from __future__ import annotations

from typing import Any

import numpy as np

# Layout of a sums vector: n, sum|tr-pr|, sum|tn-pn|, confusion (true,pred): rr, rn, nr, nn.
SUM_FIELDS = ("n", "sae_res", "sae_nres", "rr", "rn", "nr", "nn")
N_SUMS = len(SUM_FIELDS)


def _sum_terms(is_res, tr, tn, pr, pn, delta=0.0):
    pred_res = (pr - pn) >= delta
    return [tr * 0 + 1, abs(tr - pr.clip(0, 1)), abs(tn - pn.clip(0, 1)),
            is_res & pred_res, is_res & ~pred_res, ~is_res & pred_res, ~is_res & ~pred_res]


def sums_2way(is_res, tr, tn, pr, pn, delta: float = 0.0) -> np.ndarray:
    """Additive sums (SUM_FIELDS order) for one group of numpy arrays."""
    tr, tn, pr, pn = (np.asarray(a, dtype=np.float64) for a in (tr, tn, pr, pn))
    is_res = np.asarray(is_res, dtype=bool)
    return np.array([np.sum(t, dtype=np.float64) for t in _sum_terms(is_res, tr, tn, pr, pn, delta)], dtype=np.float64)


def sums_2way_torch(is_res, tr, tn, pr, pn):
    """Same as `sums_2way` for torch tensors on any device; returns a float64 tensor (all-reducible)."""
    import torch

    return torch.stack([t.sum(dtype=torch.float64) for t in _sum_terms(is_res, tr.double(), tn.double(), pr.double(), pn.double())])


def metrics_from_sums(s) -> dict[str, Any]:
    s = np.asarray(s, dtype=np.float64)
    n, sae_r, sae_n, rr, rn, nr, nn = s.tolist()
    if n <= 0:
        return {"n": 0}
    f1_res = 2 * rr / max(2 * rr + rn + nr, 1e-12)
    f1_nres = 2 * nn / max(2 * nn + nr + rn, 1e-12)
    mae_r, mae_n = sae_r / n, sae_n / n
    out = {
        "n": int(n),
        "soft_mae": 0.5 * (mae_r + mae_n),
        "mae_res": mae_r,
        "mae_nres": mae_n,
        "macro_f1": 0.5 * (f1_res + f1_nres),
        "acc": (rr + nn) / n,
        "res_recall": rr / max(rr + rn, 1e-12),
        "nres_recall": nn / max(nn + nr, 1e-12),
    }
    out["selection_score"] = out["macro_f1"] - out["soft_mae"]
    return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in out.items()}


def score_frame(df, group: str | None = None, delta: float = 0.0) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Pooled (+ optional per-`group`) headline metrics for a frame with tc, tr, tn, pr, pn.

    A per-row decision offset can be given as a `delta` column (e.g. per-region thresholds); it overrides `delta`.
    """
    def _s(d):
        dl = d["delta"].to_numpy(np.float64) if "delta" in d.columns else delta
        return sums_2way((d["tc"] == "res").to_numpy(), d["tr"].to_numpy(np.float64), d["tn"].to_numpy(np.float64),
                         d["pr"].to_numpy(np.float64), d["pn"].to_numpy(np.float64), dl)
    pooled = metrics_from_sums(_s(df))
    rows = []
    if group:
        for g, d in df.groupby(group, sort=True):
            rows.append({group: g, **metrics_from_sums(_s(d))})
    return pooled, rows


def macro_f1_curve(is_res: np.ndarray, margin: np.ndarray, deltas: np.ndarray) -> np.ndarray:
    """Macro F1 of `res iff margin >= delta` for every delta (margin = pr - pn), via one sort: O(n log n)."""
    is_res = np.asarray(is_res, dtype=bool)
    order = np.argsort(margin)
    m, y = np.asarray(margin)[order], is_res[order]
    cum_res = np.concatenate([[0], np.cumsum(y)])  # res count among the k smallest margins
    n, n_res = len(m), int(y.sum())
    out = np.empty(len(deltas))
    for i, d in enumerate(deltas):
        k = int(np.searchsorted(m, d, side="left"))  # first k predicted nres
        rn = cum_res[k]                 # true res predicted nres
        nn = k - rn                     # true nres predicted nres
        rr = n_res - rn
        nr = (n - k) - rr
        f1r = 2 * rr / max(2 * rr + rn + nr, 1)
        f1n = 2 * nn / max(2 * nn + nr + rn, 1)
        out[i] = 0.5 * (f1r + f1n)
    return out


def tune_offset(val_df, lo: float = -0.5, hi: float = 0.5, step: float = 0.005) -> dict[str, Any]:
    """Decision offset maximising pooled val macro F1 (soft MAE is unaffected by the offset)."""
    deltas = np.round(np.arange(lo, hi + step / 2, step), 6)
    curve = macro_f1_curve((val_df["tc"] == "res").to_numpy(), (val_df["pr"] - val_df["pn"]).to_numpy(np.float64), deltas)
    i = int(np.argmax(curve))
    i0 = int(np.argmin(np.abs(deltas)))
    return {"delta": float(deltas[i]), "val_macro_f1": round(float(curve[i]), 6), "val_macro_f1_at_0": round(float(curve[i0]), 6),
            "grid": [lo, hi, step], "n_val": int(len(val_df))}
