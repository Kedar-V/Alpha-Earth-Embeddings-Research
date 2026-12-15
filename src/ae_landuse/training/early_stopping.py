"""Patience-based early stopping on a validation metric (state is checkpointable)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal


@dataclass
class EarlyStopping:
    """Stop when `metric` has not improved by more than `min_delta` for `patience` consecutive epochs.

    `mode="max"` for higher-is-better metrics (e.g. selection_score, macro_f1), `"min"` for losses/MAE.
    """

    metric: str = "selection_score"
    mode: Literal["min", "max"] = "max"
    patience: int = 3
    min_delta: float = 1e-3
    best: float | None = None
    best_epoch: int = 0
    bad_epochs: int = 0
    stopped: bool = False

    def improved(self, value: float) -> bool:
        if self.best is None:
            return True
        return value > self.best + self.min_delta if self.mode == "max" else value < self.best - self.min_delta

    def step(self, value: float, epoch: int) -> bool:
        """Record one epoch's validation value; returns True if it is the new best."""
        is_best = self.improved(value)
        if is_best:
            self.best, self.best_epoch, self.bad_epochs = float(value), epoch, 0
        else:
            self.bad_epochs += 1
            self.stopped = self.bad_epochs >= self.patience
        return is_best

    def state_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_state(cls, st: dict[str, Any]) -> "EarlyStopping":
        return cls(**st)
