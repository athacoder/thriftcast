"""Forecast metrics, matching GIFT-Eval's use of gluonts 0.15.1 (`evaluate_model`, axis=None).

Every metric pools all series and windows of one dataset configuration:
- MASE: mean over all label points of |y - median| / seasonal_error, where seasonal_error
  is the mean |y[t] - y[t-m]| over that window's context (missing values skipped; m drops
  to 1 when the context is shorter than m). NaN labels are skipped, and so is any point
  whose seasonal_error is 0: gluonts divides masked arrays, which masks x/0.
- WQL: for each quantile q, sum of 2|(y - f_q)((y <= f_q) - q)| over all points divided
  by the sum of |y|; then the mean over the 9 quantiles (gluonts'
  `mean_weighted_sum_quantile_loss`, which the leaderboard reports as CRPS).
- coverage80: share of labels inside [f_0.1, f_0.9].

`relative_geomean` gives the leaderboard-style aggregate: each configuration's score
divided by seasonal-naive's, then the geometric mean over configurations.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

QUANTILES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
MEDIAN = QUANTILES.index(0.5)


def seasonal_error(context: np.ndarray, m: int) -> float:
    if m > len(context):
        m = 1
    diff = np.abs(context[m:] - context[:-m]) if m else np.abs(context)
    diff = diff[np.isfinite(diff)]
    return float(diff.mean()) if len(diff) else float("nan")


class Accumulator:
    """Sums over windows, so a whole configuration never has to sit in memory."""

    def __init__(self) -> None:
        self.scaled_abs = 0.0
        self.n_scaled = 0
        self.qloss = np.zeros(len(QUANTILES))
        self.abs_label = 0.0
        self.covered = 0
        self.n_label = 0

    def add(self, label: np.ndarray, quantiles: np.ndarray, season_err: float) -> None:
        """label [h]; quantiles [9, h] for QUANTILES."""
        ok = np.isfinite(label)
        y, f = label[ok], quantiles[:, ok]
        if not len(y):
            return
        if np.isfinite(season_err) and season_err > 0:
            self.scaled_abs += float(np.abs(y - f[MEDIAN]).sum() / season_err)
            self.n_scaled += len(y)
        q = np.asarray(QUANTILES)[:, None]
        self.qloss += (2 * np.abs((y - f) * ((y <= f) - q))).sum(axis=1)
        self.abs_label += float(np.abs(y).sum())
        self.covered += int(((y >= f[0]) & (y <= f[-1])).sum())
        self.n_label += len(y)

    def result(self) -> dict[str, float]:
        return {
            "MASE": self.scaled_abs / self.n_scaled if self.n_scaled else float("nan"),
            "WQL": float((self.qloss / self.abs_label).mean()) if self.abs_label else float("nan"),
            "coverage80": self.covered / self.n_label if self.n_label else float("nan"),
        }


def relative_geomean(scores: Sequence[float], naive: Sequence[float]) -> float:
    ratio = np.asarray(scores, float) / np.asarray(naive, float)
    ratio = ratio[np.isfinite(ratio) & (ratio > 0)]
    return float(np.exp(np.log(ratio).mean()))
