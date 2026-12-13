"""Baseline forecasters with one interface: predict(contexts, h, season) -> [n, 9, h] quantiles.

Statistical models follow GIFT-Eval's `StatsForecastPredictor`: missing context values are
filled with gluonts' LastValueImputation, quantile q comes from statsforecast's interval at
level round(200 * (max(q, 1 - q) - 0.5)), and a model that returns NaN falls back to
seasonal-naive.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any, Protocol

import numpy as np

from thriftcast.metrics import QUANTILES

LEVELS = sorted({round(200 * (max(q, 1 - q) - 0.5)) for q in QUANTILES if q != 0.5})


class Forecaster(Protocol):
    name: str

    def predict(self, contexts: list[np.ndarray], h: int, season: int) -> np.ndarray: ...


def last_value_impute(values: np.ndarray) -> np.ndarray:
    """As gluonts LastValueImputation: forward fill; leading gaps take the first value.

    An all-NaN series becomes zeros.
    """
    values = np.asarray(values, np.float64)
    mask = np.isnan(values)
    if not mask.any():
        return values
    if mask.all():
        return np.zeros_like(values)
    idx = np.where(~mask, np.arange(len(values)), 0)
    np.maximum.accumulate(idx, out=idx)
    out = values[idx]
    lead = np.isnan(out)
    out[lead] = values[~mask][0]
    return out


def _to_quantiles(result: dict[str, np.ndarray]) -> np.ndarray:
    rows = []
    for q in QUANTILES:
        if q == 0.5:
            rows.append(result["mean"])
        else:
            level = round(200 * (max(q, 1 - q) - 0.5))
            rows.append(result[f"{'hi' if q > 0.5 else 'lo'}-{level}"])
    return np.stack(rows)


class StatsForecastModel:
    def __init__(self, name: str, make: Callable[[int], Any],
                 max_length: int | None = None) -> None:
        self.name = name
        self.make = make
        self.max_length = max_length

    def predict(self, contexts: list[np.ndarray], h: int, season: int) -> np.ndarray:
        from statsforecast.models import SeasonalNaive

        out = np.empty((len(contexts), len(QUANTILES), h))
        for i, context in enumerate(contexts):
            y = last_value_impute(context)
            if self.max_length is not None:
                y = y[-self.max_length:]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    q = _to_quantiles(self.make(season).forecast(y=y, h=h, level=LEVELS))
                except Exception:  # statsforecast's own fallback path in GIFT-Eval
                    q = np.full((len(QUANTILES), h), np.nan)
                if not np.isfinite(q).all():
                    q = _to_quantiles(SeasonalNaive(season_length=season).forecast(
                        y=y, h=h, level=LEVELS))
            out[i] = q
        return out


def seasonal_naive() -> StatsForecastModel:
    from statsforecast.models import SeasonalNaive

    return StatsForecastModel("seasonal_naive", lambda m: SeasonalNaive(season_length=m))


def auto_ets() -> StatsForecastModel:
    from statsforecast.models import AutoETS

    return StatsForecastModel("auto_ets", lambda m: AutoETS(season_length=m), max_length=1000)


def auto_arima() -> StatsForecastModel:
    from statsforecast.models import AutoARIMA

    return StatsForecastModel("auto_arima", lambda m: AutoARIMA(season_length=m),
                              max_length=1000)


class LightGBMDirect:
    """Global gradient-boosted trees fit on each batch of series, one model per quantile.

    Each row is (origin, step k): features are the last `lags` values before the origin,
    k, k's position in the season and the seasonal-naive value for that step, all divided
    by the series' mean absolute level; the target is the value k steps on. Training rows
    are sampled from the contexts only, so labels are never seen.
    """

    name = "lightgbm"
    batch_size = 1024  # training dominates the cost, so fewer, larger batches

    def __init__(self, lags: int = 64, rows: int = 30_000, trees: int = 200,
                 max_context: int = 4096, seed: int = 0) -> None:
        self.lags, self.rows, self.trees = lags, rows, trees
        self.max_context, self.seed = max_context, seed

    def _features(self, x: np.ndarray, origins: np.ndarray, steps: np.ndarray,
                  m: int) -> np.ndarray:
        lag_idx = origins[:, None] + np.arange(-self.lags, 0)
        naive = x[origins - m + (steps - 1) % m]
        return np.column_stack([x[lag_idx], steps, (steps - 1) % m, naive])

    def predict(self, contexts: list[np.ndarray], h: int, season: int) -> np.ndarray:
        import lightgbm as lgb

        rng = np.random.default_rng(self.seed)
        prepared = []
        for context in contexts:
            raw = np.asarray(context[-self.max_context:], np.float64)
            x = last_value_impute(raw)
            level = np.abs(x[-512:]).mean()
            scale = level if level > 0 else 1.0
            m = season if len(x) >= 2 * season + h else 1
            # short series: repeat the first value so every series yields training rows
            pad = max(0, self.lags + max(m, 1) + h - len(x))
            x = np.pad(x, (pad, 0), mode="edge") / scale
            y = np.pad(raw, (pad, 0), constant_values=np.nan) / scale
            prepared.append((x, y, scale, m))

        per_series = max(1, self.rows // len(prepared))
        feats, targets = [], []
        for x, y, _, m in prepared:
            steps = rng.integers(1, h + 1, per_series)
            low = max(self.lags, m)
            origins = rng.integers(low, len(x) - steps + 1)
            target = y[origins + steps - 1]
            ok = np.isfinite(target)
            feats.append(self._features(x, origins[ok], steps[ok], m))
            targets.append(target[ok])
        train_x, train_y = np.concatenate(feats), np.concatenate(targets)

        steps = np.arange(1, h + 1)
        test_x = np.concatenate([
            self._features(x, np.full(h, len(x)), steps, m) for x, _, _, m in prepared])
        out = np.empty((len(QUANTILES), len(prepared) * h))
        data = lgb.Dataset(train_x, train_y, free_raw_data=False)
        for i, q in enumerate(QUANTILES):
            params = {"objective": "quantile", "alpha": q, "learning_rate": 0.05,
                      "num_leaves": 31, "verbose": -1, "seed": self.seed}
            out[i] = lgb.train(params, data, num_boost_round=self.trees).predict(test_x)
        out.sort(axis=0)  # independent quantile models can cross
        scales = np.array([float(s) for _, _, s, _ in prepared])[:, None, None]
        result: np.ndarray = out.reshape(len(QUANTILES), len(prepared), h).transpose(1, 0, 2)
        result *= scales
        return result


def gpu_batch(h: int) -> int:
    """Series per GPU call. Bolt-small at batch 256 and h=480 needed 11.7 GB on this 6 GB
    card; Windows then spills into shared memory and runs about 100x slower. Batch 32 at
    h=480 peaked at 1.4 GB."""
    return max(8, min(256, 16_384 // h))


class Chronos:
    """A Chronos-Bolt, Chronos-2 or Chronos-3 checkpoint, run as GIFT-Eval's chronos notebook does:
    float32 on the GPU, raw context with NaNs left for the model to handle."""

    def __init__(self, name: str, repo: str) -> None:
        self.name = name
        self.repo = repo
        self._pipeline: Any = None

    def predict(self, contexts: list[np.ndarray], h: int, season: int) -> np.ndarray:
        import torch
        from chronos import BaseChronosPipeline

        if self._pipeline is None:
            self._pipeline = BaseChronosPipeline.from_pretrained(self.repo, device_map="cuda")
        size = gpu_batch(h)
        parts = []
        for i in range(0, len(contexts), size):
            quantiles, _ = self._pipeline.predict_quantiles(
                [torch.tensor(c) for c in contexts[i:i + size]], prediction_length=h,
                quantile_levels=list(QUANTILES))
            if isinstance(quantiles, list):  # Chronos-2 and 3: one [variates, h, q] per series
                quantiles = torch.cat([q[:1] for q in quantiles])
            parts.append(quantiles.float().cpu().numpy())
        return np.concatenate(parts).transpose(0, 2, 1)


class Toto:
    """Toto 2.0 through its own GluonTS predictor with the GIFT-Eval notebook's settings
    (context 4096), fed one univariate series per entry."""

    def __init__(self, name: str, repo: str) -> None:
        self.name = name
        self.repo = repo
        self._model: Any = None
        self._predictors: dict[int, Any] = {}

    def predict(self, contexts: list[np.ndarray], h: int, season: int) -> np.ndarray:
        import pandas as pd
        from toto2 import Toto2GluonTSModel, Toto2GluonTSModelConfig, Toto2Model

        if self._model is None:
            self._model = Toto2Model.from_pretrained(self.repo, map_location="cuda")
            self._model = self._model.to("cuda").eval()
        if h not in self._predictors:
            config = Toto2GluonTSModelConfig(prediction_length=h, context_length=4096,
                                             target_dim=1)
            wrapped = Toto2GluonTSModel(self._model, config).to("cuda").eval()
            self._predictors[h] = wrapped.create_predictor(batch_size=gpu_batch(h), device="cuda")
        start = pd.Period("2000-01-01", freq="D")  # Toto does not use calendar features
        entries = [{"target": np.asarray(c, np.float32), "start": start} for c in contexts]
        forecasts = self._predictors[h].predict(entries)
        return np.stack([np.stack([f.quantile(q) for q in QUANTILES]) for f in forecasts])


MODELS: dict[str, Callable[[], Forecaster]] = {
    "seasonal_naive": seasonal_naive,
    "auto_ets": auto_ets,
    "auto_arima": auto_arima,
    "lightgbm": LightGBMDirect,
    "chronos_bolt_tiny": lambda: Chronos("chronos_bolt_tiny", "amazon/chronos-bolt-tiny"),
    "chronos_bolt_mini": lambda: Chronos("chronos_bolt_mini", "amazon/chronos-bolt-mini"),
    "chronos_bolt_small": lambda: Chronos("chronos_bolt_small", "amazon/chronos-bolt-small"),
    "chronos_2_small": lambda: Chronos("chronos_2_small", "autogluon/chronos-2-small"),
    "chronos_3_tiny": lambda: Chronos("chronos_3_tiny", "amazon/chronos-3-tiny"),
    "chronos_3_mini": lambda: Chronos("chronos_3_mini", "amazon/chronos-3-mini"),
    "toto_2_4m": lambda: Toto("toto_2_4m", "Datadog/Toto-2.0-4m"),
    "toto_2_22m": lambda: Toto("toto_2_22m", "Datadog/Toto-2.0-22m"),
}
