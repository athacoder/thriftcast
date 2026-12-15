"""The public API.

    import thriftcast
    model = thriftcast.load("release/thriftcast-5m")   # release folder, checkpoint or HF repo
    fc = model.forecast(series, horizon=12)            # series: array, list or pandas Series
    fc.median, fc.interval(0.8), fc.to_frame()

    thriftcast.forecast(series, 12, model="release/thriftcast-5m")   # one call

A release folder holds `model.safetensors` (weights only) and `config.json` (the model
config, and the point head's conformal offsets if it has one).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from thriftcast.metrics import QUANTILES
from thriftcast.model import MEDIAN, ModelConfig, Thriftcast
from thriftcast.model import forecast as _forecast

WEIGHTS, CONFIG = "model.safetensors", "config.json"
FORMAT = 1
CHUNK = 256


@dataclass
class Forecast:
    quantiles: np.ndarray  # [9, horizon], levels 0.1 ... 0.9
    index: pd.Index | None = None

    @property
    def median(self) -> np.ndarray:
        result: np.ndarray = self.quantiles[MEDIAN]
        return result

    def interval(self, coverage: float = 0.8) -> tuple[np.ndarray, np.ndarray]:
        """Central interval from the predicted quantiles: 0.2, 0.4, 0.6 or 0.8."""
        lo = round((1 - coverage) / 2, 6)
        if lo not in QUANTILES or coverage <= 0:
            raise ValueError("coverage must be 0.2, 0.4, 0.6 or 0.8")
        return self.quantiles[QUANTILES.index(lo)], self.quantiles[QUANTILES.index(1 - lo)]

    def to_frame(self) -> pd.DataFrame:
        cols = [f"q{round(q * 100)}" for q in QUANTILES]
        return pd.DataFrame(self.quantiles.T, columns=cols, index=self.index)


def _future_index(series: Any, horizon: int) -> pd.Index | None:
    if not isinstance(series, pd.Series) or not isinstance(series.index, pd.DatetimeIndex):
        return None
    freq = series.index.freq or (pd.infer_freq(series.index) if len(series) > 2 else None)
    if freq is None:
        return None
    return pd.date_range(series.index[-1], periods=horizon + 1, freq=freq)[1:]


class Model:
    def __init__(self, model: Thriftcast, calibration: np.ndarray | None,
                 device: str) -> None:
        self.net, self.calibration, self.device = model.to(device).eval(), calibration, device

    @property
    def config(self) -> ModelConfig:
        return self.net.config

    def forecast(self, series: Any, horizon: int) -> Forecast | list[Forecast]:
        """One series (array-like or pandas Series, NaN for missing) gives one Forecast; a
        list of series gives a list. Only the last `config.context` points are read."""
        if horizon < 1:
            raise ValueError("horizon must be at least 1")
        many = isinstance(series, list) and len(series) > 0 and not np.isscalar(series[0])
        items = series if many else [series]
        arrays = [np.asarray(s, np.float64).ravel() for s in items]
        for i, a in enumerate(arrays):
            if not np.isfinite(a).any():
                raise ValueError(f"series {i} has no finite values")
        out = []
        for start in range(0, len(arrays), CHUNK):
            q = _forecast(self.net, arrays[start:start + CHUNK], horizon, self.device,
                          self.calibration)
            out += [Forecast(x, _future_index(s, horizon))
                    for x, s in zip(q, items[start:start + CHUNK], strict=True)]
        return out if many else out[0]

    def save(self, folder: str | Path) -> Path:
        from safetensors.torch import save_file

        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        state = {k: v.detach().cpu().contiguous() for k, v in self.net.state_dict().items()}
        save_file(state, folder / WEIGHTS)
        meta = {"format": FORMAT, "model_config": asdict(self.config),
                "calibration": None if self.calibration is None
                else np.asarray(self.calibration).tolist()}
        (folder / CONFIG).write_text(json.dumps(meta, indent=2) + "\n")
        return folder


def _device(device: str | None) -> str:
    return device or ("cuda" if torch.cuda.is_available() else "cpu")


def load(source: str | Path, device: str | None = None) -> Model:
    """A release folder, a training checkpoint (.pt or a run folder holding ckpt.pt), or a
    Hugging Face repo id holding a release."""
    dev = _device(device)
    path = Path(source)
    if path.is_dir() and (path / "ckpt.pt").exists():
        path = path / "ckpt.pt"
    if path.is_file():
        state = torch.load(path, map_location="cpu", weights_only=False)
        net = Thriftcast(ModelConfig(**state["model_config"]))
        net.load_state_dict(state["model"])
        return Model(net, state.get("calibration"), dev)
    if not (path / CONFIG).exists():
        from huggingface_hub import snapshot_download

        path = Path(snapshot_download(str(source), allow_patterns=[CONFIG, WEIGHTS]))
    from safetensors.torch import load_file

    meta = json.loads((path / CONFIG).read_text())
    if meta.get("format") != FORMAT:
        raise ValueError(f"{path / CONFIG}: unknown release format {meta.get('format')}")
    net = Thriftcast(ModelConfig(**meta["model_config"]))
    net.load_state_dict(load_file(path / WEIGHTS))
    cal = meta.get("calibration")
    return Model(net, None if cal is None else np.asarray(cal, np.float32), dev)


@cache
def _cached(source: str, device: str) -> Model:
    return load(source, device)


def forecast(series: Any, horizon: int, model: str | Path,
             device: str | None = None) -> Forecast | list[Forecast]:
    """Load `model` once per process and forecast; see Model.forecast."""
    return _cached(str(model), _device(device)).forecast(series, horizon)
