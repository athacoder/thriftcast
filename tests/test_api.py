from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

import thriftcast
from thriftcast.model import ModelConfig, Thriftcast

TINY = ModelConfig(d=32, layers=2, heads=2)


def model(config: ModelConfig = TINY) -> thriftcast.Model:
    torch.manual_seed(0)
    return thriftcast.Model(Thriftcast(config), None, "cpu")


def test_one_series_and_many():
    m = model()
    one = m.forecast(np.sin(np.arange(100) / 3), horizon=20)
    assert isinstance(one, thriftcast.Forecast) and one.quantiles.shape == (9, 20)
    many = m.forecast([np.arange(50.0), [1.0, np.nan, 3.0]], horizon=5)
    assert isinstance(many, list) and [f.quantiles.shape for f in many] == [(9, 5)] * 2
    assert np.allclose(many[0].quantiles, m.forecast(np.arange(50.0), 5).quantiles)


def test_plain_list_is_one_series():
    f = model().forecast([1.0, 2.0, 3.0, 4.0], horizon=3)
    assert isinstance(f, thriftcast.Forecast)


def test_dated_series_gets_future_dates():
    s = pd.Series(np.arange(24.0), index=pd.date_range("2024-01-01", periods=24, freq="MS"))
    f = model().forecast(s, horizon=3)
    assert list(f.index) == list(pd.date_range("2026-01-01", periods=3, freq="MS"))
    frame = f.to_frame()
    assert list(frame.columns) == [f"q{q}" for q in range(10, 100, 10)]
    lo, hi = f.interval(0.8)
    assert (lo <= f.median).all() and (f.median <= hi).all()
    with pytest.raises(ValueError):
        f.interval(0.9)


def test_bad_input_is_refused():
    with pytest.raises(ValueError):
        model().forecast([np.nan, np.nan], horizon=3)
    with pytest.raises(ValueError):
        model().forecast([1.0, 2.0], horizon=0)


def test_release_round_trip_matches_checkpoint(tmp_path: Path):
    m = model(ModelConfig(d=32, layers=2, heads=2, head="point"))
    m.calibration = np.linspace(-1, 1, 64 * 9, dtype=np.float32).reshape(64, 9)
    torch.save({"model": m.net.state_dict(), "model_config": vars(m.config),
                "calibration": m.calibration}, tmp_path / "ckpt.pt")
    folder = m.save(tmp_path / "release")
    series = np.cos(np.arange(80) / 5) * 10
    want = m.forecast(series, 30).quantiles
    for source in (folder, tmp_path / "ckpt.pt", tmp_path):
        got = thriftcast.load(source, device="cpu").forecast(series, 30).quantiles
        assert np.allclose(got, want, atol=1e-5)
    assert np.allclose(thriftcast.forecast(series, 30, model=folder, device="cpu").quantiles,
                       want, atol=1e-5)
