import math

import numpy as np
import pytest

from thriftcast.baselines import LEVELS, last_value_impute, seasonal_naive
from thriftcast.gifteval import Config, base_freq, configs, seasonality
from thriftcast.metrics import QUANTILES, Accumulator, relative_geomean, seasonal_error


def test_seasonal_error_skips_nan_and_shrinks_season():
    assert seasonal_error(np.array([1.0, 2, 4, 7]), 1) == pytest.approx(2.0)
    assert seasonal_error(np.array([1.0, np.nan, 4, 7]), 1) == pytest.approx(3.0)
    assert seasonal_error(np.array([1.0, 3]), 12) == pytest.approx(2.0)


def test_accumulator_by_hand():
    label = np.array([10.0, 20.0, np.nan])
    quantiles = np.tile(np.array([8.0, 22.0, 5.0]), (len(QUANTILES), 1))
    acc = Accumulator()
    acc.add(label, quantiles, season_err=2.0)
    r = acc.result()
    assert r["MASE"] == pytest.approx((2 / 2 + 2 / 2) / 2)
    # every quantile equals the forecast, so each q loss is 2|e|*(q or 1-q); mean over q is 1|e|
    assert r["WQL"] == pytest.approx((2 + 2) / 30)
    assert r["coverage80"] == pytest.approx(0.0)
    wide = Accumulator()
    wide.add(np.array([10.0, 20.0]), np.linspace([0, 0], [15, 15], 9), season_err=1.0)
    assert wide.result()["coverage80"] == pytest.approx(0.5)


def test_zero_seasonal_error_drops_points_from_mase_only():
    acc = Accumulator()
    acc.add(np.array([1.0]), np.full((9, 1), 2.0), season_err=0.0)
    acc.add(np.array([1.0]), np.full((9, 1), 3.0), season_err=1.0)
    r = acc.result()
    assert r["MASE"] == pytest.approx(2.0)
    assert r["WQL"] == pytest.approx(3 / 2)


def test_relative_geomean():
    assert relative_geomean([2.0, 0.5], [1.0, 1.0]) == pytest.approx(1.0)
    assert relative_geomean([4.0, 1.0], [1.0, 1.0]) == pytest.approx(2.0)


def test_last_value_impute():
    out = last_value_impute(np.array([np.nan, 2.0, np.nan, 5.0, np.nan]))
    assert out.tolist() == [2.0, 2.0, 2.0, 5.0, 5.0]
    assert last_value_impute(np.array([np.nan, np.nan])).tolist() == [0.0, 0.0]


def test_levels_and_seasonal_naive_quantiles():
    assert LEVELS == [20, 40, 60, 80]
    y = np.tile([1.0, 2.0, 3.0, 4.0], 10) + np.random.default_rng(0).normal(0, 0.1, 40)
    q = seasonal_naive().predict([y], h=6, season=4)[0]
    assert q.shape == (9, 6)
    assert np.allclose(q[4], np.r_[y[-4:], y[-4:-2]])
    assert (np.diff(q, axis=0) >= 0).all()


def test_frequencies_match_gluonts():
    assert base_freq("15T") == ("T", 15)
    assert base_freq("W-SUN") == ("W", 1)
    assert seasonality("15T") == 96
    assert seasonality("H") == 24
    assert seasonality("10S") == 360
    assert seasonality("7T") == 1  # 1440 is not a multiple of 7
    assert seasonality("Q-DEC") == 4


def test_config_list_matches_leaderboard():
    cs = configs()
    assert len(cs) == 97
    assert len({c.key for c in cs}) == 97
    assert Config("saugeenday/D", "short").key == "saugeen/D/short"
    assert Config("m4_yearly", "short").key == "m4_yearly/A/short"
    assert math.isclose(sum(c.term == "short" for c in cs), 55)


def test_lightgbm_learns_a_season_without_seeing_labels():
    from thriftcast.baselines import LightGBMDirect

    rng = np.random.default_rng(0)
    t = np.arange(400)
    contexts = [(5 + i) * (1 + 0.5 * np.sin(2 * np.pi * t / 12)) + rng.normal(0, 0.2, 400)
                for i in range(20)]
    q = LightGBMDirect(rows=5_000, trees=50).predict(contexts, h=12, season=12)
    assert q.shape == (20, 9, 12)
    assert (np.diff(q, axis=1) >= 0).all()
    future = np.array([(5 + i) * (1 + 0.5 * np.sin(2 * np.pi * np.arange(400, 412) / 12))
                       for i in range(20)])
    assert np.abs(q[:, 4] - future).mean() < 0.15 * np.abs(future).mean()
    short = LightGBMDirect(rows=500, trees=10).predict([np.array([1.0, np.nan, 3.0])], 6, 1)
    assert np.isfinite(short).all()
