import numpy as np
import pytest
import torch

from thriftcast import synth

N, LENGTH = 2000, 1024


def rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


def test_trend_without_changes_is_linear_with_requested_spread() -> None:
    x = synth.trend(rng(), N, LENGTH, slope_sd=2.0, max_changes=0)
    t = np.linspace(0, 1, LENGTH)
    slopes = np.polyfit(t, x.T, 1)[0]
    residual = x - np.outer(slopes, t)
    assert np.abs(residual).max() < 1e-9  # straight lines through 0
    assert slopes.std() == pytest.approx(2.0, rel=0.1)


def test_trend_change_points_bend_the_line() -> None:
    x = synth.trend(rng(), N, LENGTH, max_changes=2)
    t = np.linspace(0, 1, LENGTH)
    straight = np.polyfit(t, x.T, 1)
    residual = x - (np.outer(straight[0], t) + straight[1][:, None])
    assert (np.abs(residual).max(axis=1) > 1e-3).mean() > 0.5


def test_seasonality_peaks_at_its_period() -> None:
    periods = np.full(N, 24)
    x = synth.seasonality(rng(), N, LENGTH, periods, harmonics=1)
    power = np.abs(np.fft.rfft(x, axis=1)) ** 2
    peak_freq = np.fft.rfftfreq(LENGTH)[power.argmax(axis=1)]
    assert np.allclose(1 / peak_freq, 24, rtol=0.03)


def test_noise_has_requested_sd_and_autocorrelation() -> None:
    sd, ar = np.full(N, 0.5), np.full(N, 0.7)
    x = synth.noise(rng(), N, LENGTH, sd=sd, ar=ar, heavy=np.zeros(N, bool))
    assert x.mean() == pytest.approx(0, abs=0.01)
    assert x.std() == pytest.approx(0.5, rel=0.05)
    lag1 = np.mean([np.corrcoef(r[:-1], r[1:])[0, 1] for r in x[:200]])
    assert lag1 == pytest.approx(0.7, abs=0.05)


def test_heavy_noise_has_fat_tails_but_same_sd() -> None:
    sd, ar = np.ones(N), np.zeros(N)
    normal = synth.noise(rng(1), N, LENGTH, sd=sd, ar=ar, heavy=np.zeros(N, bool))
    heavy = synth.noise(rng(1), N, LENGTH, sd=sd, ar=ar, heavy=np.ones(N, bool))
    assert heavy.std() == pytest.approx(1.0, rel=0.1)
    assert (np.abs(heavy) > 4).mean() > 10 * (np.abs(normal) > 4).mean()


def test_regime_switch_happens_once_and_only_when_drawn() -> None:
    level, scale = synth.regime_switch(rng(), N, LENGTH, prob=0.5)
    switched = (np.diff(level, axis=1) != 0).sum(axis=1)
    assert set(np.unique(switched)) <= {0, 1}
    assert switched.mean() == pytest.approx(0.5, abs=0.05)
    assert ((scale != 1).any(axis=1) <= (switched == 1)).all()


def test_structural_is_seeded_and_finite() -> None:
    a = synth.structural(rng(7), 100, LENGTH)
    b = synth.structural(rng(7), 100, LENGTH)
    assert a.dtype == np.float32 and a.shape == (100, LENGTH)
    assert np.isfinite(a).all()
    assert np.array_equal(a, b)


def test_bank_matches_the_chronos_table() -> None:
    assert len(synth.BANK) == 31
    assert sum(name == "periodic" for name, _ in synth.BANK) == 19


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="KernelSynth uses the GPU")


@cuda
def test_periodic_kernel_gives_periodic_samples() -> None:
    k = synth.kernel_matrix("periodic", 24.0, LENGTH)
    k = k + synth.JITTER * torch.eye(LENGTH, device="cuda")
    chol = torch.linalg.cholesky(k)
    x = (chol @ torch.randn(LENGTH, 50, device="cuda")).T.cpu().numpy()
    assert np.abs(x[:, 24:] - x[:, :-24]).mean() < 0.2 * np.abs(x).mean()


@cuda
def test_kernel_synth_returns_finite_seeded_series() -> None:
    a = synth.kernel_synth(rng(3), 64, LENGTH)
    b = synth.kernel_synth(rng(3), 64, LENGTH)
    assert a.shape[1] == LENGTH and len(a) >= 60  # a few may fail Cholesky and be dropped
    assert np.isfinite(a).all()
    assert np.allclose(a, b, atol=1e-4)
