import numpy as np
import pytest
import torch

from thriftcast.model import (
    ModelConfig,
    Thriftcast,
    calibrate,
    causal_scale,
    forecast,
    pinball_loss,
)

TINY = ModelConfig(d=32, layers=2, heads=2)


def series(batch: int, patches: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(patches * 16, dtype=torch.float32)
    level = 10 + 5 * torch.rand(batch, 1, generator=g)
    return level * (1 + 0.3 * torch.sin(2 * torch.pi * t / 24)) + torch.randn(
        batch, patches * 16, generator=g)


def test_shapes():
    torch.manual_seed(0)
    q, loc, scale = Thriftcast(TINY)(series(3, 8))
    assert q.shape == (3, 8, 16, 9)
    assert loc.shape == scale.shape == (3, 8)


def test_causal_scale_uses_points_up_to_each_patch():
    v = torch.tensor([[1.0] * 16 + [3.0] * 16])
    loc, scale = causal_scale(v, 16)
    assert loc.tolist() == [[1.0, 2.0]]
    assert scale[0, 0] == pytest.approx(1e-3 * 1 + 1e-6)  # flat patch: the floor
    assert scale[0, 1] == pytest.approx(1.0)
    gap = torch.full((1, 32), float("nan"))
    gap[0, 20:] = 4.0
    loc, scale = causal_scale(gap, 16)
    assert loc.tolist() == [[0.0, 4.0]] and scale[0, 0] == 1.0


def test_future_values_do_not_change_past_outputs():
    torch.manual_seed(0)
    model = Thriftcast(TINY).eval()
    v = series(2, 8)
    changed = v.clone()
    changed[:, 5 * 16 + 3] += 1000.0  # a point in patch 5
    q1, loc1, s1 = model(v)
    q2, loc2, s2 = model(changed)
    assert torch.allclose(q1[:, :5], q2[:, :5], atol=1e-5)
    assert torch.equal(loc1[:, :5], loc2[:, :5]) and torch.equal(s1[:, :5], s2[:, :5])
    assert not torch.allclose(q1[:, 5:], q2[:, 5:])


def test_missing_values_and_padding_are_handled():
    torch.manual_seed(0)
    v = series(2, 8)
    v[0, :40] = float("nan")  # left padding
    v[1, 70:75] = float("nan")  # gap
    q, loc, scale = Thriftcast(TINY)(v)
    loss = pinball_loss(v, q, loc, scale)
    assert torch.isfinite(q).all() and torch.isfinite(loss)
    loss.backward()  # type: ignore[no-untyped-call]


def test_tiny_model_overfits_one_batch():
    torch.manual_seed(0)
    model = Thriftcast(TINY)
    v = series(8, 8)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = None
    for _ in range(300):
        q, loc, scale = model(v)
        loss = pinball_loss(v, q, loc, scale)
        first = first if first is not None else float(loss.detach())
        opt.zero_grad()
        loss.backward()  # type: ignore[no-untyped-call]
        opt.step()
    assert float(loss.detach()) < 0.25 * first


def test_forecast_shapes_and_order():
    torch.manual_seed(0)
    model = Thriftcast(TINY)
    contexts = [np.sin(np.arange(300) / 4), np.arange(10.0), np.r_[np.full(5, np.nan), 1.0, 2.0]]
    out = forecast(model, contexts, h=40, device="cpu")
    assert out.shape == (3, 9, 40)
    assert np.isfinite(out).all()
    assert (np.diff(out, axis=1) >= 0).all()


VARIANTS = {
    "bins": dict(tokens="bins", patch=1, context=64),
    "encoder": dict(arch="encoder", context=64),
    "no-norm": dict(norm=False, context=64),
    "point": dict(head="point", context=64),
    "patch8": dict(patch=8, context=64),
    "patch32": dict(patch=32, context=64),
}


@pytest.mark.parametrize("name", VARIANTS)
def test_variant_learns_and_forecasts(name):
    torch.manual_seed(0)
    config = ModelConfig(d=32, layers=2, heads=2, **VARIANTS[name])
    model = Thriftcast(config)
    v = series(8, 8)[:, -config.window():]
    v[0, :10] = float("nan")
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    losses = []
    for _ in range(60):
        loss = model.loss(v)
        opt.zero_grad()
        loss.backward()  # type: ignore[no-untyped-call]
        opt.step()
        losses.append(float(loss.detach()))
    assert np.isfinite(losses).all() and losses[-1] < 0.8 * losses[0]
    out = forecast(model, [np.sin(np.arange(200) / 4), np.arange(10.0)], h=70, device="cpu")
    assert out.shape == (2, 9, 70) and np.isfinite(out).all()
    assert (np.diff(out, axis=1) >= 0).all()


def test_bins_round_trip_within_half_a_bin():
    model = Thriftcast(ModelConfig(d=32, layers=2, heads=2, tokens="bins", patch=1))
    z = torch.linspace(-14.9, 14.9, 1000)
    back = model.centers[torch.bucketize(z, model.edges)]
    assert (back - z).abs().max() <= 15.0 / (4094 - 1) + 1e-6


def test_bins_decoder_is_causal():
    torch.manual_seed(0)
    model = Thriftcast(ModelConfig(d=32, layers=2, heads=2, tokens="bins", patch=1)).eval()
    v = series(2, 4)
    changed = v.clone()
    changed[:, 40] += 1000.0
    a, b = model(v)[0], model(changed)[0]
    assert torch.allclose(a[:, :40], b[:, :40], atol=1e-5)


def test_encoder_ignores_padding_position_but_sees_whole_context():
    torch.manual_seed(0)
    model = Thriftcast(ModelConfig(d=32, layers=2, heads=2, arch="encoder", context=64)).eval()
    v = series(2, 4)
    changed = v.clone()
    changed[:, 5] += 3.0  # an early point moves every horizon output: attention is two-way
    q1, q2 = model(v)[0], model(changed)[0]
    assert q1.shape == (2, 4, 16, 9) and not torch.allclose(q1, q2)


def test_point_head_conformal_offsets():
    torch.manual_seed(0)
    model = Thriftcast(ModelConfig(d=32, layers=2, heads=2, head="point", context=64))
    rng = np.random.default_rng(0)
    windows = (10 + rng.normal(0, 1, (200, 128))).astype(np.float32)
    offsets = calibrate(model, windows, "cpu")
    assert offsets.shape == (64, 9) and (np.diff(offsets, axis=1) >= 0).all()
    plain = forecast(model, list(windows[:3, :64]), 80, "cpu")
    assert np.allclose(plain, plain[:, :1])  # no calibration: every row is the median
    wide = forecast(model, list(windows[:3, :64]), 80, "cpu", offsets)
    assert (wide[:, -1] > wide[:, 0]).all()
    scale = windows[:3, :64].std(axis=1)
    rows = np.minimum(np.arange(80), 63)  # leads past the calibrated 64 reuse the last
    assert np.allclose(wide - plain, scale[:, None, None] * offsets[rows].T[None], atol=1e-3)
