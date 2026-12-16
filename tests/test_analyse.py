import csv

import numpy as np
import pytest
import torch

from thriftcast import analyse
from thriftcast.model import ModelConfig, Thriftcast


def write(path, scores):
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config", "model", "MASE", "WQL"])
        for key, (mase, wql) in scores.items():
            w.writerow([key, path.stem, mase, wql])


def test_group_by_domain_frequency_term():
    assert analyse.group("solar/10T/long", "domain") == "Energy"
    assert analyse.group("solar/10T/long", "frequency") == "sub-hourly"
    assert analyse.group("m4_yearly/A/short", "frequency") == "monthly or longer"
    assert analyse.group("solar/10T/long", "term") == "long"
    assert analyse.group("solar/10T/long", "config") == "solar/10T/long"


def test_breakdown_and_wins_by_hand(tmp_path, monkeypatch):
    monkeypatch.setattr(analyse, "RESULTS", tmp_path)
    folder = tmp_path / "gifteval"
    folder.mkdir()
    keys = ["solar/H/short", "solar/H/long", "m4_daily/D/short"]
    write(folder / "seasonal_naive.csv", dict.fromkeys(keys, (1.0, 1.0)))
    write(folder / "a.csv", dict(zip(keys, [(0.5, 0.5), (2.0, 1.0), (0.8, 0.9)], strict=True)))
    write(folder / "b.csv", dict(zip(keys, [(0.6, 0.5), (1.0, 1.0), (0.8, 0.9)], strict=True)))
    table = analyse.breakdown(["a", "b"], by="term")
    # long: one config, a = 2.0; short: geomean(0.5, 0.8) = 0.632
    assert "| long | 1 | 2.000 / 1.000 | 1.000 / 1.000 |" in table
    assert "| short | 2 | 0.632 / 0.671 |" in table
    assert "| b | 3 | 1 | 1 | 1 |" in analyse.wins("a", ["b"])


def test_probe_fits_separable_classes():
    g = torch.Generator().manual_seed(0)
    y = torch.arange(300) % 3
    x = torch.randn(300, 5, generator=g) + 4 * torch.nn.functional.one_hot(y, 5)
    assert analyse.fit_probe(x[:200], y[:200], x[200:], y[200:]) > 0.95


def test_hidden_states_one_per_block():
    model = Thriftcast(ModelConfig(d=32, layers=3, heads=2))
    values, label = analyse.probe_series(10, 128, seed=0)
    assert values.shape == (10, 128) and set(label) <= set(range(len(analyse.PROBE_PERIODS)))
    states = analyse.hidden_states(model, values, "cpu")
    assert [s.shape for s in states] == [(10, 32)] * 3
    assert all(not b._forward_hooks for b in model.blocks)  # hooks removed
    assert np.isfinite(torch.stack(states).numpy()).all()


@pytest.mark.parametrize("seed", [0, 1])
def test_probe_series_is_seeded(seed):
    a, la = analyse.probe_series(4, 64, seed)
    b, lb = analyse.probe_series(4, 64, seed)
    assert np.array_equal(a, b) and np.array_equal(la, lb)
