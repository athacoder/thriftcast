import json
import math
from pathlib import Path

import numpy as np
import pytest

from thriftcast import study


def synthetic(alpha: float = 0.5, k: float = 2e-2, noise: float = 0.0, seed: int = 0):
    """Loss = parabola in ln params with its vertex on best = k * flops**alpha."""
    rng = np.random.default_rng(seed)
    points = {}
    for c in (h * study.GPU_HOUR for h in study.BUDGETS):
        best = k * c**alpha
        sizes = best * np.array([0.25, 0.5, 1, 2, 4])
        loss = 0.5 + 0.03 * np.log(sizes / best) ** 2 + rng.normal(0, noise, 5)
        points[c] = list(zip(sizes.tolist(), loss.tolist(), strict=True))
    return points


def test_shape_is_nearest_in_log_and_well_formed():
    for target in (2e6, 15e6, 60e6):
        cfg = study.shape(target)
        assert cfg.d % 64 == 0 and cfg.d // cfg.heads == 64 and 40 <= cfg.d / cfg.layers <= 100
        assert abs(math.log(cfg.params() / target)) < 0.25


def test_fit_recovers_vertex_and_exponent():
    result = study.fit(synthetic(), samples=50)
    for b in result["budgets"]:
        assert b["best_params"] == pytest.approx(2e-2 * b["flops"] ** 0.5, rel=1e-6)
    assert result["alpha"] == pytest.approx(0.5, abs=1e-6)


def test_bootstrap_interval_covers_the_truth_with_noise():
    result = study.fit(synthetic(alpha=0.6, k=2e-3, noise=0.002), samples=400)
    lo, hi = result["alpha_interval"]
    assert lo < 0.6 < hi and hi - lo < 0.5
    assert result["bootstrap"]["kept"] + result["bootstrap"]["dropped"] == 400


def test_no_minimum_is_reported_not_invented():
    points = {7.2e15: [(1e6, 1.0), (2e6, 0.9), (4e6, 0.8)]}  # still falling: no vertex
    result = study.fit(points)
    assert result["budgets"][0]["best_params"] is None and "alpha" not in result


def test_final_val_loss_needs_the_last_step(tmp_path: Path):
    run = tmp_path / "r"
    run.mkdir()
    (run / "config.json").write_text(json.dumps({"steps": 10}))
    rows = [{"step": 0, "val_loss": 2.0}, {"step": 9, "loss": 1.0}]
    (run / "log.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n")
    assert study.final_val_loss("r", tmp_path) is None
    with (run / "log.jsonl").open("a") as f:
        f.write(json.dumps({"step": 9, "val_loss": 0.7}) + "\n")
    assert study.final_val_loss("r", tmp_path) == 0.7


def test_extend_follows_the_rules(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(study, "PLAN", tmp_path / "plan.json")
    study.save(study.plan())
    result = study.fit(synthetic(alpha=0.5, k=1e-1), samples=20)
    new = study.extend(result, minimum=False)
    names = [r["name"] for r in new]
    assert len(new) == 13 and sum(n.startswith("mix-") for n in names) == 6
    assert {"iso-16h-x0.5", "iso-16h-x1", "iso-16h-x2", "repeat-4h-q25"} <= set(names)
    seeds = [r for r in new if r["name"].startswith("seed-")]
    assert [r["train"]["seed"] for r in seeds] == [1, 2, 3]
    assert next(r for r in new if r["name"] == "repeat-4h-q25")["train"]["data_fraction"] == 0.25
    assert all(r["stage"] == 2 for r in new)
    with pytest.raises(SystemExit):
        study.extend(result, minimum=False)


def test_minimum_extend_is_the_one_hour_mix_only(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(study, "PLAN", tmp_path / "plan.json")
    study.save(study.plan())
    new = study.extend(study.fit(synthetic(k=1e-1), samples=10), minimum=True)
    assert [r["name"] for r in new] == ["mix-1h-r75", "mix-1h-r50", "mix-1h-r0"]


def test_figure_writes_a_png(tmp_path: Path):
    path = tmp_path / "isoflop.png"
    study.figure(study.fit(synthetic(), samples=10), path)
    assert path.read_bytes()[:4] == b"\x89PNG"


def test_shape_search_counts_match_real_models():
    from thriftcast.model import ModelConfig

    one, two = (ModelConfig(d=448, layers=n, heads=7).params() for n in (1, 2))
    assert one + 5 * (two - one) == ModelConfig(d=448, layers=6, heads=7).params()
