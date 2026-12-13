import json
from pathlib import Path

import numpy as np
import pytest

from test_data import write_store
from thriftcast.model import ModelConfig
from thriftcast.train import TrainConfig, lr_at, steps_for_flops, train


def stores(tmp_path: Path) -> tuple[Path, Path]:
    rng = np.random.default_rng(0)
    t = np.arange(3000)
    real = [(g, 10 + np.sin(2 * np.pi * t / 24) + rng.normal(0, 0.1, 3000))
            for g in ("a", "b", "val") for _ in range(4)]
    synth = [("s", rng.normal(0, 1, 2000).cumsum()) for _ in range(4)]
    return write_store(tmp_path / "real", real), write_store(tmp_path / "synth", synth)


def config(real: Path, synth: Path, name: str) -> TrainConfig:
    return TrainConfig(name, ModelConfig(d=32, layers=2, heads=2), steps=6, batch=4, accum=2,
                       warmup=2, eval_every=3, ckpt_every=100, val_batches=1,
                       corpus=str(real), synth=str(synth))


def test_resume_matches_an_unbroken_run(tmp_path: Path) -> None:
    real, synth = stores(tmp_path)
    runs = tmp_path / "runs"
    unbroken = train(config(real, synth, "a"), device="cpu", runs=runs,
                     validation_groups=["val"])
    first = train(config(real, synth, "b"), device="cpu", runs=runs, stop_after=3,
                  validation_groups=["val"])
    rest = train(config(real, synth, "b"), device="cpu", runs=runs, resume=True,
                 validation_groups=["val"])
    assert len(unbroken) == 6 and len(first) == 3 and len(rest) == 3
    assert first + rest == unbroken
    log = [json.loads(line) for line in (runs / "a" / "log.jsonl").open()]
    assert any("val_loss" in row for row in log)


def test_lr_schedule():
    cfg = TrainConfig("x", steps=1000, warmup=100, lr=1e-3, min_lr_ratio=0.1)
    assert lr_at(cfg, 0) == pytest.approx(1e-5)
    assert lr_at(cfg, 99) == pytest.approx(1e-3)
    assert lr_at(cfg, 999) == pytest.approx(1e-4, rel=1e-3)
    assert lr_at(cfg, 550) == pytest.approx(0.55e-3, rel=1e-2)


def test_steps_for_flops_inverts_the_budget():
    cfg = TrainConfig("x", ModelConfig(d=64, layers=2, heads=2), batch=8)
    steps = steps_for_flops(cfg, 1e12)
    assert steps > 0
    assert steps_for_flops(cfg, 2e12) == pytest.approx(2 * steps, abs=1)


def test_point_head_run_stores_calibration(tmp_path: Path) -> None:
    import torch

    real, synth = stores(tmp_path)
    cfg = TrainConfig("p", ModelConfig(d=32, layers=2, heads=2, head="point", context=64),
                      steps=2, batch=4, warmup=1, val_batches=1, corpus=str(real),
                      synth=str(synth))
    train(cfg, device="cpu", runs=tmp_path / "runs", validation_groups=["val"])
    state = torch.load(tmp_path / "runs" / "p" / "ckpt.pt", weights_only=False)
    assert state["calibration"].shape == (64, 9)
