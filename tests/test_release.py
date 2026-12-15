import json
from pathlib import Path

import numpy as np
import torch

import thriftcast
from test_data import write_store
from thriftcast import release
from thriftcast.model import ModelConfig, Thriftcast


def checkpoint(tmp_path: Path) -> Path:
    torch.manual_seed(0)
    config = ModelConfig(d=32, layers=2, heads=2)
    run = tmp_path / "runs" / "tiny"
    run.mkdir(parents=True)
    torch.save({"model": Thriftcast(config).state_dict(), "model_config": vars(config)},
               run / "ckpt.pt")
    (run / "config.json").write_text(json.dumps(
        {"steps": 10, "batch": 4, "accum": 2, "real_fraction": 0.75, "seed": 0}))
    return run


def test_export_writes_weights_and_card(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(release, "RESULTS", tmp_path / "results")
    run = checkpoint(tmp_path)
    out = release.export(str(run), tmp_path / "release")
    assert {p.name for p in out.iterdir()} == {"model.safetensors", "config.json", "README.md"}
    text = (out / "README.md").read_text(encoding="utf-8")
    assert "license: other" in text and "not scored" in text and "Research use only" in text
    assert "10 steps of 8 windows" in text
    series = np.sin(np.arange(60) / 3)
    a = thriftcast.load(out, "cpu").forecast(series, 7).quantiles
    b = thriftcast.load(run, "cpu").forecast(series, 7).quantiles
    assert np.allclose(a, b, atol=1e-5)


def test_card_scores_relative_to_seasonal_naive(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(release, "RESULTS", tmp_path)
    (tmp_path / "validation").mkdir()
    for name, scale in (("seasonal_naive", 1.0), ("tiny", 0.5)):
        rows = "".join(f"g{i},{name},{scale * (i + 1)},{scale * 0.1 * (i + 1)}\n"
                       for i in range(2))
        (tmp_path / "validation" / f"{name}.csv").write_text("config,model,MASE,WQL\n" + rows)
    assert release.score_rows("tiny")[0] == "| 8 held-out pretraining groups | 0.500 | 0.500 | 2 |"


def test_demo_holds_back_the_last_points(tmp_path: Path, monkeypatch):
    rng = np.random.default_rng(0)
    rows = [("food_prices", 40 + rng.normal(0, 1, 120).cumsum()) for _ in range(8)]
    store = write_store(tmp_path / "indian", rows)
    lines = (store / "series.jsonl").read_text().splitlines()
    fixed = []
    for i, line in enumerate(lines):
        r = json.loads(line)
        r["item"], r["freq"] = f"Market{i}|Food{i % 7}|Retail|KG", "M"
        fixed.append(json.dumps(r))
    (store / "series.jsonl").write_text("\n".join(fixed) + "\n")
    monkeypatch.setattr(release, "INDIAN", store)
    out = release.demo(str(checkpoint(tmp_path)), tmp_path / "site" / "data.json")
    data = json.loads(out.read_text())
    food = [s for s in data["series"] if s["unit"] == "month"]
    assert len(food) == 6 and len({s["label"].split(",")[0] for s in food}) == 6
    first = food[0]
    assert len(first["actual"]) == 12 and len(first["history"]) == 72
    assert all(len(v) == 12 for v in first["quantiles"].values())
    assert len([s for s in data["series"] if s["unit"] == "step"]) == 3
