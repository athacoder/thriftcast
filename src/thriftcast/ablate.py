"""Phase 4 ablations: one 10M model, an equal FLOP budget per run, all real data, one
change at a time, 3 seeds each.

    python -m thriftcast.ablate run [--settings base,bins] [--seeds 0,1,2]
    python -m thriftcast.ablate table      # results/validation/ablations.md

Runs go to runs/abl-<setting>-s<seed>/ and their validation scores to
results/validation/abl-<setting>-s<seed>.csv. A run with a full score file is skipped and
an interrupted one resumes, so the queue can be stopped and restarted. Seeds run in the
outer loop, so every setting has one result before any has three.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import replace
from typing import Any

import numpy as np

from thriftcast.evaluate import CORPUS, RESULTS, VALIDATION, run_store
from thriftcast.metrics import relative_geomean
from thriftcast.model import ModelConfig
from thriftcast.power import keep_awake, on_mains_power
from thriftcast.train import RUNS, TrainConfig, steps_for_flops, train

MODEL = ModelConfig(d=320, layers=8, heads=5)  # 10.2M
FLOPS = 1.44e16  # 0.5 GPU-hour at the 8 TFLOP/s planning figure
SEEDS = (0, 1, 2)
SETTINGS: dict[str, dict[str, Any]] = {
    "base": {},
    "bins": {"tokens": "bins", "patch": 1, "context": 512},  # Chronos' context length
    "encoder": {"arch": "encoder"},
    "no-norm": {"norm": False},
    "point": {"head": "point"},
    "patch8": {"patch": 8},
    "patch32": {"patch": 32},
}
# Measured peak memory at batch 128: 0.6-1.9 GB, but 9.6 GB for bins (513 tokens and
# 4,094-way logits), which Windows silently pages to system RAM. 32 x 4 keeps 128 windows
# per step in 2.5 GB.
TRAIN: dict[str, dict[str, Any]] = {"bins": {"batch": 32, "accum": 4}}


def config(setting: str, seed: int) -> TrainConfig:
    cfg = TrainConfig(f"abl-{setting}-s{seed}", replace(MODEL, **SETTINGS[setting]),
                      real_fraction=1.0, seed=seed, **TRAIN.get(setting, {}))
    cfg.steps = steps_for_flops(cfg, FLOPS)
    return cfg


def _scores(name: str) -> dict[str, dict[str, float]]:
    path = RESULTS / "validation" / f"{name}.csv"
    if not path.exists():
        return {}
    with path.open() as f:
        return {r["config"]: {"MASE": float(r["MASE"]), "WQL": float(r["WQL"])}
                for r in csv.DictReader(f)}


def run(settings: list[str], seeds: list[int]) -> None:
    groups = set(json.loads(VALIDATION.read_text())["groups"])
    for seed in seeds:
        for setting in settings:
            cfg = config(setting, seed)
            if len(_scores(cfg.name)) == len(groups):
                continue
            print(f"=== {cfg.name}: {cfg.model.params() / 1e6:.2f}M params, {cfg.steps} steps",
                  flush=True)
            train(cfg, resume=True)
            run_store(str(RUNS / cfg.name / "ckpt.pt"), CORPUS, "validation", only=groups,
                      max_series=256)


def table() -> str:
    naive = _scores("seasonal_naive")
    lines = ["| Setting | Params | Steps | MASE | WQL | Seeds |", "|---|---|---|---|---|---|"]
    for setting in SETTINGS:
        cfg = config(setting, 0)
        rel: dict[str, list[float]] = {"MASE": [], "WQL": []}
        for seed in SEEDS:
            scores = _scores(f"abl-{setting}-s{seed}")
            if len(scores) == len(naive):
                for metric in rel:
                    rel[metric].append(relative_geomean(
                        [scores[k][metric] for k in naive], [naive[k][metric] for k in naive]))
        cells = [f"{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}" if len(v) > 1
                 else (f"{v[0]:.3f}" if v else "-") for v in rel.values()]
        lines.append(f"| {setting} | {cfg.model.params() / 1e6:.2f}M | {cfg.steps} | "
                     f"{cells[0]} | {cells[1]} | {len(rel['MASE'])} |")
    text = ("Validation groups, relative to seasonal-naive (geometric mean over the 8 groups);"
            " mean ± sample standard deviation over seeds.\n\n" + "\n".join(lines) + "\n")
    (RESULTS / "validation" / "ablations.md").write_text(text, encoding="utf-8")
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--settings", default=",".join(SETTINGS))
    r.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    r.add_argument("--allow-battery", action="store_true")
    sub.add_parser("table")
    args = parser.parse_args()
    if args.cmd == "table":
        print(table())
        return
    if on_mains_power() is False and not args.allow_battery:
        raise SystemExit("on battery: plug in, or pass --allow-battery.")
    keep_awake()
    run(args.settings.split(","), [int(s) for s in args.seeds.split(",")])


if __name__ == "__main__":
    main()
