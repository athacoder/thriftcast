"""Phase 5: the fixed-budget (IsoFLOP) study.

    python -m thriftcast.study plan             # write configs/isoflop_plan.json (stage 1)
    python -m thriftcast.study probe            # measure GPU memory, set micro-batches
    python -m thriftcast.study run [--stage 1]  # train the planned runs, resumable
    python -m thriftcast.study fit              # fits, bootstrap, table and figure
    python -m thriftcast.study extend [--minimum]   # stage 2 runs from the stage 1 fit

Stage 1 is fixed before any run starts: 5 sizes at each of 0.25, 1 and 4 GPU-hours, all
real data, seed 0. Stage 2 follows rules also written in the plan file before stage 1
starts; `extend` applies them to the fit and appends the runs, and nothing already in the
plan changes afterwards.

A budget is a FLOP count (1 GPU-hour = 2.88e16 FLOPs, 8 TFLOP/s), not wall time. Every
run sees 128 windows per step; larger sizes split them into micro-batches.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

from thriftcast.model import ModelConfig
from thriftcast.power import keep_awake, on_mains_power
from thriftcast.train import RUNS, TrainConfig, steps_for_flops, train

PLAN = Path("configs/isoflop_plan.json")
OUT = Path("results/isoflop")
GPU_HOUR = 2.88e16
BUDGETS = (0.25, 1.0, 4.0)
FACTORS = (0.25, 0.5, 1.0, 2.0, 4.0)
WINDOWS_PER_STEP = 128
RULES = [
    "Sizes: the shape (d a multiple of 64, 64-dim heads, d/layers 40-100) whose parameter "
    "count is nearest in log to factor x guess, guess = sqrt(C / 120) (20 tokens/param).",
    "Learning rate 1e-3 for d <= 384, else 1e-3 * 384 / d; warm-up min(500, steps / 10).",
    "Best size at a budget: the vertex of a parabola of final validation loss against "
    "log params over that budget's 5 runs.",
    "16 h: 3 runs at 0.5x, 1x and 2x the size the power-law fit (best size vs budget) "
    "predicts for 4.6e17 FLOPs. Seed 0, all real data.",
    "Mix study: at the grid size nearest the best 1 h and 4 h sizes, 75/25, 50/50 and 0/100 "
    "real/synthetic (100/0 is the grid run). Seed 0.",
    "Seed noise: that 1 h run again with seeds 1, 2, 3.",
    "Repeat check: that 4 h run on a random quarter of the real points (seed 0).",
    "Minimum finish: no 16 h runs, no repeat check, no seed runs; mix study at 1 h only.",
]


@cache
def shape(target: float) -> ModelConfig:
    best: tuple[float, float, ModelConfig] | None = None
    for d in range(64, 1281, 64):
        # params are exactly linear in layers, so two small models give every count
        one, two = (ModelConfig(d=d, layers=n, heads=d // 64).params() for n in (1, 2))
        for layers in range(2, 25):
            if not 40 <= d / layers <= 100:
                continue
            params = one + (layers - 1) * (two - one)
            key = (abs(math.log(params / target)), abs(d / layers - 64))
            if best is None or key < best[:2]:
                best = (*key, ModelConfig(d=d, layers=layers, heads=d // 64))
    assert best is not None
    return best[2]


def make_run(name: str, budget: float, model: ModelConfig, seed: int = 0,
             real_fraction: float = 1.0, data_fraction: float = 1.0,
             stage: int = 1) -> dict[str, Any]:
    cfg = TrainConfig(name, model, batch=WINDOWS_PER_STEP, real_fraction=real_fraction,
                      data_fraction=data_fraction, seed=seed,
                      lr=1e-3 * min(1.0, 384 / model.d))
    cfg.steps = steps_for_flops(cfg, budget * GPU_HOUR)
    cfg.warmup = min(500, cfg.steps // 10)
    return {"name": name, "stage": stage, "budget_hours": budget, "flops": budget * GPU_HOUR,
            "params": model.params(), "train": asdict(cfg)}


def plan() -> dict[str, Any]:
    runs = []
    for budget in BUDGETS:
        guess = math.sqrt(budget * GPU_HOUR / 120)
        for factor in FACTORS:
            runs.append(make_run(f"iso-{budget:g}h-x{factor:g}", budget, shape(factor * guess)))
    return {"rules": RULES, "runs": runs}


def load() -> dict[str, Any]:
    p: dict[str, Any] = json.loads(PLAN.read_text())
    return p


def save(p: dict[str, Any]) -> None:
    PLAN.write_text(json.dumps(p, indent=2) + "\n")


def config(run: dict[str, Any]) -> TrainConfig:
    t = dict(run["train"])
    t["model"] = ModelConfig(**t["model"])
    return TrainConfig(**t)


def final_val_loss(name: str, runs: Path = RUNS) -> float | None:
    """The validation loss logged at a run's last step, or None if it has not finished."""
    log = runs / name / "log.jsonl"
    cfg = runs / name / "config.json"
    if not log.exists() or not cfg.exists():
        return None
    last = json.loads(cfg.read_text())["steps"] - 1
    for line in log.open():
        row = json.loads(line)
        if row["step"] == last and "val_loss" in row:
            return float(row["val_loss"])
    return None


def probe() -> None:
    """Pick each run's micro-batch: the largest of 128/64/32/16 with peak memory under
    4.5 GB, since Windows pages GPU memory to RAM instead of failing."""
    import torch

    from thriftcast.model import Thriftcast
    from thriftcast.train import _loss, _optimizer

    p, dev = load(), torch.device("cuda")
    for run in p["runs"]:
        cfg = config(run)
        for micro in (128, 64, 32, 16):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            model = Thriftcast(cfg.model).to(dev)
            opt = _optimizer(model, cfg, True)
            v = torch.randn(micro, cfg.model.window(), device=dev).cumsum(1) + 50
            for _ in range(2):
                _loss(model, v).backward()  # type: ignore[no-untyped-call]
                opt.step()
                opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() / 2**30
            del model, opt
            if peak < 4.5:
                break
        run["train"]["batch"], run["train"]["accum"] = micro, WINDOWS_PER_STEP // micro
        run["peak_gb"] = round(peak, 2)
        print(f"{run['name']:22s} {run['params'] / 1e6:7.2f}M  micro {micro:3d}  {peak:.2f} GB",
              flush=True)
    save(p)


def run_all(stage: int | None) -> None:
    for run in load()["runs"]:
        if stage is not None and run["stage"] != stage:
            continue
        if final_val_loss(run["name"]) is not None:
            continue
        cfg = config(run)
        print(f"=== {cfg.name}: {run['params'] / 1e6:.2f}M, {cfg.steps} steps", flush=True)
        train(cfg, resume=True)


def parabola_vertex(params: np.ndarray, loss: np.ndarray) -> tuple[float, np.ndarray] | None:
    """(best params, coefficients) of loss = a x^2 + b x + c in x = ln params; None
    without a minimum (a <= 0)."""
    x = np.log(params)
    if len(np.unique(x)) < 3:
        return None
    coef = np.polyfit(x, loss, 2)
    if coef[0] <= 0:
        return None
    return float(np.exp(-coef[1] / (2 * coef[0]))), coef


def power_law(flops: np.ndarray, best: np.ndarray) -> tuple[float, float]:
    """(alpha, k) of best = k * flops**alpha, least squares in log-log."""
    alpha, log_k = np.polyfit(np.log(flops), np.log(best), 1)
    return float(alpha), float(np.exp(log_k))


def fit(points: dict[float, list[tuple[float, float]]], samples: int = 2000,
        seed: int = 0) -> dict[str, Any]:
    """points: budget FLOPs -> [(params, final validation loss)].

    The exponent's interval resamples each budget's runs with replacement and refits;
    resamples without a minimum at some budget are dropped and counted."""
    budgets = sorted(points)
    vertices = {}
    for c in budgets:
        p, loss = (np.array(v) for v in zip(*points[c], strict=True))
        vertices[c] = parabola_vertex(p, loss)
    found = {c: v for c, v in vertices.items() if v is not None}
    result: dict[str, Any] = {"budgets": [
        {"flops": c, "best_params": found[c][0] if c in found else None,
         "coef": found[c][1].tolist() if c in found else None, "runs": points[c]}
        for c in budgets]}
    if len(found) < 2:
        return result
    alpha, k = power_law(np.array(list(found)), np.array([v[0] for v in found.values()]))
    rng = np.random.default_rng(seed)
    draws, dropped = [], 0
    for _ in range(samples):
        best = []
        for c in found:
            runs = points[c]
            pick = [runs[i] for i in rng.integers(len(runs), size=len(runs))]
            p, loss = (np.array(v) for v in zip(*pick, strict=True))
            v = parabola_vertex(p, loss)
            if v is None:
                break
            best.append(v[0])
        if len(best) < len(found):
            dropped += 1
            continue
        draws.append(power_law(np.array(list(found)), np.array(best))[0])
    lo, hi = np.percentile(draws, [2.5, 97.5]) if draws else (math.nan, math.nan)
    result.update(alpha=alpha, k=k, alpha_interval=[float(lo), float(hi)],
                  bootstrap={"kept": len(draws), "dropped": dropped})
    return result


def collect(stage: int = 1) -> dict[float, list[tuple[float, float]]]:
    points: dict[float, list[tuple[float, float]]] = {}
    for run in load()["runs"]:
        if run["stage"] != stage or run["train"]["real_fraction"] != 1.0:
            continue
        if run["train"]["seed"] != 0 or run["train"]["data_fraction"] != 1.0:
            continue
        loss = final_val_loss(run["name"])
        if loss is not None:
            points.setdefault(run["flops"], []).append((run["params"], loss))
    return points


def nearest_grid_run(p: dict[str, Any], budget: float, best: float) -> dict[str, Any]:
    grid: list[dict[str, Any]] = [r for r in p["runs"]
                                  if r["stage"] == 1 and r["budget_hours"] == budget]
    return min(grid, key=lambda r: abs(math.log(r["params"] / best)))


def extend(result: dict[str, Any], minimum: bool) -> list[dict[str, Any]]:
    """Stage 2 runs from the stage 1 fit, by the plan's rules."""
    p = load()
    if any(r["stage"] == 2 for r in p["runs"]):
        raise SystemExit("stage 2 is already planned")
    best = {round(b["flops"] / GPU_HOUR, 6): b["best_params"] for b in result["budgets"]}
    new = []

    def model_of(run: dict[str, Any]) -> ModelConfig:
        return ModelConfig(**run["train"]["model"])

    for budget in ((1.0,) if minimum else (1.0, 4.0)):
        base = nearest_grid_run(p, budget, best[budget])
        for real in (0.75, 0.5, 0.0):
            new.append(make_run(f"mix-{budget:g}h-r{int(real * 100)}", budget, model_of(base),
                                real_fraction=real, stage=2))
    if not minimum:
        if "alpha" not in result:
            raise SystemExit("no power-law fit yet: the 16 h sizes need it")
        predicted = result["k"] * (16 * GPU_HOUR) ** result["alpha"]
        for factor in (0.5, 1.0, 2.0):
            new.append(make_run(f"iso-16h-x{factor:g}", 16.0, shape(factor * predicted),
                                stage=2))
        base = nearest_grid_run(p, 1.0, best[1.0])
        for seed in (1, 2, 3):
            new.append(make_run(f"seed-1h-s{seed}", 1.0, model_of(base), seed=seed, stage=2))
        base = nearest_grid_run(p, 4.0, best[4.0])
        new.append(make_run("repeat-4h-q25", 4.0, model_of(base), data_fraction=0.25,
                            stage=2))
    p["runs"] += new
    p["stage2_from_fit"] = {k: result[k] for k in ("alpha", "k") if k in result}
    p["stage2_from_fit"]["best_params"] = best
    save(p)
    return new


def table(result: dict[str, Any]) -> str:
    lines = ["| Budget | FLOPs | Runs | Best size (parabola vertex) |", "|---|---|---|---|"]
    for b in result["budgets"]:
        best = f"{b['best_params'] / 1e6:.1f}M" if b["best_params"] else "no minimum"
        lines.append(f"| {b['flops'] / GPU_HOUR:g} h | {b['flops']:.2e} | {len(b['runs'])} "
                     f"| {best} |")
    text = "\n".join(lines) + "\n"
    if "alpha" in result:
        lo, hi = result["alpha_interval"]
        text += (f"\nBest size grows as budget^{result['alpha']:.2f} (95% bootstrap "
                 f"interval {lo:.2f} to {hi:.2f}; {result['bootstrap']['kept']} resamples "
                 f"kept, {result['bootstrap']['dropped']} without a minimum dropped). "
                 "Chinchilla's language-model exponent is about 0.5.\n")
    return text


def figure(result: dict[str, Any], path: Path) -> None:
    """Left: loss against size per budget with its parabola; right: best size against
    budget with the fitted power law."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    millions = FuncFormatter(lambda v, _: f"{v / 1e6:g}M")

    ramp = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]  # ordinal blue, validated light
    ink, ink2, grid, axis = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    for ax in (left, right):
        ax.set_facecolor("#ffffff")
        ax.grid(True, color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(axis)
        ax.set_xscale("log")
        ax.tick_params(which="both", colors=ink2, labelsize=9)
    for color, b in zip(ramp, result["budgets"], strict=False):
        p, loss = (np.array(v) for v in zip(*b["runs"], strict=True))
        left.plot(p, loss, "o", color=color, markersize=6, markeredgecolor="#ffffff",
                  markeredgewidth=1.5, zorder=3)
        if b["coef"]:
            xs = np.linspace(np.log(p.min()), np.log(p.max()), 100)
            left.plot(np.exp(xs), np.polyval(b["coef"], xs), color=color, linewidth=2)
            left.plot(b["best_params"], np.polyval(b["coef"], np.log(b["best_params"])), "*",
                      color=color, markersize=12, markeredgecolor="#ffffff", zorder=4)
        left.annotate(f"{b['flops'] / GPU_HOUR:g} GPU-h", (p.max(), loss[p.argmax()]),
                      xytext=(6, 0), textcoords="offset points", va="center", fontsize=9,
                      color=ink)
    left.xaxis.set_major_formatter(millions)
    left.xaxis.set_minor_formatter(NullFormatter())
    left.set_xlabel("Parameters", color=ink2, fontsize=9)
    left.set_ylabel("Final validation loss", color=ink2, fontsize=9)
    left.set_title("Loss against size at each compute budget (star: fitted best)",
                   color=ink, fontsize=10, loc="left")
    found = [b for b in result["budgets"] if b["best_params"]]
    flops = np.array([b["flops"] for b in found])
    right.set_yscale("log")
    right.yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
    right.yaxis.set_major_formatter(millions)
    right.yaxis.set_minor_formatter(NullFormatter())
    right.tick_params(which="both", colors=ink2, labelsize=9)
    for color, b in zip(ramp, result["budgets"], strict=False):
        if b["best_params"]:
            right.plot(b["flops"], b["best_params"], "o", color=color, markersize=8,
                       markeredgecolor="#ffffff", markeredgewidth=1.5, zorder=3)
    if "alpha" in result:
        xs = np.geomspace(flops.min() / 1.5, flops.max() * 1.5, 50)
        right.plot(xs, result["k"] * xs ** result["alpha"], color=ink2, linewidth=2)
        lo, hi = result["alpha_interval"]
        right.text(0.97, 0.05, f"best size ∝ budget^{result['alpha']:.2f}\n"
                   f"95% bootstrap interval {lo:.2f} to {hi:.2f}", transform=right.transAxes,
                   ha="right", va="bottom", fontsize=9, color=ink)
    right.set_xlabel("Training FLOPs", color=ink2, fontsize=9)
    right.set_ylabel("Best parameters", color=ink2, fontsize=9)
    right.set_title("Best size against budget", color=ink, fontsize=10, loc="left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="#ffffff")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    sub.add_parser("probe")
    r = sub.add_parser("run")
    r.add_argument("--stage", type=int)
    r.add_argument("--allow-battery", action="store_true")
    sub.add_parser("fit")
    e = sub.add_parser("extend")
    e.add_argument("--minimum", action="store_true")
    args = parser.parse_args()
    if args.cmd == "plan":
        if PLAN.exists():
            raise SystemExit(f"{PLAN} exists: the plan is fixed once written")
        p = plan()
        save(p)
        for run in p["runs"]:
            m = run["train"]["model"]
            print(f"{run['name']:18s} {run['params'] / 1e6:7.2f}M  d={m['d']:4d} x {m['layers']:2d}"
                  f"  {run['train']['steps']:7d} steps")
    elif args.cmd == "probe":
        probe()
    elif args.cmd == "run":
        if on_mains_power() is False and not args.allow_battery:
            raise SystemExit("on battery: plug in, or pass --allow-battery.")
        keep_awake()
        run_all(args.stage)
    else:
        result = fit(collect())
        OUT.mkdir(parents=True, exist_ok=True)
        if args.cmd == "fit":
            (OUT / "fit.json").write_text(json.dumps(result, indent=2) + "\n")
            (OUT / "summary.md").write_text(table(result), encoding="utf-8")
            figure(result, Path("docs/figures/isoflop.png"))
            print(table(result))
        else:
            for run in extend(result, args.minimum):
                print(run["name"], f"{run['params'] / 1e6:.2f}M")


if __name__ == "__main__":
    main()
