"""Train a Thriftcast model.

    python -m thriftcast.train --name m5 --d 256 --layers 6 --heads 4 --steps 6000
    python -m thriftcast.train --name m5 ... --flops 7.2e15     # steps from a FLOP budget
    python -m thriftcast.train --name m5 ... --resume           # continue from runs/m5/ckpt.pt

Everything goes to runs/<name>/: config.json, log.jsonl (train and validation loss) and
ckpt.pt (latest, written atomically). The batch for step s comes from a generator seeded
by (seed, s), so a resumed run sees exactly the batches an unbroken run would, and a
background thread can prepare batches ahead without changing them.

Validation loss uses fixed batches from the 8 held-out groups in
configs/validation_groups.json; those groups never enter training.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import queue
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from thriftcast.bench import train_flops_per_token
from thriftcast.data import Store, WindowSampler
from thriftcast.model import LEADS, ModelConfig, Thriftcast, calibrate
from thriftcast.power import keep_awake, on_mains_power

RUNS = Path("runs")
VALIDATION = Path("configs/validation_groups.json")


@dataclass
class TrainConfig:
    name: str
    model: ModelConfig = field(default_factory=ModelConfig)
    steps: int = 1000
    batch: int = 128
    accum: int = 1
    lr: float = 1e-3
    min_lr_ratio: float = 0.1
    warmup: int = 200
    weight_decay: float = 0.1
    clip: float = 1.0
    real_fraction: float = 0.75
    data_fraction: float = 1.0  # train on a random share of the real series (repeat check)
    seed: int = 0
    eval_every: int = 250
    ckpt_every: int = 250
    val_batches: int = 8
    corpus: str = "data/corpus"
    synth: str = "data/synth"

    def tokens_per_step(self) -> int:
        return self.batch * self.accum * self.model.seq_len()


def lr_at(cfg: TrainConfig, step: int) -> float:
    """Linear warm-up, then cosine decay to min_lr_ratio * lr at the last step."""
    if step < cfg.warmup:
        return cfg.lr * (step + 1) / cfg.warmup
    progress = (step - cfg.warmup) / max(1, cfg.steps - cfg.warmup)
    return cfg.lr * (cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * 0.5 * (1 + math.cos(
        math.pi * min(progress, 1.0))))


def steps_for_flops(cfg: TrainConfig, flops: float) -> int:
    m = cfg.model
    per_token = train_flops_per_token(m.params(), m.layers, m.d, m.seq_len())
    return max(1, round(flops / (per_token * cfg.tokens_per_step())))


def _batches(sampler: WindowSampler, cfg: TrainConfig, step: int) -> list[np.ndarray]:
    out = []
    for micro in range(cfg.accum):
        sampler.rng = np.random.default_rng([cfg.seed, step, micro])
        out.append(sampler.batch(cfg.batch)[0])
    return out


class Prefetcher:
    """Prepares the next few steps' batches on a thread while the GPU trains."""

    def __init__(self, sampler: WindowSampler, cfg: TrainConfig, start: int, depth: int = 4):
        self.q: queue.Queue[list[np.ndarray]] = queue.Queue(depth)
        self.thread = threading.Thread(target=self._run, args=(sampler, cfg, start),
                                       daemon=True)
        self.thread.start()

    def _run(self, sampler: WindowSampler, cfg: TrainConfig, start: int) -> None:
        for step in range(start, cfg.steps):
            self.q.put(_batches(sampler, cfg, step))

    def get(self) -> list[np.ndarray]:
        return self.q.get()


def _optimizer(model: Thriftcast, cfg: TrainConfig, fused: bool) -> torch.optim.AdamW:
    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    groups = [{"params": decay, "weight_decay": cfg.weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=cfg.lr, betas=(0.9, 0.95), fused=fused)


def _to_device(windows: np.ndarray, device: torch.device) -> torch.Tensor:
    t = torch.from_numpy(windows)
    if device.type == "cuda":
        t = t.pin_memory()
    return t.to(device, non_blocking=True)


def _loss(model: Thriftcast, values: torch.Tensor) -> torch.Tensor:
    with torch.autocast(values.device.type, dtype=torch.bfloat16,
                        enabled=values.device.type == "cuda"):
        return model.loss(values)


@torch.no_grad()
def validation_loss(model: Thriftcast, batches: list[np.ndarray], device: torch.device) -> float:
    model.eval()
    losses = [float(_loss(model, _to_device(b, device))) for b in batches]
    model.train()
    return float(np.mean(losses))


def _calibration(model: Thriftcast, sampler: WindowSampler, cfg: TrainConfig,
                 device: torch.device) -> np.ndarray:
    """Conformal offsets from fresh training-distribution windows (a seed stream training
    never draws), with LEADS extra points to score against."""
    cal = WindowSampler(sampler.parts[0][0], sampler.parts[1][0], cfg.real_fraction,
                        width=cfg.model.context + LEADS)
    windows = []
    for i in range(cfg.val_batches):
        cal.rng = np.random.default_rng([cfg.seed, 2 * 10**9, i])
        windows.append(cal.batch(cfg.batch)[0])
    offsets = calibrate(model, np.concatenate(windows), device)
    model.train()
    return offsets


def _save(path: Path, state: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def train(cfg: TrainConfig, device: str = "cuda", resume: bool = False,
          stop_after: int | None = None, runs: Path = RUNS,
          validation_groups: list[str] | None = None) -> list[float]:
    """Train and return the per-step training losses of this call.

    stop_after ends the call early (after that many steps in total) as if interrupted;
    used by the resume test."""
    dev = torch.device(device)
    out = runs / cfg.name
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / "ckpt.pt"
    val = validation_groups if validation_groups is not None else json.loads(
        VALIDATION.read_text())["groups"]
    real = Store.open(Path(cfg.corpus), exclude=set(val)) if cfg.real_fraction > 0 else None
    if real is not None and cfg.data_fraction < 1:
        real = real.subset(cfg.data_fraction, cfg.seed)
    synth = Store.open(Path(cfg.synth)) if cfg.real_fraction < 1 else None
    width = cfg.model.window()
    sampler = WindowSampler(real, synth, cfg.real_fraction, seed=cfg.seed, width=width)
    val_sampler = WindowSampler(Store.open(Path(cfg.corpus), only=set(val)), None, 1.0,
                                width=width)
    val_batches = []
    for i in range(cfg.val_batches):
        val_sampler.rng = np.random.default_rng([cfg.seed, 10**9, i])
        val_batches.append(val_sampler.batch(cfg.batch)[0])

    torch.manual_seed(cfg.seed)
    model = Thriftcast(cfg.model).to(dev)
    opt = _optimizer(model, cfg, fused=dev.type == "cuda")
    start = 0
    if resume and ckpt.exists():
        state = torch.load(ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        start = state["step"] + 1
    else:
        (out / "config.json").write_text(json.dumps(
            {**asdict(cfg), "params": cfg.model.params(),
             "tokens_per_step": cfg.tokens_per_step()}, indent=2) + "\n")

    def checkpoint(step: int) -> None:
        state = {"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                 "model_config": asdict(cfg.model), "train_config": asdict(cfg)}
        if cfg.model.head == "point" and step == cfg.steps - 1:
            state["calibration"] = _calibration(model, sampler, cfg, dev)
        _save(ckpt, state)

    end = cfg.steps if stop_after is None else min(cfg.steps, stop_after)
    prefetch = Prefetcher(sampler, cfg, start)
    losses: list[float] = []
    model.train()
    with (out / "log.jsonl").open("a") as log:
        tick = time.perf_counter()
        for step in range(start, end):
            for group in opt.param_groups:
                group["lr"] = lr_at(cfg, step)
            total = 0.0
            for windows in prefetch.get():
                loss = _loss(model, _to_device(windows, dev)) / cfg.accum
                loss.backward()  # type: ignore[no-untyped-call]
                total += float(loss.detach())
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
            opt.step()
            opt.zero_grad(set_to_none=True)
            losses.append(total)
            last = step == cfg.steps - 1
            if step % 25 == 0 or last:
                now = time.perf_counter()
                done = 25 if step else 1
                log.write(json.dumps({
                    "step": step, "loss": total, "lr": lr_at(cfg, step),
                    "tokens": (step + 1) * cfg.tokens_per_step(),
                    "tokens_per_s": done * cfg.tokens_per_step() / (now - tick)}) + "\n")
                log.flush()
                tick = now
            if step % cfg.eval_every == 0 or last:
                log.write(json.dumps({"step": step, "val_loss": validation_loss(
                    model, val_batches, dev)}) + "\n")
                log.flush()
            if (step + 1) % cfg.ckpt_every == 0 or last:
                checkpoint(step)
    if stop_after is not None and end < cfg.steps:
        checkpoint(end - 1)
    return losses


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--name", required=True)
    parser.add_argument("--d", type=int, default=256)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--flops", type=float, help="set steps from a training FLOP budget")
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--real-fraction", type=float, default=0.75)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--allow-battery", action="store_true")
    args = parser.parse_args()
    cfg = TrainConfig(args.name, ModelConfig(args.d, args.layers, args.heads),
                      batch=args.batch, accum=args.accum, lr=args.lr, warmup=args.warmup,
                      real_fraction=args.real_fraction, seed=args.seed)
    if args.flops:
        cfg.steps = steps_for_flops(cfg, args.flops)
    elif args.steps:
        cfg.steps = args.steps
    if on_mains_power() is False and not args.allow_battery:
        raise SystemExit("on battery: plug in, or pass --allow-battery.")
    keep_awake()
    torch.backends.cuda.matmul.allow_tf32 = True
    print(f"{cfg.name}: {cfg.model.params() / 1e6:.2f}M params, {cfg.steps} steps, "
          f"{cfg.steps * cfg.tokens_per_step() / 1e6:.0f}M tokens", flush=True)
    losses = train(cfg, resume=args.resume)
    print(f"done: last loss {losses[-1]:.4f}" if losses else "nothing to do")


if __name__ == "__main__":
    main()
