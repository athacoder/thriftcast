"""Measure what this GPU can train: throughput, memory, heat, and which attention kernel runs.

    python -m thriftcast.bench grid      # sizes 0.8M-151M, 30 timed steps each
    python -m thriftcast.bench soak      # 25M model for 30 minutes, samples every 30 s
    python -m thriftcast.bench kernels   # which scaled_dot_product_attention backends work

Results go to runs/bench-<mode>-<timestamp>.json. The model here is a stand-in with the
shape of the planned one (patches of 16 points, decoder-only, pre-norm); the real model
comes in Phase 3.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import platform
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from thriftcast.power import keep_awake, on_mains_power

PATCH = 16
QUANTILES = 9


class Block(nn.Module):
    def __init__(self, d: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        qkv = self.qkv(self.n1(x)).view(b, t, 3, self.heads, d // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(a.transpose(1, 2).reshape(b, t, d))
        out: torch.Tensor = x + self.ff(self.n2(x))
        return out


class BenchModel(nn.Module):
    def __init__(self, d: int, layers: int, heads: int, tokens: int) -> None:
        super().__init__()
        self.inp = nn.Linear(PATCH, d)
        self.pos = nn.Parameter(torch.zeros(1, tokens, d))
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.out = nn.Linear(d, PATCH * QUANTILES)
        self.use_checkpointing = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.inp(x) + self.pos[:, : x.shape[1]]
        for block in self.blocks:
            h = checkpoint(block, h, use_reentrant=False) if self.use_checkpointing else block(h)
        out: torch.Tensor = self.out(h)
        return out


@dataclass(frozen=True)
class Config:
    d: int
    layers: int
    heads: int
    batch: int
    tokens: int = 64  # 64 patches of 16 = a 1,024-point context
    checkpointing: bool = False


GRID = [
    Config(128, 4, 4, 256),
    Config(256, 6, 4, 256),
    Config(384, 6, 6, 256),
    Config(512, 8, 8, 256),
    Config(640, 10, 10, 128),
    Config(768, 12, 12, 64),
    Config(1024, 10, 16, 64, checkpointing=True),
    Config(1024, 12, 16, 32, checkpointing=True),
]
SOAK = Config(512, 8, 8, 256)  # 25M, the middle of the Phase 5 grid


def train_flops_per_token(params: int, layers: int, d: int, tokens: int) -> float:
    """6N for the weights plus 12·L·T·d for attention scores and values (forward + backward)."""
    return 6 * params + 12 * layers * tokens * d


def _build(cfg: Config, device: str) -> tuple[BenchModel, torch.optim.Optimizer, int]:
    model = BenchModel(cfg.d, cfg.layers, cfg.heads, cfg.tokens).to(device)
    model.use_checkpointing = cfg.checkpointing
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=device == "cuda")
    return model, opt, params


def _step(model: BenchModel, opt: torch.optim.Optimizer, x: torch.Tensor, y: torch.Tensor) -> float:
    with torch.autocast(x.device.type, dtype=torch.bfloat16):
        loss = F.mse_loss(model(x).float(), y)
    loss.backward()  # type: ignore[no-untyped-call]
    opt.step()
    opt.zero_grad(set_to_none=True)
    return float(loss.detach())


def run_config(
    cfg: Config, device: str = "cuda", steps: int = 30, warmup: int = 5
) -> dict[str, Any]:
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    model, opt, params = _build(cfg, device)
    x = torch.randn(cfg.batch, cfg.tokens, PATCH, device=device)
    y = torch.randn(cfg.batch, cfg.tokens, PATCH * QUANTILES, device=device)
    row: dict[str, Any] = {**asdict(cfg), "params": params}
    try:
        for i in range(warmup + steps):
            if i == warmup:
                _sync(device)
                start = time.perf_counter()
            _step(model, opt, x, y)
        _sync(device)
    except torch.OutOfMemoryError:
        return {**row, "oom": True}
    seconds = (time.perf_counter() - start) / steps
    tok_s = cfg.batch * cfg.tokens / seconds
    row |= {
        "oom": False,
        "tokens_per_s": tok_s,
        "tflops": tok_s * train_flops_per_token(params, cfg.layers, cfg.d, cfg.tokens) / 1e12,
        "peak_gib": torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else None,
    }
    return row


def _sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def gpu_state() -> dict[str, float]:
    fields = "temperature.gpu,clocks.sm,power.draw,utilization.gpu"
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return {}
    state: dict[str, float] = {}
    for name, value in zip(fields.split(","), out.split(", "), strict=False):
        with contextlib.suppress(ValueError):  # "[N/A]" on laptop GPUs for some fields
            state[name] = float(value)
    return state


def soak(cfg: Config = SOAK, minutes: float = 30, sample_every: float = 30) -> dict[str, Any]:
    model, opt, params = _build(cfg, "cuda")
    x = torch.randn(cfg.batch, cfg.tokens, PATCH, device="cuda")
    y = torch.randn(cfg.batch, cfg.tokens, PATCH * QUANTILES, device="cuda")
    per_token = train_flops_per_token(params, cfg.layers, cfg.d, cfg.tokens)
    samples: list[dict[str, float]] = []
    begin = window = time.perf_counter()
    steps = 0
    while True:
        _step(model, opt, x, y)
        steps += 1
        now = time.perf_counter()
        if now - window >= sample_every:
            torch.cuda.synchronize()
            now = time.perf_counter()
            tok_s = steps * cfg.batch * cfg.tokens / (now - window)
            samples.append({"t_min": (now - begin) / 60, "tokens_per_s": tok_s,
                            "tflops": tok_s * per_token / 1e12, **gpu_state()})
            s = samples[-1]
            print(f"{s['t_min']:5.1f} min  {tok_s / 1e3:6.1f}k tok/s  {s['tflops']:.2f} TFLOP/s  "
                  f"{s.get('temperature.gpu', '?')} C", flush=True)
            steps, window = 0, now
            if now - begin >= minutes * 60:
                break
    first = sum(s["tflops"] for s in samples[:2]) / 2
    last = sum(s["tflops"] for s in samples[-10:]) / len(samples[-10:])
    return {**asdict(cfg), "params": params, "samples": samples,
            "tflops_first_minute": first, "tflops_last_5_minutes": last,
            "drop_pct": 100 * (1 - last / first)}


def kernels(
    batch: int = 256, heads: int = 8, tokens: int = 64, head_dim: int = 64
) -> dict[str, Any]:
    from torch.nn.attention import SDPBackend, sdpa_kernel

    q, k, v = (torch.randn(batch, heads, tokens, head_dim, device="cuda", dtype=torch.bfloat16,
                           requires_grad=True) for _ in range(3))
    result: dict[str, Any] = {}
    for backend in (SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH):
        try:
            with sdpa_kernel(backend):
                for _ in range(3):
                    F.scaled_dot_product_attention(q, k, v, is_causal=True).sum().backward()  # type: ignore[no-untyped-call]
                torch.cuda.synchronize()
                start = time.perf_counter()
                for _ in range(20):
                    F.scaled_dot_product_attention(q, k, v, is_causal=True).sum().backward()  # type: ignore[no-untyped-call]
                torch.cuda.synchronize()
            result[backend.name] = {"works": True, "ms_fwd_bwd": (time.perf_counter() - start) * 50}
        except RuntimeError as err:
            result[backend.name] = {"works": False, "error": str(err).splitlines()[0][:200]}
    return result


def environment() -> dict[str, Any]:
    return {
        "torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version(),
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "os": platform.platform(), "when": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "mains_power": on_mains_power(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("mode", choices=["grid", "soak", "kernels"])
    parser.add_argument("--minutes", type=float, default=30, help="soak length")
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--allow-battery", action="store_true",
                        help="run timing modes on battery anyway (numbers will be low)")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("needs a CUDA GPU")
    if args.mode != "kernels" and on_mains_power() is False and not args.allow_battery:
        raise SystemExit("on battery: the GPU is power-capped, so timings would be low. "
                         "Plug in, or pass --allow-battery.")
    keep_awake()
    torch.backends.cuda.matmul.allow_tf32 = True

    report: dict[str, Any] = {"environment": environment(), "gpu_before": gpu_state()}
    if args.mode == "grid":
        rows = []
        for cfg in GRID:
            rows.append(run_config(cfg))
            r = rows[-1]
            print(f"{r['params'] / 1e6:6.1f}M  " + ("OOM" if r["oom"] else
                  f"{r['tokens_per_s'] / 1e3:7.1f}k tok/s  {r['tflops']:.2f} TFLOP/s  "
                  f"{r['peak_gib']:.2f} GiB"), flush=True)
        report["rows"] = rows
    elif args.mode == "soak":
        report["soak"] = soak(minutes=args.minutes)
        print(f"first minute {report['soak']['tflops_first_minute']:.2f} TFLOP/s, "
              f"last 5 min {report['soak']['tflops_last_5_minutes']:.2f}, "
              f"drop {report['soak']['drop_pct']:.1f}%")
    else:
        report["kernels"] = kernels()
        print(json.dumps(report["kernels"], indent=2))
    report["gpu_after"] = gpu_state()

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"bench-{args.mode}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(report, indent=2))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
