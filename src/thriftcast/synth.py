"""Synthetic pretraining series, written to the same store format as the real corpus.

    python -m thriftcast.synth build     # 1M KernelSynth + 1M structural series of 1,024 points

Two generators:

- **KernelSynth** (Chronos paper, section 4.2 and appendix A): draw 1-5 kernels from a bank,
  join them left to right with random + or x, sample a Gaussian process with that kernel.
  The bank's values are the paper's Table 2, read through a summary of the HTML, not the
  table itself; the kernel formulas are sklearn's standard ones on time scaled to [0, 1]
  (periods are in steps). Cholesky runs batched on the GPU: 0.8 ms per series against
  64 ms with numpy on this laptop.
- **Structural**: trend with change points, seasonality at common periods, noise
  (Gaussian or heavy-tailed, optionally autocorrelated) and regime switches. Each
  component is its own function so the tests can check its statistics.

Output in data/synth/: values.bin, series.jsonl (group "kernelsynth" or "structural"),
chunks.jsonl (resume marker). Chunks are seeded by index, so a rerun reproduces them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from thriftcast.power import keep_awake

PERIODS = (24, 48, 96, 168, 336, 672, 7, 14, 30, 60, 365, 730, 4, 26, 52, 6, 12, 40, 10)
# (name, hyperparameter) pairs: the 31 entries kernels are drawn from, uniformly
BANK: tuple[tuple[str, float], ...] = (
    (("constant", 1.0),)
    + tuple(("white", s) for s in (0.1, 1.0))
    + tuple(("linear", s) for s in (0.0, 1.0, 10.0))
    + tuple(("rbf", s) for s in (0.1, 1.0, 10.0))
    + tuple(("rq", a) for a in (0.1, 1.0, 10.0))
    + tuple(("periodic", float(p)) for p in PERIODS)
)
MAX_KERNELS = 5
JITTER = 1e-3


# --------------------------------------------------------------------------- structural


def trend(rng: np.random.Generator, n: int, length: int, slope_sd: float = 1.0,
          max_changes: int = 2) -> np.ndarray:
    """Piecewise-linear trend, total change over the series ~ N(0, slope_sd) per piece."""
    t = np.linspace(0, 1, length)
    out = np.zeros((n, length))
    out += rng.normal(0, slope_sd, (n, 1)) * t
    changes = rng.integers(0, max_changes + 1, n)
    for k in range(max_changes):
        has = changes > k
        at = rng.uniform(0.1, 0.9, n)
        kink = rng.normal(0, slope_sd, n) * has
        out += kink[:, None] * np.clip(t[None, :] - at[:, None], 0, None)
    return out


def seasonality(rng: np.random.Generator, n: int, length: int, periods: np.ndarray,
                harmonics: int = 3) -> np.ndarray:
    """Sum of sinusoids at the given period per series, with decaying random harmonics."""
    t = np.arange(length)
    out = np.zeros((n, length))
    for h in range(1, harmonics + 1):
        amp = rng.uniform(0, 1, n) / h
        phase = rng.uniform(0, 2 * np.pi, n)
        out += amp[:, None] * np.sin(2 * np.pi * h * t[None, :] / periods[:, None] + phase[:, None])
    return out


def noise(rng: np.random.Generator, n: int, length: int, sd: np.ndarray, ar: np.ndarray,
          heavy: np.ndarray) -> np.ndarray:
    """AR(1) noise with marginal sd `sd` and coefficient `ar`; Student-t(3) where `heavy`."""
    eps = rng.standard_normal((n, length))
    t3 = rng.standard_t(3, (n, length)) / np.sqrt(3.0)  # t(3) has variance 3
    eps = np.where(heavy[:, None], t3, eps)
    out = np.empty((n, length))
    out[:, 0] = eps[:, 0]
    innovation = np.sqrt(1 - ar**2)
    for i in range(1, length):
        out[:, i] = ar * out[:, i - 1] + innovation * eps[:, i]
    scaled: np.ndarray = out * sd[:, None]
    return scaled


def regime_switch(rng: np.random.Generator, n: int, length: int, prob: float = 0.3,
                  shift_sd: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """(level shift, scale multiplier) per point: one switch at a random time with `prob`."""
    switches = rng.uniform(size=n) < prob
    at = rng.integers(length // 10, length - length // 10, n)
    after = np.arange(length)[None, :] >= at[:, None]
    after &= switches[:, None]
    level = np.where(after, rng.normal(0, shift_sd, n)[:, None], 0.0)
    scale = np.where(after, rng.uniform(0.5, 2.0, n)[:, None], 1.0)
    return level, scale


def structural(rng: np.random.Generator, n: int, length: int) -> np.ndarray:
    usable = np.array([p for p in PERIODS if p <= length // 3])
    season = np.zeros((n, length))
    for k in range(3):
        on = (rng.uniform(size=n) < (0.8 if k == 0 else 0.3))[:, None]
        season += on * seasonality(rng, n, length, rng.choice(usable, n))
    level, scale = regime_switch(rng, n, length)
    eps = noise(rng, n, length, sd=rng.uniform(0.05, 1.0, n), ar=rng.uniform(0, 0.9, n),
                heavy=rng.uniform(size=n) < 0.3)
    x = trend(rng, n, length) + season * scale + level + eps * scale
    multiplicative = rng.uniform(size=n) < 0.2
    x = np.where(multiplicative[:, None], np.exp(np.clip(x / 3, -10, 10)), x)
    # random magnitude and offset, so the model has to rely on its normalisation
    magnitude = 10 ** rng.uniform(-2, 4, (n, 1))
    offset = rng.normal(0, 1, (n, 1)) * 10 ** rng.uniform(-2, 4, (n, 1))
    result: np.ndarray = (x * magnitude + offset).astype(np.float32)
    return result


# --------------------------------------------------------------------------- KernelSynth


def kernel_matrix(name: str, value: float, length: int) -> torch.Tensor:
    t = torch.linspace(0, 1, length, device="cuda", dtype=torch.float32)
    d = t[:, None] - t[None, :]
    if name == "constant":
        return torch.full((length, length), value, device="cuda")
    if name == "white":
        return value * torch.eye(length, device="cuda")
    if name == "linear":
        return value**2 + t[:, None] * t[None, :]
    if name == "rbf":
        return torch.exp(-(d**2) / (2 * value**2))
    if name == "rq":
        return (1 + d**2 / (2 * value)) ** (-value)
    if name == "periodic":
        period = value / length  # value is in steps, t is in [0, 1]
        return torch.exp(-2 * torch.sin(torch.pi * d.abs() / period) ** 2)
    raise ValueError(name)


def kernel_synth(rng: np.random.Generator, n: int, length: int) -> np.ndarray:
    mats = []
    for _ in range(n):
        j = int(rng.integers(1, MAX_KERNELS + 1))
        picks = rng.integers(0, len(BANK), j)
        k = kernel_matrix(BANK[picks[0]][0], BANK[picks[0]][1], length)
        for p in picks[1:]:
            other = kernel_matrix(BANK[p][0], BANK[p][1], length)
            k = k + other if rng.uniform() < 0.5 else k * other
        mats.append(k)
    cov = torch.stack(mats) + JITTER * torch.eye(length, device="cuda")
    chol, info = torch.linalg.cholesky_ex(cov)
    for attempt in range(3):  # rare near-singular products: add more jitter and retry
        bad = info > 0
        if not bool(bad.any()):
            break
        cov[bad] += JITTER * 10 ** (attempt + 1) * torch.eye(length, device="cuda")
        chol[bad], info[bad] = torch.linalg.cholesky_ex(cov[bad])
    z = torch.as_tensor(rng.standard_normal((n, length, 1)), device="cuda", dtype=torch.float32)
    x = (chol @ z).squeeze(-1)
    ok = (info == 0) & torch.isfinite(x).all(dim=1)
    return np.asarray(x[ok].cpu().numpy(), dtype=np.float32)


# --------------------------------------------------------------------------- store


def build(out: Path, n_kernel: int, n_structural: int, length: int, chunk: int,
          seed: int) -> None:
    keep_awake()
    out.mkdir(parents=True, exist_ok=True)
    done_file = out / "chunks.jsonl"
    done = set()
    if done_file.exists():
        done = {json.loads(line)["chunk"] for line in done_file.read_text().splitlines()}
    jobs = [("kernelsynth", i) for i in range(-(-n_kernel // chunk))]
    jobs += [("structural", i) for i in range(-(-n_structural // chunk))]
    values_path, series_path = out / "values.bin", out / "series.jsonl"
    for group, i in jobs:
        name = f"{group}-{i}"
        if name in done:
            continue
        rng = np.random.default_rng([seed, 0 if group == "kernelsynth" else 1, i])
        total = n_kernel if group == "kernelsynth" else n_structural
        size = min(chunk, total - i * chunk)
        if group == "kernelsynth":
            parts = [kernel_synth(rng, min(128, size - s), length) for s in range(0, size, 128)]
            batch = np.concatenate(parts)
        else:
            batch = structural(rng, size, length)
        offset = values_path.stat().st_size // 4 if values_path.exists() else 0
        with values_path.open("ab") as vf:
            vf.write(batch.tobytes())
        lines = [json.dumps({"group": group, "folder": group, "item": f"{name}-{k}",
                             "freq": "synthetic", "offset": offset + k * length,
                             "length": length}) for k in range(len(batch))]
        with series_path.open("a") as sf:
            sf.write("".join(line + "\n" for line in lines))
        with done_file.open("a") as df:
            df.write(json.dumps({"chunk": name, "series": len(batch)}) + "\n")
        print(f"{name}: {len(batch)} series", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("mode", choices=["build"])
    parser.add_argument("--kernel", type=int, default=1_000_000)
    parser.add_argument("--structural", type=int, default=1_000_000)
    parser.add_argument("--length", type=int, default=1024)
    parser.add_argument("--chunk", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--out", type=Path, default=Path("data/synth"))
    args = parser.parse_args()
    build(args.out, args.kernel, args.structural, args.length, args.chunk, args.seed)


if __name__ == "__main__":
    main()
