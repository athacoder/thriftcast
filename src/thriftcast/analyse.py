"""Phase 7 error analysis: where each model wins and loses, and what the model has learned.

    python -m thriftcast.analyse breakdown --by domain thriftcast chronos_bolt_tiny lightgbm
    python -m thriftcast.analyse wins thriftcast chronos_bolt_tiny lightgbm auto_arima
    python -m thriftcast.analyse probe runs/final/ckpt.pt

`breakdown` splits the relative scores by GIFT-Eval domain, frequency or horizon (or, for
the Indian set, by group). `wins` counts the configurations where one model's MASE beats
another's. `probe` fits a linear classifier on the hidden states to recover a series'
seasonal period, layer by layer, against the same architecture with random weights.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from thriftcast.api import load
from thriftcast.evaluate import RESULTS, _load
from thriftcast.gifteval import PROPERTIES, base_freq
from thriftcast.metrics import relative_geomean
from thriftcast.model import Thriftcast
from thriftcast.synth import noise, seasonality, trend

OUT = RESULTS / "analysis"
BUCKETS = {"S": "sub-hourly", "T": "sub-hourly", "H": "hourly", "D": "daily", "W": "weekly",
           "M": "monthly or longer", "Q": "monthly or longer", "A": "monthly or longer"}
# Close periods and heavy noise: with well-separated periods (7 to 168) and light noise an
# untrained network's features already gave 87% accuracy, so the probe measured the input.
PROBE_PERIODS = (20, 22, 24, 26, 28, 30)
PROBE_NOISE = 1.0


def group(key: str, by: str) -> str:
    """A configuration key like 'solar/10T/long' -> its domain, frequency bucket or term."""
    ds, freq, term = key.split("/")
    if by == "domain":
        return str(json.loads(PROPERTIES.read_text())[ds]["domain"])
    if by == "frequency":
        return BUCKETS[base_freq(freq)[0]]
    if by == "term":
        return term
    return key


def breakdown(models: list[str], suite: str = "gifteval", by: str = "domain") -> str:
    """Markdown table: relative MASE / WQL per group (rows) and model (columns)."""
    folder = RESULTS / suite
    naive = _load(folder / "seasonal_naive.csv")
    scores = {m: _load(folder / f"{m}.csv") for m in models}
    keys = sorted(set(naive).intersection(*scores.values()))
    groups: dict[str, list[str]] = defaultdict(list)
    for k in keys:
        groups[group(k, by)].append(k)
    lines = [f"| {by} | configs | " + " | ".join(models) + " |",
             "|---|---|" + "---|" * len(models)]
    for g in sorted(groups):
        ks = groups[g]
        cells = []
        for m in models:
            rel = [relative_geomean([scores[m][k][x] for k in ks], [naive[k][x] for k in ks])
                   for x in ("MASE", "WQL")]
            cells.append(f"{rel[0]:.3f} / {rel[1]:.3f}")
        lines.append(f"| {g} | {len(ks)} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def wins(model: str, others: list[str], suite: str = "gifteval") -> str:
    """Markdown table: configurations where `model` has the lower MASE, per opponent."""
    folder = RESULTS / suite
    ours = _load(folder / f"{model}.csv")
    lines = ["| Against | configs | wins | ties | losses |", "|---|---|---|---|---|"]
    for other in others:
        theirs = _load(folder / f"{other}.csv")
        keys = sorted(set(ours) & set(theirs))
        diff = np.array([ours[k]["MASE"] - theirs[k]["MASE"] for k in keys])
        tie = np.isclose(diff, 0, atol=1e-9)
        lines.append(f"| {other} | {len(keys)} | {int(((diff < 0) & ~tie).sum())} | "
                     f"{int(tie.sum())} | {int(((diff > 0) & ~tie).sum())} |")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- linear probe


def probe_series(n: int, length: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """n series of `length`, each one period from PROBE_PERIODS plus trend and AR noise
    -> (values [n, length], period class [n])."""
    rng = np.random.default_rng(seed)
    label = rng.integers(0, len(PROBE_PERIODS), n)
    periods = np.array(PROBE_PERIODS)[label]
    x = (seasonality(rng, n, length, periods) + 0.3 * trend(rng, n, length)
         + noise(rng, n, length, sd=np.full(n, PROBE_NOISE), ar=np.full(n, 0.5),
                 heavy=np.zeros(n, bool)))
    return (x * 10 ** rng.uniform(-1, 3, (n, 1))).astype(np.float32), label


@torch.no_grad()
def hidden_states(model: Thriftcast, values: np.ndarray, device: str) -> list[torch.Tensor]:
    """Each block's output, averaged over tokens: [layers] x [n, d]."""
    found: list[torch.Tensor] = []
    hooks = [b.register_forward_hook(lambda _m, _a, out: found.append(out.float().mean(1).cpu()))
             for b in model.blocks]
    model.eval().to(device)
    per_batch = []
    try:
        for i in range(0, len(values), 128):
            found.clear()
            model(torch.from_numpy(values[i:i + 128]).to(device))
            per_batch.append(list(found))
    finally:
        for h in hooks:
            h.remove()
    return [torch.cat(layer) for layer in zip(*per_batch, strict=True)]


def fit_probe(x: torch.Tensor, y: torch.Tensor, x_test: torch.Tensor, y_test: torch.Tensor,
              steps: int = 300) -> float:
    """Test accuracy of a multinomial logistic regression on standardised features."""
    mean, sd = x.mean(0), x.std(0) + 1e-6
    x, x_test = (x - mean) / sd, (x_test - mean) / sd
    linear = torch.nn.Linear(x.shape[1], int(y.max()) + 1)
    opt = torch.optim.LBFGS(linear.parameters(), max_iter=steps, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(linear(x), y) + 1e-3 * linear.weight.square().sum()
        loss.backward()  # type: ignore[no-untyped-call]
        return loss

    opt.step(closure)  # type: ignore[no-untyped-call]
    return float((linear(x_test).argmax(1) == y_test).float().mean())


def probe(path: str, n: int = 3000, seed: int = 0, device: str = "cpu") -> str:
    """Markdown table: probe accuracy per layer, trained model vs the same shape untrained."""
    trained = load(path, device).net
    torch.manual_seed(seed)
    untrained = Thriftcast(trained.config)
    length = trained.config.context
    values, label = probe_series(n, length, seed)
    y = torch.from_numpy(label)
    cut = 2 * n // 3
    acc = {name: [fit_probe(h[:cut], y[:cut], h[cut:], y[cut:])
                  for h in hidden_states(model, values, device)]
           for name, model in (("trained", trained), ("untrained", untrained))}
    lines = ["| Block | trained | untrained |", "|---|---|---|"]
    lines += [f"| {i + 1} | {a:.3f} | {b:.3f} |"
              for i, (a, b) in enumerate(zip(acc["trained"], acc["untrained"], strict=True))]
    lines.append(f"\nChance: {1 / len(PROBE_PERIODS):.3f}. Periods {PROBE_PERIODS}; {n} series of "
                 f"{length} points, a third held out.")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("breakdown")
    b.add_argument("models", nargs="+")
    b.add_argument("--by", choices=["domain", "frequency", "term", "config"], default="domain")
    b.add_argument("--suite", default="gifteval")
    w = sub.add_parser("wins")
    w.add_argument("model")
    w.add_argument("others", nargs="+")
    w.add_argument("--suite", default="gifteval")
    p = sub.add_parser("probe")
    p.add_argument("checkpoint")
    p.add_argument("--n", type=int, default=3000)
    p.add_argument("--device", default="cpu")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.cmd == "breakdown":
        text, name = breakdown(args.models, args.suite, args.by), f"{args.suite}-by-{args.by}"
    elif args.cmd == "wins":
        text, name = wins(args.model, args.others, args.suite), f"{args.suite}-wins-{args.model}"
    else:
        text, name = probe(args.checkpoint, args.n, device=args.device), \
            f"probe-{Path(args.checkpoint).parent.name}"
    (OUT / f"{name}.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
