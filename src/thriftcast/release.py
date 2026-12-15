"""Package a trained model for release.

    python -m thriftcast.release export runs/m5 release/thriftcast-m5   # weights + model card
    python -m thriftcast.release demo runs/m5                          # site/data.json
    python -m thriftcast.release push release/thriftcast-m5 --repo you/thriftcast-m5 \\
        --licences-checked                                             # private HF repo

The pretraining corpus has no per-source licences (docs/data.md), so `push` refuses to run
without --licences-checked: pass it only after checking each upstream source's terms.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from thriftcast.api import Model, load
from thriftcast.metrics import QUANTILES, relative_geomean

RESULTS = Path("results")
INDIAN = Path("data/indian/store")
SITE = Path("site")
SUITES = {"validation": "8 held-out pretraining groups", "gifteval": "GIFT-Eval (97 configs)",
          "indian": "Indian held-out set (3 groups)"}


def _scores(suite: str, name: str) -> dict[str, dict[str, float]]:
    path = RESULTS / suite / f"{name}.csv"
    if not path.exists():
        return {}
    with path.open() as f:
        return {r["config"]: {"MASE": float(r["MASE"]), "WQL": float(r["WQL"])}
                for r in csv.DictReader(f)}


def score_rows(name: str) -> list[str]:
    rows = []
    for suite, label in SUITES.items():
        mine, naive = _scores(suite, name), _scores(suite, "seasonal_naive")
        keys = [k for k in naive if k in mine]
        if not keys or len(keys) < len(naive):
            rows.append(f"| {label} | not scored | | |")
            continue
        rel = [relative_geomean([mine[k][m] for k in keys], [naive[k][m] for k in keys])
               for m in ("MASE", "WQL")]
        rows.append(f"| {label} | {rel[0]:.3f} | {rel[1]:.3f} | {len(keys)} |")
    return rows


def card(model: Model, name: str, train: dict[str, Any] | None) -> str:
    c = model.config
    params = sum(p.numel() for p in model.net.parameters())
    if train:
        real = train["real_fraction"]
        tokens = train["steps"] * train["batch"] * train["accum"] * c.seq_len()
        training = (f"{train['steps']:,} steps of {train['batch'] * train['accum']} windows "
                    f"({tokens / 1e6:,.0f}M patch tokens), {real:.0%} real / "
                    f"{1 - real:.0%} synthetic windows, seed {train['seed']}, one RTX 3050 "
                    "laptop GPU (6 GB).")
    else:
        training = "Not recorded in this release."
    return f"""---
license: other
license_name: research-only
pipeline_tag: time-series-forecasting
tags: [time-series, forecasting, foundation-model]
---

# Thriftcast {name}

A {params / 1e6:.1f}M-parameter time-series forecaster trained from scratch: a
{"decoder-only" if c.arch == "decoder" else "encoder-only"} transformer over patches of
{c.patch} points, reading up to {c.context:,} points of history and predicting 9 quantiles
(10th to 90th percentile). The code and the study behind it are in the Thriftcast
repository (MIT).

## Use

```python
import thriftcast

model = thriftcast.load("<this repo id>")
fc = model.forecast(series, horizon=12)   # array, list or pandas Series; NaN for missing
fc.median, fc.interval(0.8), fc.to_frame()
```

## Training

- Data: GiftEvalPretrain (Salesforce) minus 8 whole datasets held out for validation,
  plus the project's own synthetic series.
- {training}

## Results

Scores relative to seasonal-naive (geometric mean over configurations; below 1 is
better). MASE scores the median, WQL the 9 quantiles.

| Test set | MASE | WQL | Configs |
|---|---|---|---|
{chr(10).join(score_rows(name))}

## Limits

- One series at a time: no covariates and no cross-series information.
- Forecasts beyond {c.step()} points roll forward on the model's own median, so long
  horizons compound its errors.
- Monthly series with a few years of history (CPI, food prices) are short for a
  {c.context:,}-point context; check the Indian-set row before relying on them.
- Trained once on one GPU; no hyperparameter search beyond the ablations in the repo.

## Licence

Research use only. The weights are trained on GiftEvalPretrain, which is tagged
Apache-2.0 but released "for research purposes only"; the terms of its 87 upstream
sources are not published, so commercial use of these weights is not cleared.
"""


def export(source: str, out: Path) -> Path:
    model = load(source, device="cpu")
    model.save(out)
    run = Path(source)
    run_dir = run.parent if run.suffix == ".pt" else run
    cfg = run_dir / "config.json"
    train = json.loads(cfg.read_text()) if cfg.exists() else None
    (out / "README.md").write_text(card(model, run_dir.name, train), encoding="utf-8")
    return out


def _food_prices(n: int, seed: int) -> list[tuple[str, np.ndarray]]:
    """n WFP India series with at least 8 years of finite months, one per commodity."""
    values = np.memmap(INDIAN / "values.bin", dtype=np.float32, mode="r")
    picks: dict[str, tuple[str, np.ndarray]] = {}
    rows = [json.loads(line) for line in (INDIAN / "series.jsonl").open()]
    rng = np.random.default_rng(seed)
    for i in rng.permutation(len(rows)):
        r = rows[i]
        if r["group"] != "food_prices":
            continue
        v = np.array(values[r["offset"]: r["offset"] + r["length"]], np.float64)
        market, commodity, kind, unit = r["item"].split("|")
        if np.isfinite(v).sum() < 96 or not np.isfinite(v[-12:]).all() or commodity in picks:
            continue
        picks[commodity] = (f"{commodity}, {market} ({kind.lower()}, INR/{unit})", v)
        if len(picks) == n:
            break
    return list(picks.values())


def demo(source: str, out: Path, seed: int = 0) -> Path:
    """Forecasts to show on the static page: each series' last points are held back and
    forecast, so the page shows the forecast against what happened."""
    from thriftcast.synth import structural

    model = load(source)
    sets: list[tuple[str, str, int, int, list[tuple[str, np.ndarray]]]] = [
        ("WFP food prices, India (CC BY 3.0 IGO, World Food Programme)", "month", 12, 72,
         _food_prices(6, seed)),
        ("Synthetic (this project's generator)", "step", 64, 256,
         [(f"Synthetic series {i + 1}", s.astype(np.float64)) for i, s in
          enumerate(structural(np.random.default_rng(seed), 3, 1024))]),
    ]
    entries = []
    for source_label, unit, h, shown, series in sets:
        fcs = model.forecast([v[:-h] for _, v in series], h)
        assert isinstance(fcs, list)
        for (label, v), fc in zip(series, fcs, strict=True):
            history = v[:-h][-shown:]
            entries.append({
                "label": label, "source": source_label, "unit": unit,
                "history": [None if not np.isfinite(x) else round(float(x), 4)
                            for x in history],
                "actual": [round(float(x), 4) for x in v[-h:]],
                "quantiles": {f"q{round(q * 100)}": [round(float(x), 4) for x in row]
                              for q, row in zip(QUANTILES, fc.quantiles, strict=True)}})
    params = sum(p.numel() for p in model.net.parameters())
    name = Path(source).name if Path(source).suffix != ".pt" else Path(source).parent.name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": name, "params": params, "series": entries}) + "\n")
    return out


def push(folder: Path, repo: str) -> str:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo, private=True, exist_ok=True)
    api.upload_folder(repo_id=repo, folder_path=str(folder))
    return f"https://huggingface.co/{repo} (private)"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("source")
    e.add_argument("out", type=Path)
    d = sub.add_parser("demo")
    d.add_argument("source")
    d.add_argument("--out", type=Path, default=SITE / "data.json")
    p = sub.add_parser("push")
    p.add_argument("folder", type=Path)
    p.add_argument("--repo", required=True)
    p.add_argument("--licences-checked", action="store_true")
    args = parser.parse_args()
    if args.cmd == "export":
        print(export(args.source, args.out))
    elif args.cmd == "demo":
        print(demo(args.source, args.out))
    else:
        if not args.licences_checked:
            raise SystemExit("refusing: the corpus's per-source licences are unchecked "
                             "(docs/data.md). Pass --licences-checked once they are.")
        print(push(args.folder, args.repo))


if __name__ == "__main__":
    main()
