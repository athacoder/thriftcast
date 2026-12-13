"""Run a forecaster over GIFT-Eval or the Indian set and compare with published numbers.

    python -m thriftcast.evaluate gifteval seasonal_naive [--only electricity/H/short,...]
    python -m thriftcast.evaluate compare seasonal_naive Seasonal_Naive
    python -m thriftcast.evaluate indian seasonal_naive
    python -m thriftcast.evaluate validation runs/m5/ckpt.pt   # held-out pretraining groups
    python -m thriftcast.evaluate fetch Auto_ETS    # published scores, for models not run here
    python -m thriftcast.evaluate table gifteval    # scores relative to seasonal-naive

The Indian set uses the GIFT-Eval short-term rules per group: horizon 30 days or 12 months,
windows = ceil(0.1 * shortest series / horizon) clipped to 1..20.

Results go to results/<suite>/<model>.csv, one row per configuration, and are appended as
configurations finish, so a long run can be stopped and resumed.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import subprocess
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from thriftcast.baselines import MODELS, Forecaster
from thriftcast.gifteval import (
    PRED,
    Dataset,
    base_freq,
    configs,
    seasonality,
    split,
    window_count,
)
from thriftcast.metrics import Accumulator, relative_geomean, seasonal_error
from thriftcast.power import keep_awake

RESULTS = Path("results")
INDIAN = Path("data/indian/store")
CORPUS = Path("data/corpus")
VALIDATION = Path("configs/validation_groups.json")
FIELDS = ["config", "model", "MASE", "WQL", "coverage80", "series", "windows", "seconds"]
BATCH = 256


def score(model: Forecaster, windows: Iterable[tuple[np.ndarray, np.ndarray]], h: int,
          season: int) -> tuple[dict[str, float], int]:
    acc = Accumulator()
    n = 0
    batch: list[tuple[np.ndarray, np.ndarray]] = []
    size = getattr(model, "batch_size", BATCH)

    def flush() -> None:
        preds = model.predict([c for c, _ in batch], h, season)
        for (context, label), q in zip(batch, preds, strict=True):
            acc.add(label, q, seasonal_error(context, season))
        batch.clear()

    for window in windows:
        batch.append(window)
        n += 1
        if len(batch) == size:
            flush()
    if batch:
        flush()
    return acc.result(), n


def _done(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open() as f:
        return {row["config"] for row in csv.DictReader(f)}


def _append(path: Path, row: dict[str, object]) -> None:
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(row)


def run_gifteval(model_name: str, only: set[str] | None) -> None:
    model = load_forecaster(model_name)
    out = RESULTS / "gifteval" / f"{model.name}.csv"
    done = _done(out)
    for config in configs():
        if config.key in done or (only and config.key not in only):
            continue
        start = time.perf_counter()
        ds = Dataset(config)
        windows = ((w.context, w.label) for w in ds.test_windows())
        result, n = score(model, windows, ds.prediction_length, ds.season)
        row = {"config": config.key, "model": model.name, **result, "series": len(ds.rows),
               "windows": n, "seconds": round(time.perf_counter() - start, 1)}
        _append(out, row)
        print(f"{config.key:45s} MASE {result['MASE']:.4f}  WQL {result['WQL']:.4f}  "
              f"({n} windows, {row['seconds']} s)", flush=True)


def load_forecaster(name: str) -> Forecaster:
    """A baseline by name, or a Thriftcast checkpoint by path (named after its run)."""
    if name.endswith(".pt"):
        from thriftcast.model import ThriftcastForecaster

        return ThriftcastForecaster(name)
    return MODELS[name]()


def run_store(model_name: str, store: Path, suite: str, only: set[str] | None = None,
              max_series: int | None = None, seed: int = 0) -> None:
    """Each group of a series store scored as one GIFT-Eval short-term configuration;
    max_series samples that many series per group, by seed."""
    model = load_forecaster(model_name)
    rows_by_group: dict[str, tuple[str, list[dict[str, Any]]]] = {}
    with (store / "series.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            if only is None or r["group"] in only:
                rows_by_group.setdefault(r["group"], (r["freq"], []))[1].append(r)
    values = np.memmap(store / "values.bin", dtype=np.float32, mode="r")
    out = RESULTS / suite / f"{model.name}.csv"
    done = _done(out)
    rng = np.random.default_rng(seed)
    for group, (freq, records) in rows_by_group.items():
        key = f"{group}/{freq}/short"
        if key in done:
            continue
        if max_series is not None and len(records) > max_series:
            keep = np.sort(rng.choice(len(records), max_series, replace=False))
            records = [records[k] for k in keep]
        rows = [(str(r["item"]), np.array(values[r["offset"]: r["offset"] + r["length"]]))
                for r in records]
        start = time.perf_counter()
        h = PRED[base_freq(freq)[0]]
        w = window_count(min(len(v) for _, v in rows), h)
        windows = ((x.context, x.label) for x in split(rows, h, w))
        result, n = score(model, windows, h, seasonality(freq))
        row = {"config": key, "model": model.name, **result, "series": len(rows),
               "windows": n, "seconds": round(time.perf_counter() - start, 1)}
        _append(out, row)
        print(f"{key:40s} MASE {result['MASE']:.4f}  WQL {result['WQL']:.4f}  ({n} windows)",
              flush=True)


def published(name: str) -> dict[str, dict[str, float]]:
    """Per-configuration MASE and WQL from the GIFT-Eval repository's results folder."""
    text = subprocess.run(
        ["gh", "api", f"repos/SalesforceAIResearch/gift-eval/contents/results/{name}/"
         "all_results.csv", "--jq", ".content"],
        capture_output=True, text=True, check=True).stdout
    import base64

    rows = csv.DictReader(io.StringIO(base64.b64decode(text).decode()))
    return {r["dataset"]: {"MASE": float(r["eval_metrics/MASE[0.5]"]),
                           "WQL": float(r["eval_metrics/mean_weighted_sum_quantile_loss"])}
            for r in rows}


def compare(model_name: str, published_name: str, tolerance: float) -> None:
    ours = {}
    with (RESULTS / "gifteval" / f"{model_name}.csv").open() as f:
        for row in csv.DictReader(f):
            ours[row["config"]] = {"MASE": float(row["MASE"]), "WQL": float(row["WQL"])}
    theirs = published(published_name)
    worst = {"MASE": 0.0, "WQL": 0.0}
    off = []
    for key in sorted(ours):
        if key not in theirs:
            print(f"{key}: not in published results")
            continue
        for metric in ("MASE", "WQL"):
            rel = abs(ours[key][metric] / theirs[key][metric] - 1)
            worst[metric] = max(worst[metric], rel)
            if rel > tolerance:
                off.append((key, metric, ours[key][metric], theirs[key][metric], rel))
    for key, metric, a, b, rel in off:
        print(f"OFF  {key:45s} {metric}: ours {a:.4f}  published {b:.4f}  ({100 * rel:.1f}%)")
    print(f"{len(ours)} configurations; worst relative gap MASE {100 * worst['MASE']:.2f}%, "
          f"WQL {100 * worst['WQL']:.2f}%; {len(off)} metric values beyond "
          f"{100 * tolerance:.0f}%")
    summary = {"model": model_name, "published": published_name, "configs": len(ours),
               "worst_mase_gap": worst["MASE"], "worst_wql_gap": worst["WQL"],
               "beyond_tolerance": len(off)}
    (RESULTS / "gifteval" / f"{model_name}.compare.json").write_text(
        json.dumps(summary, indent=2) + "\n")


def fetch(published_name: str) -> Path:
    """Save a published model's GIFT-Eval scores in our format, for models not run here."""
    out = RESULTS / "gifteval" / "published" / f"{published_name}.csv"
    out.unlink(missing_ok=True)
    for key, scores in sorted(published(published_name).items()):
        _append(out, {"config": key, "model": published_name, **scores})
    return out


def _load(path: Path) -> dict[str, dict[str, float]]:
    with path.open() as f:
        return {r["config"]: {"MASE": float(r["MASE"]), "WQL": float(r["WQL"])}
                for r in csv.DictReader(f)}


def table(suite: str) -> str:
    """Each model's MASE and WQL relative to seasonal-naive, geometric mean over configs."""
    folder = RESULTS / suite
    naive = _load(folder / "seasonal_naive.csv")
    paths = sorted(folder.glob("*.csv")) + sorted((folder / "published").glob("*.csv"))
    rows = []
    for path in paths:
        scores = _load(path)
        keys = sorted(set(scores) & set(naive))
        rel = {m: relative_geomean([scores[k][m] for k in keys], [naive[k][m] for k in keys])
               for m in ("MASE", "WQL")}
        name = path.stem + (" (published)" if path.parent.name == "published" else "")
        rows.append((rel["WQL"], rel["MASE"], name, len(keys)))
    lines = [f"| Model | MASE | WQL | Configs (of {len(naive)}) |", "|---|---|---|---|"]
    lines += [f"| {n} | {m:.3f} | {w:.3f} | {k} |" for w, m, n, k in sorted(rows)]
    text = "\n".join(lines) + "\n"
    (folder / "summary.md").write_text(text)
    return text


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gifteval")
    g.add_argument("model", help="a baseline name or a checkpoint path (.pt)")
    g.add_argument("--only", help="comma-separated configuration keys")
    i = sub.add_parser("indian")
    i.add_argument("model")
    v = sub.add_parser("validation", help="the 8 held-out pretraining groups, 256 series each")
    v.add_argument("model")
    f = sub.add_parser("fetch")
    f.add_argument("published")
    t = sub.add_parser("table")
    t.add_argument("suite", choices=["gifteval", "indian", "validation"])
    c = sub.add_parser("compare")
    c.add_argument("model")
    c.add_argument("published")
    c.add_argument("--tolerance", type=float, default=0.02)
    args = parser.parse_args()
    if args.cmd in ("gifteval", "indian", "validation"):
        keep_awake()
    if args.cmd == "gifteval":
        run_gifteval(args.model, set(args.only.split(",")) if args.only else None)
    elif args.cmd == "indian":
        run_store(args.model, INDIAN, "indian")
    elif args.cmd == "validation":
        groups = set(json.loads(VALIDATION.read_text())["groups"])
        run_store(args.model, CORPUS, "validation", only=groups, max_series=256)
    elif args.cmd == "fetch":
        print(fetch(args.published))
    elif args.cmd == "table":
        print(table(args.suite))
    else:
        compare(args.model, args.published, args.tolerance)


if __name__ == "__main__":
    main()
