"""Read the series stores and sample training windows.

A store is a folder with `values.bin` (float32, series end to end, NaN = missing) and
`series.jsonl` (group, folder, item, freq, offset, length per series), as written by
`thriftcast.corpus` and `thriftcast.synth`.

`WindowSampler` draws batches of fixed-width windows:
- real or synthetic per window, with probability `real_fraction`;
- within a store, a group with probability proportional to points**alpha (alpha=0.5 keeps
  small datasets from vanishing next to ERA5; the plan's diversity rule), then a series
  uniformly within the group, then a start uniformly within the series;
- a series shorter than the window is right-aligned and padded on the left with NaN, so the
  model sees it as a short context. NaN marks both padding and missing values.

Windows are read with plain file reads from a thread pool, not through a memory map: on
Windows, random page faults on a mapped file stalled at about 2,900 windows/s however many
processes read, while 32 threads of 4 KB reads gave about 22,000 (measured 2026-12-12 on
the 35 GB store, which does not fit in RAM).

    python -m thriftcast.data speed        # windows/s and tokens/s from the real stores
    python -m thriftcast.data validation   # fix the 8 held-out groups (once)
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PATCH = 16
WINDOW = 1024 + PATCH  # 64 input patches and the patch after them
READERS = 32

_pool = ThreadPoolExecutor(READERS)
_handles = threading.local()


@dataclass
class Store:
    path: Path
    offsets: np.ndarray
    lengths: np.ndarray
    group_ids: np.ndarray
    groups: list[str]

    @classmethod
    def open(cls, path: Path, exclude: set[str] | None = None,
             only: set[str] | None = None) -> Store:
        offsets, lengths, gids = [], [], []
        names: dict[str, int] = {}
        with (path / "series.jsonl").open() as f:
            for line in f:
                row = json.loads(line)
                g = row["group"]
                if (exclude and g in exclude) or (only is not None and g not in only):
                    continue
                offsets.append(row["offset"])
                lengths.append(row["length"])
                gids.append(names.setdefault(g, len(names)))
        if not offsets:
            raise ValueError(f"no series left in {path}")
        return cls(path / "values.bin", np.asarray(offsets, np.int64),
                   np.asarray(lengths, np.int64), np.asarray(gids, np.int32), list(names))

    def read(self, offset: int, count: int) -> np.ndarray:
        """`count` float32 values from point `offset`; one open file per reading thread."""
        files = _handles.__dict__.setdefault("files", {})
        if self.path not in files:
            files[self.path] = self.path.open("rb", buffering=0)
        f = files[self.path]
        f.seek(offset * 4)
        return np.frombuffer(f.read(count * 4), np.float32)

    def subset(self, fraction: float, seed: int) -> Store:
        """Random whole series holding about `fraction` of the points."""
        order = np.random.default_rng(seed).permutation(len(self.lengths))
        cut = int(np.searchsorted(np.cumsum(self.lengths[order]),
                                  fraction * self.lengths.sum())) + 1
        keep = np.sort(order[:cut])
        return Store(self.path, self.offsets[keep], self.lengths[keep], self.group_ids[keep],
                     self.groups)

    def group_points(self) -> np.ndarray:
        return np.bincount(self.group_ids, weights=self.lengths, minlength=len(self.groups))


class GroupSampler:
    """Draws (series index) for a store: group by points**alpha, then series uniformly."""

    def __init__(self, store: Store, alpha: float) -> None:
        self.store = store
        weight = store.group_points() ** alpha
        self.group_p = weight / weight.sum()
        order = np.argsort(store.group_ids, kind="stable")
        counts = np.bincount(store.group_ids, minlength=len(store.groups))
        self.members = order
        self.starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        self.counts = counts

    def series(self, rng: np.random.Generator, n: int) -> np.ndarray:
        g = rng.choice(len(self.group_p), n, p=self.group_p)
        pick = self.starts[g] + (rng.uniform(size=n) * self.counts[g]).astype(np.int64)
        result: np.ndarray = self.members[pick]
        return result


def gather(store: Store, series: np.ndarray, rng: np.random.Generator,
           width: int = WINDOW) -> np.ndarray:
    """One window per series index; short series right-aligned with NaN padding."""
    lengths = store.lengths[series]
    room = np.maximum(lengths - width, 0)
    start = (rng.uniform(size=len(series)) * (room + 1)).astype(np.int64)
    count = np.minimum(lengths, width)
    first = store.offsets[series] + start
    out = np.full((len(series), width), np.nan, np.float32)

    def fill(i: int) -> None:
        out[i, width - count[i]:] = store.read(int(first[i]), int(count[i]))

    list(_pool.map(fill, range(len(series))))
    return out


class WindowSampler:
    def __init__(self, real: Store | None, synth: Store | None, real_fraction: float,
                 alpha: float = 0.5, seed: int = 0, width: int = WINDOW) -> None:
        if real_fraction > 0 and real is None or real_fraction < 1 and synth is None:
            raise ValueError("real_fraction needs the matching store")
        self.parts = [(real, GroupSampler(real, alpha) if real else None),
                      (synth, GroupSampler(synth, alpha) if synth else None)]
        self.real_fraction = real_fraction
        self.rng = np.random.default_rng(seed)
        self.width = width

    def batch(self, size: int) -> tuple[np.ndarray, np.ndarray]:
        """(windows [size, width] float32 with NaN, is_real [size] bool)."""
        is_real = self.rng.uniform(size=size) < self.real_fraction
        out = np.empty((size, self.width), np.float32)
        for flag, (store, sampler) in zip((True, False), self.parts, strict=True):
            rows = np.flatnonzero(is_real == flag)
            if len(rows):
                assert store is not None and sampler is not None
                out[rows] = gather(store, sampler.series(self.rng, len(rows)), self.rng,
                                   self.width)
        return out, is_real


def choose_validation(path: Path, k: int = 8, seed: int = 20261212, min_points: int = 1_000_000,
                      skip_largest: int = 5) -> list[str]:
    """Pick k whole groups to hold out, spread over frequencies.

    Eligible: at least `min_points`, and not one of the `skip_largest` biggest groups (they
    hold most of the training data). Groups are shuffled by seed, then picked so each new
    one has a frequency not yet chosen, until frequencies run out; the rest by shuffle order.
    """
    points: dict[str, int] = defaultdict(int)
    freq: dict[str, str] = {}
    with (path / "series.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            points[row["group"]] += row["length"]
            freq.setdefault(row["group"], row["freq"])
    biggest = set(sorted(points, key=lambda g: -points[g])[:skip_largest])
    pool = sorted(g for g in points if points[g] >= min_points and g not in biggest)
    np.random.default_rng(seed).shuffle(pool)
    chosen: list[str] = []
    for g in pool:
        if len(chosen) < k and freq[g] not in {freq[c] for c in chosen}:
            chosen.append(g)
    for g in pool:
        if len(chosen) < k and g not in chosen:
            chosen.append(g)
    return chosen


def speed(real: Path, synth: Path, batch: int, seconds: float, real_fraction: float,
          seed: int = 0) -> None:
    sampler = WindowSampler(Store.open(real) if real_fraction > 0 else None,
                            Store.open(synth) if real_fraction < 1 else None, real_fraction,
                            seed=seed)
    sampler.batch(batch)
    n, start = 0, time.perf_counter()
    while time.perf_counter() - start < seconds:
        sampler.batch(batch)
        n += 1
    rate = n * batch / (time.perf_counter() - start)
    print(f"real_fraction {real_fraction}: {rate:,.0f} windows/s = "
          f"{rate * (WINDOW // PATCH - 1):,.0f} tokens/s (one process)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("mode", choices=["speed", "validation"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--real", type=Path, default=Path("data/corpus"))
    parser.add_argument("--synth", type=Path, default=Path("data/synth"))
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--seconds", type=float, default=20)
    parser.add_argument("--real-fraction", type=float, default=0.75)
    args = parser.parse_args()
    if args.mode == "speed":
        speed(args.real, args.synth, args.batch, args.seconds, args.real_fraction, args.seed)
    else:
        out = Path("configs/validation_groups.json")
        if out.exists():
            raise SystemExit(f"{out} exists: the validation groups are fixed")
        groups = choose_validation(args.real)
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps({"seed": 20261212, "groups": groups}, indent=2) + "\n")
        print(f"wrote {out}: {groups}")


if __name__ == "__main__":
    main()
