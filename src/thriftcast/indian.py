"""The Indian held-out set: series from sources outside LOTSA and GiftEvalPretrain.

    python -m thriftcast.indian fetch    # download / copy the raw files into data/indian/raw
    python -m thriftcast.indian build    # write data/indian/store and the frozen manifest
    python -m thriftcast.indian verify   # recompute every hash against the manifest

Sources (details and terms in docs/data.md):
- electricity: Grid-India daily power supply reports, compiled by Robbie Andrew
  (robbieandrew.github.io/india); daily, from 2013. State energy met, regional demand and
  generation by type. Shortage columns are left out: they are zero almost every day.
- food_prices: World Food Programme retail and wholesale prices for India (HDX,
  CC BY 3.0 IGO); monthly, one series per market, commodity and price type. Five months
  that WFP filled by copying are set to missing.
- cpi: MoSPI consumer price indices, base 2012 (MoSPI open API); monthly, All India.

The set is frozen: `configs/indian_manifest.json` holds the SHA-256 of every raw file and of
the store, and `build` refuses to run once it exists. Nothing here is used for training,
tuning or model choice (PLAN.md section 5).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np

RAW = Path("data/indian/raw")
STORE = Path("data/indian/store")
MANIFEST = Path("configs/indian_manifest.json")
NOWCASTER = Path("../nowcaster/data/raw")
ANDREW = "https://robbieandrew.github.io/india/data/"
MIN_POINTS = {"D": 365, "M": 48}
SKIP_METRICS = ("PeakShortage", "EnergyShortage")
# WFP filled these months by copying the month before, for every commodity (found in
# Nowcaster, README "WFP fills some months"); treated as missing, as there.
WFP_COPIED_MONTHS = {"2024-11", "2024-12", "2026-04", "2026-07", "2026-08"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for name in ("POSOCO_data.csv", "POSOCO_metadata.json"):
        if not (RAW / name).exists():
            urllib.request.urlretrieve(ANDREW + name, RAW / name)
    shutil.copy(NOWCASTER / "wfp" / "wfp_food_prices_ind.csv", RAW)
    for path in sorted((NOWCASTER / "mospi").glob("cpi2012_*.json")):
        shutil.copy(path, RAW)
    print("raw files:", ", ".join(sorted(p.name for p in RAW.iterdir())))


def trim(values: np.ndarray) -> np.ndarray:
    finite = np.flatnonzero(np.isfinite(values))
    return values[finite[0]: finite[-1] + 1] if len(finite) else values[:0]


def electricity() -> list[tuple[str, np.ndarray]]:
    with (RAW / "POSOCO_data.csv").open() as f:
        rows = list(csv.reader(f))
    header, body = rows[0], rows[1:]
    out = []
    for c, name in enumerate(header[1:], start=1):
        if name.endswith(SKIP_METRICS):
            continue
        values = np.array([float(r[c]) if r[c] not in ("", "NA") else np.nan for r in body])
        out.append((name, trim(values)))
    return out


def food_prices() -> list[tuple[str, np.ndarray]]:
    by_key: dict[str, dict[str, float]] = defaultdict(dict)
    with (RAW / "wfp_food_prices_ind.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["date"].startswith("#") or row["date"][:7] in WFP_COPIED_MONTHS:
                continue  # HDX's tag row, or a copied month
            key = f"{row['market']}|{row['commodity']}|{row['pricetype']}|{row['unit']}"
            by_key[key][row["date"][:7]] = float(row["price"])
    out = []
    for key, prices in sorted(by_key.items()):
        months = sorted(prices)
        first, last = (int(months[0][:4]), int(months[0][5:])), (int(months[-1][:4]),
                                                               int(months[-1][5:]))
        grid = []
        y, m = first
        while (y, m) <= last:
            grid.append(prices.get(f"{y:04d}-{m:02d}", np.nan))
            y, m = (y + 1, 1) if m == 12 else (y, m + 1)
        out.append((key, np.array(grid)))
    return out


MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December")


def cpi() -> list[tuple[str, np.ndarray]]:
    by_key: dict[str, dict[tuple[int, int], float]] = defaultdict(dict)
    for path in sorted(RAW.glob("cpi2012_*.json")):
        for r in json.loads(path.read_text()):
            if r.get("index") in (None, "", "NA"):
                continue
            key = f"{r['state']}|{r['sector']}|{r['group']}|{r['subgroup']}"
            by_key[key][(int(r["year"]), MONTHS.index(r["month"]) + 1)] = float(r["index"])
    out = []
    for key, points in sorted(by_key.items()):
        months = sorted(points)
        (y, m), last = months[0], months[-1]
        grid = []
        while (y, m) <= last:
            grid.append(points.get((y, m), np.nan))
            y, m = (y + 1, 1) if m == 12 else (y, m + 1)
        out.append((key, np.array(grid)))
    return out


SOURCES = {"electricity": ("D", electricity), "food_prices": ("M", food_prices),
           "cpi": ("M", cpi)}


def build() -> None:
    if MANIFEST.exists():
        raise SystemExit(f"{MANIFEST} exists: the set is frozen. Run `verify` instead.")
    STORE.mkdir(parents=True, exist_ok=True)
    values_path, series_path = STORE / "values.bin", STORE / "series.jsonl"
    summary = {}
    offset = 0
    with values_path.open("wb") as vf, series_path.open("w") as sf:
        for group, (freq, load) in SOURCES.items():
            kept = dropped = points = 0
            for item, values in load():
                if int(np.isfinite(values).sum()) < MIN_POINTS[freq]:
                    dropped += 1
                    continue
                vf.write(values.astype(np.float32).tobytes())
                sf.write(json.dumps({"group": group, "folder": group, "item": item,
                                     "freq": freq, "offset": offset,
                                     "length": len(values)}) + "\n")
                offset += len(values)
                points += len(values)
                kept += 1
            summary[group] = {"freq": freq, "series": kept, "dropped_short": dropped,
                              "points": points}
            print(f"{group}: {kept} series ({dropped} too short), {points:,} points")
    manifest = {
        "frozen": True,
        "min_finite_points": MIN_POINTS,
        "groups": summary,
        "raw_sha256": {p.name: sha256(p) for p in sorted(RAW.iterdir())},
        "store_sha256": {p.name: sha256(p) for p in (values_path, series_path)},
    }
    MANIFEST.parent.mkdir(exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {MANIFEST}")


def verify() -> None:
    manifest = json.loads(MANIFEST.read_text())
    bad = [name for name, h in manifest["raw_sha256"].items() if sha256(RAW / name) != h]
    bad += [name for name, h in manifest["store_sha256"].items() if sha256(STORE / name) != h]
    if bad:
        raise SystemExit(f"hash mismatch: {bad}")
    print("Indian set matches its manifest")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("mode", choices=["fetch", "build", "verify"])
    {"fetch": fetch, "build": build, "verify": verify}[parser.parse_args().mode]()


if __name__ == "__main__":
    main()
