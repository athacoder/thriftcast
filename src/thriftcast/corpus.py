"""Build the real pretraining corpus from Salesforce/GiftEvalPretrain.

    python -m thriftcast.corpus plan     # which shards would be downloaded, and how much
    python -m thriftcast.corpus build    # download, convert, delete raw shards; resumable

The full dataset is 975 GB, almost all of it in a few groups (ERA5 and CMIP6 years,
buildings_900k). Each group gets at most `--cap-gb` of raw shards, picked by seed, so small
datasets come in whole and the giants are sampled. Folders that differ only by a year
(era5_1989, era5_1990, ...) are one group.

Output in data/corpus/:
    values.bin    float32, every series end to end (NaN = missing)
    series.jsonl  one line per series: group, folder, item, freq, offset, length
    shards.jsonl  one line per converted shard, so `build` resumes where it stopped
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc

from thriftcast.power import keep_awake

REPO = "Salesforce/GiftEvalPretrain"
MIN_LENGTH = 20  # shorter series carry almost no signal for a 16-point patch model
_YEAR_SUFFIX = re.compile(r"_\d{4}$")


def group_of(folder: str) -> str:
    """era5_1989 -> era5; largest_2017 -> largest; bdg-2_fox stays bdg-2_fox."""
    return _YEAR_SUFFIX.sub("", folder)


@dataclass(frozen=True)
class Shard:
    folder: str
    path: str
    size: int

    @property
    def group(self) -> str:
        return group_of(self.folder)


def list_shards() -> list[Shard]:
    from huggingface_hub import HfApi

    shards = []
    for entry in HfApi().list_repo_tree(REPO, repo_type="dataset", recursive=True):
        path = entry.path
        if path.endswith(".arrow") and "/" in path:
            shards.append(Shard(path.split("/")[0], path, int(getattr(entry, "size", 0))))
    return sorted(shards, key=lambda s: s.path)


def choose_shards(shards: list[Shard], cap_bytes: int, seed: int) -> list[Shard]:
    """Per group, shuffle shards by seed and take them until the cap; always at least one."""
    by_group: dict[str, list[Shard]] = defaultdict(list)
    for shard in shards:
        by_group[shard.group].append(shard)
    chosen = []
    for group in sorted(by_group):
        pool = sorted(by_group[group], key=lambda s: s.path)
        random.Random(f"{seed}-{group}").shuffle(pool)
        total = 0
        for shard in pool:
            if total and total + shard.size > cap_bytes:
                break
            chosen.append(shard)
            total += shard.size
    return chosen


def read_arrow(path: Path) -> pa.Table:
    with pa.memory_map(str(path)) as source:
        try:
            return ipc.open_stream(source).read_all()
        except pa.ArrowInvalid:
            return ipc.open_file(source).read_all()


def series_from_table(table: pa.Table) -> list[tuple[str, str, np.ndarray]]:
    """(item id, freq, float32 values) per series; multivariate rows split per variate."""
    out = []
    items = table.column("item_id").to_pylist()
    freqs = table.column("freq").to_pylist()
    targets = table.column("target")
    for i in range(table.num_rows):
        target = targets[i].values
        if pa.types.is_list(target.type) or pa.types.is_fixed_size_list(target.type):
            for v in range(len(target)):
                values = np.asarray(target[v].values.to_numpy(zero_copy_only=False), np.float32)
                out.append((f"{items[i]}#{v}", freqs[i], values))
        else:
            values = target.to_numpy(zero_copy_only=False).astype(np.float32)
            out.append((items[i], freqs[i], values))
    return out


def keep(values: np.ndarray) -> bool:
    return len(values) >= MIN_LENGTH and int(np.isfinite(values).sum()) >= MIN_LENGTH


def build(out: Path, cap_gb: float, seed: int, only: set[str] | None = None) -> None:
    from huggingface_hub import hf_hub_download

    keep_awake()
    out.mkdir(parents=True, exist_ok=True)
    raw = out.parent / "raw"
    done_file = out / "shards.jsonl"
    done = set()
    if done_file.exists():
        done = {json.loads(line)["path"] for line in done_file.read_text().splitlines()}
    chosen = choose_shards(list_shards(), int(cap_gb * 1e9), seed)
    if only:
        chosen = [s for s in chosen if s.group in only]
    todo = [s for s in chosen if s.path not in done]
    print(f"{len(chosen)} shards chosen, {len(done)} already done, {len(todo)} to go", flush=True)

    values_path, series_path = out / "values.bin", out / "series.jsonl"
    for n, shard in enumerate(todo, 1):
        local = Path(hf_hub_download(REPO, shard.path, repo_type="dataset", local_dir=raw))
        kept = dropped = points = 0
        offset = values_path.stat().st_size // 4 if values_path.exists() else 0
        lines = []
        with values_path.open("ab") as vf:
            for item, freq, values in series_from_table(read_arrow(local)):
                if not keep(values):
                    dropped += 1
                    continue
                vf.write(values.tobytes())
                lines.append(json.dumps({"group": shard.group, "folder": shard.folder,
                                         "item": item, "freq": freq, "offset": offset,
                                         "length": len(values)}))
                offset += len(values)
                points += len(values)
                kept += 1
        # series lines and the done marker are written only after the values are on disk,
        # so a crash mid-shard leaves orphan bytes at worst, never an index into nothing
        with series_path.open("a") as sf:
            sf.write("".join(line + "\n" for line in lines))
        with done_file.open("a") as df:
            df.write(json.dumps({"path": shard.path, "series": kept, "dropped": dropped,
                                 "points": points}) + "\n")
        local.unlink()
        print(f"[{n}/{len(todo)}] {shard.path}: {kept} series, {points / 1e6:.1f}M points, "
              f"{dropped} dropped", flush=True)


def plan(cap_gb: float, seed: int) -> dict[str, Any]:
    shards = list_shards()
    chosen = choose_shards(shards, int(cap_gb * 1e9), seed)
    full: dict[str, int] = defaultdict(int)
    took: dict[str, int] = defaultdict(int)
    for s in shards:
        full[s.group] += s.size
    for s in chosen:
        took[s.group] += s.size
    rows = sorted(full, key=lambda g: -full[g])
    for g in rows[:15]:
        print(f"{g:40s} {took[g] / 1e9:7.2f} of {full[g] / 1e9:7.2f} GB")
    total = sum(took.values())
    print(f"{len(full)} groups, {len(chosen)} of {len(shards)} shards, "
          f"{total / 1e9:.1f} of {sum(full.values()) / 1e9:.1f} GB raw")
    return {"groups": len(full), "raw_bytes": total}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("mode", choices=["plan", "build"])
    parser.add_argument("--cap-gb", type=float, default=4.0, help="raw GB per group")
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--out", type=Path, default=Path("data/corpus"))
    parser.add_argument("--only", help="comma-separated groups, for testing")
    args = parser.parse_args()
    if args.mode == "plan":
        plan(args.cap_gb, args.seed)
    else:
        build(args.out, args.cap_gb, args.seed, set(args.only.split(",")) if args.only else None)


if __name__ == "__main__":
    main()
