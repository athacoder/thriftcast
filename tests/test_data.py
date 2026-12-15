import json
from pathlib import Path

import numpy as np
import pytest

from thriftcast.data import Store, WindowSampler, gather


def write_store(path: Path, series: list[tuple[str, np.ndarray]]) -> Path:
    path.mkdir(parents=True)
    offset = 0
    with (path / "values.bin").open("wb") as vf, (path / "series.jsonl").open("w") as sf:
        for i, (group, values) in enumerate(series):
            vf.write(values.astype(np.float32).tobytes())
            sf.write(json.dumps({"group": group, "folder": group, "item": str(i), "freq": "H",
                                 "offset": offset, "length": len(values)}) + "\n")
            offset += len(values)
    return path


def test_windows_are_contiguous_slices_of_one_series(tmp_path: Path) -> None:
    # each series counts up from its own base, so a window must be base + a run of steps
    series = [("a", 1000 * i + np.arange(500.0)) for i in range(5)]
    store = Store.open(write_store(tmp_path / "s", series))
    rng = np.random.default_rng(0)
    w = gather(store, rng.integers(0, 5, 200), rng, width=64)
    assert (np.diff(w, axis=1) == 1).all()
    base = w[:, 0] // 1000
    assert ((w[:, -1] // 1000) == base).all()


def test_short_series_are_right_aligned_and_padded(tmp_path: Path) -> None:
    store = Store.open(write_store(tmp_path / "s", [("a", np.arange(1.0, 11.0))]))
    w = gather(store, np.zeros(3, np.int64), np.random.default_rng(0), width=16)
    assert np.isnan(w[:, :6]).all()
    assert (w[:, 6:] == np.arange(1.0, 11.0)).all()


def test_groups_drawn_by_points_to_the_alpha(tmp_path: Path) -> None:
    # group "big" has 100x the points of "small"; alpha 0.5 should give 10:1, not 100:1
    series = [("big", np.zeros(10_000) + 1)] + [("small", np.zeros(100) + 2)]
    store = Store.open(write_store(tmp_path / "s", series))
    sampler = WindowSampler(store, None, real_fraction=1.0, alpha=0.5, seed=0, width=32)
    w, _ = sampler.batch(22_000)
    ratio = (np.nanmax(w, axis=1) == 1).sum() / (np.nanmax(w, axis=1) == 2).sum()
    assert ratio == pytest.approx(10, rel=0.1)


def test_real_fraction_and_exclusion(tmp_path: Path) -> None:
    real = write_store(tmp_path / "r", [("keep", np.ones(100)), ("val", np.full(100, 9.0))])
    synth = write_store(tmp_path / "y", [("kernelsynth", np.full(100, -1.0))])
    sampler = WindowSampler(Store.open(real, exclude={"val"}), Store.open(synth),
                            real_fraction=0.25, seed=0, width=32)
    w, is_real = sampler.batch(4000)
    assert is_real.mean() == pytest.approx(0.25, abs=0.03)
    assert (w[is_real] == 1).all() and (w[~is_real] == -1).all()
    assert Store.open(real, only={"val"}).groups == ["val"]


def test_validation_spreads_frequencies_and_skips_the_biggest(tmp_path: Path) -> None:
    from thriftcast.data import choose_validation

    series = [("giant", np.zeros(50_000))]
    series += [(f"h{i}", np.zeros(2_000 + i)) for i in range(5)]  # five hourly groups
    series += [("d0", np.zeros(2_000)), ("w0", np.zeros(2_000)), ("tiny", np.zeros(50))]
    path = write_store(tmp_path / "s", series)
    rows = [json.loads(line) for line in (path / "series.jsonl").read_text().splitlines()]
    for r in rows:
        r["freq"] = {"d": "D", "w": "W"}.get(r["group"][0], "H")
    (path / "series.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    chosen = choose_validation(path, k=4, min_points=1_000, skip_largest=1)
    assert "giant" not in chosen and "tiny" not in chosen
    assert {"d0", "w0"} <= set(chosen)  # each frequency gets a slot before a second hourly
    assert len(chosen) == 4


def test_subset_keeps_whole_series_and_about_the_share(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    series = [("g", rng.normal(size=int(n))) for n in rng.integers(50, 150, 200)]
    store = Store.open(write_store(tmp_path / "s", series))
    part = store.subset(0.25, seed=1)
    share = part.lengths.sum() / store.lengths.sum()
    assert 0.25 <= share < 0.25 + 150 / store.lengths.sum()
    kept = set(zip(part.offsets, part.lengths, strict=True))
    assert kept <= set(zip(store.offsets, store.lengths, strict=True))
    assert np.array_equal(part.offsets, store.subset(0.25, seed=1).offsets)
