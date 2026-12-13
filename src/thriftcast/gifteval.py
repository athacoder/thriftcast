"""GIFT-Eval test windows, ported from the official `gift_eval/data.py` and notebooks.

The official package pins numpy 1.26 and gluonts 0.15, which do not install on Python
3.13, so this reimplements the parts that decide the numbers:
- 97 configurations: 55 datasets at the short term, 21 of them also at medium (x10) and
  long (x15) horizons;
- prediction length from the frequency (M4 has its own table) times the term;
- windows = ceil(0.1 * shortest series / prediction length), clipped to 1..20 (M4: 1);
- the last `windows * prediction_length` points split into back-to-back test windows,
  each forecast from everything before it;
- multivariate datasets split into univariate series;
- seasonality as gluonts' `get_seasonality`.

    python -m thriftcast.gifteval list
"""

from __future__ import annotations

import json
import math
import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from thriftcast.corpus import read_arrow

ROOT = Path("data/gifteval")
PROPERTIES = Path("configs/gifteval_dataset_properties.json")

# both lists are the official notebooks' strings verbatim, so they can be diffed against them
_SHORT = ("m4_yearly m4_quarterly m4_monthly m4_weekly m4_daily m4_hourly electricity/15T "
         "electricity/H electricity/D electricity/W solar/10T solar/H solar/D solar/W hospital "
         "covid_deaths us_births/D us_births/M us_births/W saugeenday/D saugeenday/M "
         "saugeenday/W temperature_rain_with_missing kdd_cup_2018_with_missing/H "
         "kdd_cup_2018_with_missing/D car_parts_with_missing restaurant hierarchical_sales/D "
         "hierarchical_sales/W LOOP_SEATTLE/5T LOOP_SEATTLE/H LOOP_SEATTLE/D SZ_TAXI/15T "
         "SZ_TAXI/H M_DENSE/H M_DENSE/D ett1/15T ett1/H ett1/D ett1/W ett2/15T ett2/H ett2/D "
         "ett2/W jena_weather/10T jena_weather/H jena_weather/D bitbrains_fast_storage/5T "
         "bitbrains_fast_storage/H bitbrains_rnd/5T bitbrains_rnd/H bizitobs_application "
         "bizitobs_service bizitobs_l2c/5T bizitobs_l2c/H")
_MED_LONG = ("electricity/15T electricity/H solar/10T solar/H kdd_cup_2018_with_missing/H "
            "LOOP_SEATTLE/5T LOOP_SEATTLE/H SZ_TAXI/15T M_DENSE/H ett1/15T ett1/H ett2/15T "
            "ett2/H jena_weather/10T jena_weather/H bitbrains_fast_storage/5T bitbrains_rnd/5T "
            "bizitobs_application bizitobs_service bizitobs_l2c/5T bizitobs_l2c/H")
SHORT, MED_LONG = _SHORT.split(), _MED_LONG.split()
TERMS = {"short": 1, "medium": 10, "long": 15}
TEST_SPLIT, MAX_WINDOW = 0.1, 20
M4_PRED = {"A": 6, "Q": 8, "M": 18, "W": 13, "D": 14, "H": 48}
PRED = {"M": 12, "W": 8, "D": 30, "H": 48, "T": 48, "S": 60}
PRETTY = {"saugeenday": "saugeen", "temperature_rain_with_missing": "temperature_rain",
          "kdd_cup_2018_with_missing": "kdd_cup_2018", "car_parts_with_missing": "car_parts"}
_OLD_NAMES = {"Y": "A", "YE": "A", "QE": "Q", "ME": "M", "h": "H", "min": "T", "s": "S",
              "us": "U"}
_SEASONALITY = {"S": 3600, "T": 1440, "H": 24, "D": 1, "W": 1, "M": 12, "B": 5, "Q": 4}


def base_freq(freq: str) -> tuple[str, int]:
    """('T', 15) for '15T'; old-style letters, as gluonts' norm_freq_str + reconvert."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)  # old aliases like 'H' are the data's own
        offset = pd.tseries.frequencies.to_offset(freq)
    name = offset.name.split("-")[0]
    return _OLD_NAMES.get(name, name), offset.n


def seasonality(freq: str) -> int:
    name, n = base_freq(freq)
    base = _SEASONALITY.get(name, 1)
    return base // n if base % n == 0 else 1


@dataclass(frozen=True)
class Config:
    name: str  # folder, e.g. "electricity/15T"
    term: str

    @property
    def key(self) -> str:
        """The leaderboard's id, e.g. 'electricity/15T/short' or 'm4_yearly/A/short'."""
        if "/" in self.name:
            ds, freq = self.name.split("/")
            ds = PRETTY.get(ds.lower(), ds.lower())
        else:
            ds = PRETTY.get(self.name.lower(), self.name.lower())
            freq = json.loads(PROPERTIES.read_text())[ds]["frequency"]
        return f"{ds}/{freq}/{self.term}"


def configs() -> list[Config]:
    out = [Config(name, "short") for name in SHORT]
    out += [Config(name, term) for term in ("medium", "long") for name in MED_LONG]
    return out


@dataclass
class Window:
    item: str
    context: np.ndarray
    label: np.ndarray


class Dataset:
    def __init__(self, config: Config, root: Path = ROOT) -> None:
        self.config = config
        tables = [read_arrow(p) for p in sorted((root / config.name).glob("*.arrow"))]
        self.rows: list[tuple[str, np.ndarray]] = []
        for table in tables:
            items = table.column("item_id").to_pylist()
            targets = table.column("target")
            for i in range(table.num_rows):
                t = targets[i].values
                if _is_list(t.type):
                    for v in range(len(t)):
                        self.rows.append((f"{items[i]}_dim{v}", _floats(t[v].values)))
                else:
                    self.rows.append((items[i], _floats(t)))
        self.freq: str = tables[0].column("freq")[0].as_py()
        self.multivariate = any(_is_list(tb.column("target").type.value_type) for tb in tables)

    @cached_property
    def prediction_length(self) -> int:
        name, _ = base_freq(self.freq)
        table = M4_PRED if "m4" in self.config.name else PRED
        return TERMS[self.config.term] * table[name]

    @cached_property
    def windows(self) -> int:
        if "m4" in self.config.name:
            return 1
        # the official code measures only the first variate of multivariate rows; after the
        # split every variate of a row has that length, so the minimum is the same
        return window_count(min(len(v) for _, v in self.rows), self.prediction_length)

    @property
    def season(self) -> int:
        return seasonality(self.freq)

    def test_windows(self) -> Iterator[Window]:
        return split(self.rows, self.prediction_length, self.windows)


def window_count(shortest: int, h: int) -> int:
    return min(max(1, math.ceil(TEST_SPLIT * shortest / h)), MAX_WINDOW)


def split(rows: list[tuple[str, np.ndarray]], h: int, w: int) -> Iterator[Window]:
    """The last w*h points of each series as w back-to-back windows of length h."""
    for item, values in rows:
        for k in range(w):
            cut = len(values) - h * (w - k)
            yield Window(item, values[:cut], values[cut: cut + h])


def _is_list(t: object) -> bool:
    import pyarrow as pa

    return bool(pa.types.is_list(t) or pa.types.is_fixed_size_list(t) or pa.types.is_large_list(t))


def _floats(arr: object) -> np.ndarray:
    return np.asarray(arr.to_numpy(zero_copy_only=False), dtype=np.float32)  # type: ignore[attr-defined]


def main() -> None:
    for c in configs():
        ds = Dataset(c)
        print(f"{c.key:45s} series {len(ds.rows):6d}  h {ds.prediction_length:4d}  "
              f"windows {ds.windows:2d}  season {ds.season}")


if __name__ == "__main__":
    main()
