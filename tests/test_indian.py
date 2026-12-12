from pathlib import Path

import numpy as np
import pytest

from thriftcast import indian

HEADER = ("date,admin1,admin2,market,market_id,latitude,longitude,category,commodity,"
          "commodity_id,unit,priceflag,pricetype,currency,price,usdprice\n")


def row(date: str, price: float) -> str:
    return f"{date},D,D,Delhi,1,0,0,c,Rice,1,KG,actual,Retail,INR,{price},0\n"


def test_food_prices_fill_gaps_and_drop_copied_months(tmp_path: Path,
                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    lines = [HEADER, "#date,#adm1,,,,,,,,,,,,,,\n", row("2024-09-15", 10), row("2024-11-15", 99),
             row("2025-01-15", 12)]
    (tmp_path / "wfp_food_prices_ind.csv").write_text("".join(lines))
    monkeypatch.setattr(indian, "RAW", tmp_path)
    [(key, values)] = indian.food_prices()
    assert key == "Delhi|Rice|Retail|KG"
    # Sep, Oct (gap), Nov (copied month, dropped), Dec (gap), Jan
    assert values.tolist()[0] == 10 and values.tolist()[-1] == 12
    assert len(values) == 5 and np.isnan(values[1:4]).all()


def test_trim_cuts_leading_and_trailing_missing() -> None:
    x = np.array([np.nan, 1.0, np.nan, 2.0, np.nan])
    assert np.array_equal(indian.trim(x), np.array([1.0, np.nan, 2.0]), equal_nan=True)
