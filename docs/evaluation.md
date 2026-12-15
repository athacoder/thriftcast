# Evaluation

Every model, including Thriftcast, is scored by the same code: `thriftcast.evaluate`.

## GIFT-Eval test set

The 97 configurations of GIFT-Eval (55 datasets at the short horizon, 21 of them also at
medium and long). Data: `Salesforce/GiftEval` on Hugging Face, 1.6 GB, in `data/gifteval/`.

The official package pins numpy 1.26 and gluonts 0.15, which do not install on Python 3.13,
so `thriftcast.gifteval` and `thriftcast.metrics` reimplement the parts that set the numbers:

- prediction length from the frequency (M4 has its own table), times 1, 10 or 15 for
  short, medium and long;
- windows = ceil(0.1 x shortest series / prediction length), clipped to 1..20 (M4: 1);
  each window is forecast from everything before it;
- multivariate datasets are split into univariate series;
- MASE on the median, with the seasonal error from each window's own context and gluonts'
  seasonality per frequency; WQL as the mean over the 9 quantiles of the weighted
  quantile loss (the leaderboard calls this CRPS); both pooled over all windows of a
  configuration;
- the summary score divides each configuration by seasonal-naive and takes the geometric
  mean, as the leaderboard Space does (`src/utils.py`, `standardize_df` then `stats.gmean`).

### Check against published numbers

`python -m thriftcast.evaluate compare <ours> <published>` fetches a model's
`all_results.csv` from the GIFT-Eval repository and reports the largest gap.

| Model | Configurations | Largest gap, MASE | Largest gap, WQL |
|---|---|---|---|
| Seasonal-naive | 97 | 0.00% | 0.00% |
| Chronos-Bolt-small, short horizon | 55 | 1.1% | 3.1% |
| Chronos-Bolt-small, medium and long | 42 | 16.2% | 14.5% |

Chronos-Bolt-small's medium and long scores differ because the library changed. The
published file dates from 2024-12-05; `chronos-forecasting` replaced Bolt's long-horizon
method on 2025-11-06 (PR #366), and this project runs version 3.0. Over all 97
configurations the aggregate barely moves:

| Chronos-Bolt-small, relative to seasonal-naive | MASE | WQL |
|---|---|---|
| Ours, short / medium / long | 0.741 / 0.926 / 0.978 | 0.543 / 0.594 / 0.590 |
| Published, short / medium / long | 0.742 / 0.920 / 0.962 | 0.543 / 0.630 / 0.617 |
| Ours, all 97 | 0.826 | 0.564 |
| Published, all 97 | 0.822 | 0.577 |

All models here run with the same library version, so the comparison between them is fair;
Bolt numbers quoted from the leaderboard are not directly comparable on long horizons.

Toto 2.0 4M matched to four decimals on the five univariate configurations checked
(m4_weekly, m4_hourly, hospital, us_births/D, car_parts).

### Protocol difference for multivariate datasets

This harness splits multivariate datasets into univariate series for every model, because
Thriftcast is univariate. Toto 2.0's published numbers forecast the variates jointly, so on
multivariate configurations our Toto scores differ from the leaderboard. The comparison
in this project is univariate for all models.

## Models

| Name | What | How it runs |
|---|---|---|
| `seasonal_naive` | Repeats the last season | statsforecast, as GIFT-Eval's wrapper |
| `auto_ets`, `auto_arima` | statsforecast AutoETS, AutoARIMA (last 1,000 points) | Indian set only; GIFT-Eval scores are fetched from the published files |
| `lightgbm` | Global trees per batch of 1,024 series, one model per quantile, direct multi-step | Features: last 64 values, step, season position, seasonal-naive value; level-scaled |
| `chronos_bolt_{tiny,mini,small}` | Chronos-Bolt 8.7M / 21.2M / 47.7M | `chronos-forecasting` 3.0, float32 on the GPU |
| `chronos_2_small` | Chronos-2 small, 27.9M | same |
| `chronos_3_{tiny,mini}` | Chronos-3 tiny 24.7M, mini 46.4M (released 27-30 Nov 2026) | same |
| `toto_2_{4m,22m}` | Toto 2.0, 4.1M / 21.9M | `toto-models` GluonTS predictor, context 4096 |
| TTM-R2 | Granite TTM r2 | published GIFT-Eval scores only: `granite-tsfm` requires torch < 2.12 |

Published AutoETS has intervals that explode on a few long-horizon configurations (WQL
2.6e24 on electricity/H/long), which makes its relative WQL meaningless; its MASE is usable.

## Indian held-out set

Each group of the frozen Indian set (see `docs/data.md`) is scored as one GIFT-Eval
short-term configuration: horizon 30 days (electricity) or 12 months (food prices, CPI),
the same window rule, seasonality 1 for daily and 12 for monthly.

## Validation groups

`python -m thriftcast.evaluate validation <model or checkpoint>` scores the 8 held-out
pretraining groups (`configs/validation_groups.json`) the same way: 256 series per group,
sampled by seed, GIFT-Eval short-term horizon and windows. This is the set for design
choices and checkpoint picking; GIFT-Eval and the Indian set are never used for that.

## Running the GPU models

- GPU calls take at most 16,384 / horizon series. Chronos-Bolt-small at 256 series and
  horizon 480 needed 11.7 GB on the 6 GB card; Windows then pages GPU memory into system
  RAM and the run crawls instead of failing (two runs made no progress in an hour).
- Beyond 64 steps Chronos-Bolt forecasts the next block once per quantile (9x the batch)
  and reduces the 81 paths back to 9 quantiles: the library's own long-horizon method.
  Medium and long configurations therefore cost most of a Bolt run.

## Results

Written by `python -m thriftcast.evaluate table gifteval|indian` to
`results/<suite>/summary.md`.

Relative to seasonal-naive, geometric mean over configurations; lower is better. Parameter
counts above are read from the weight files. As of 2026-12-15, with the remaining GPU
models still running (Bolt-tiny has 55 of 97 configurations, the short ones only):

GIFT-Eval:

| Model | MASE | WQL | Configs (of 97) |
|---|---|---|---|
| chronos_bolt_small | 0.826 | 0.564 | 97 |
| chronos_bolt_tiny | 0.774 | 0.575 | 55 |
| lightgbm | 0.852 | 0.606 | 97 |
| TTM-R2-Pretrained (published) | 1.020 | 0.873 | 97 |
| Auto_Arima (published) | 1.074 | 0.912 | 97 |
| seasonal_naive | 1.000 | 1.000 | 97 |
| Auto_ETS (published) | 1.212 | 7.489 | 97 |

Published AutoETS's WQL is inflated by the exploding intervals noted above.

Indian held-out set (3 groups):

| Model | MASE | WQL | Configs (of 3) |
|---|---|---|---|
| lightgbm | 1.046 | 0.737 | 3 |
| chronos_bolt_small | 0.873 | 0.786 | 3 |
| auto_arima | 0.888 | 0.807 | 3 |
| chronos_bolt_tiny | 0.884 | 0.809 | 3 |
| auto_ets | 0.863 | 0.848 | 3 |
| seasonal_naive | 1.000 | 1.000 | 3 |

On GIFT-Eval the pretrained Bolt-small beats every statistical baseline. On the Indian set
nothing clearly wins: LightGBM has the best intervals (WQL 0.737) but the worst medians,
and the four other models sit within 0.86 to 0.89 MASE.

