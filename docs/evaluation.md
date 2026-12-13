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
| `chronos_bolt_{tiny,mini,small}` | Chronos-Bolt 9M / 21M / 48M | `chronos-forecasting` 3.0, float32 on the GPU |
| `chronos_2_small` | Chronos-2 small, 28M | same |
| `chronos_3_{tiny,mini}` | Chronos-3 tiny 25M, mini (released 27-30 Nov 2026) | same |
| `toto_2_{4m,22m}` | Toto 2.0 | `toto-models` GluonTS predictor, context 4096 |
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
