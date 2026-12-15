# Release

## Using a model

```python
import thriftcast

model = thriftcast.load("release/thriftcast-m5")   # release folder, checkpoint, run folder or HF repo id
fc = model.forecast(series, horizon=12)            # array, list or pandas Series; NaN for missing
fc.median                 # [12]
fc.interval(0.8)          # (10th, 90th percentile)
fc.to_frame()             # q10 ... q90; dated rows if the input had a regular DatetimeIndex

thriftcast.forecast([s1, s2], 12, model="release/thriftcast-m5")   # a list gives a list
```

Only the last `context` points (1,024 for the default model) are read.

## Packaging

```bash
python -m thriftcast.release export runs/m5 release/thriftcast-m5   # model.safetensors, config.json, README.md
python -m thriftcast.release demo runs/m5                          # site/data.json for the demo page
```

`config.json` holds the model config and, for a point-head model, its conformal offsets.
`README.md` is the Hugging Face model card: architecture, training run, scores relative to
seasonal-naive on each test set that has a full score file, limits, and licence.

## Publishing weights: blocked on the licence check

The pretraining corpus (GiftEvalPretrain) is tagged Apache-2.0 but released "for research
purposes only", and the terms of its 87 upstream sources are not published
(`docs/data.md`). `release push` refuses to run without `--licences-checked`, and pushes
to a private repo. Until each source is checked, publish code and results only.

## Demo page

`site/index.html` is a static page for GitHub Pages: pick a series, see its last stretch
held back and forecast, with 40% and 80% ranges, a hover readout and a table view. It reads
`site/data.json`, written by `release demo`:

- 6 WFP India food-price series (CC BY 3.0 IGO; attribution on the page), one per
  commodity, each with at least 8 years of data; the last 12 months are forecast.
- 3 series from the project's own synthetic generator; the last 64 steps are forecast.
- The Indian electricity and CPI series are left out: neither has a stated licence that
  allows republishing their values.

Checked 2026-12-15 in a browser with sample data from a throwaway model: light and dark
themes, series switching, hover readout, table view, and a 375 px phone width.
