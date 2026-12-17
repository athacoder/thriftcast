# Thriftcast

A small time-series foundation model, written from scratch in PyTorch and trained on one
6 GB laptop GPU. The question: for a fixed number of GPU-hours, which model size and which
mix of real and synthetic data forecast best on series the model has never seen?

**Status:** Phase 3 (the model). Data engine and evaluation harness are built; the first
5M training run is next.

## Setup

Windows, Python 3.13, an NVIDIA GPU:

```bash
py -3.13 -m venv .venv
.venv/Scripts/python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
.venv/Scripts/python -m pip install -e ".[dev,bars]"
.venv/Scripts/python -m pytest -q
```

## Hardware measurement

```bash
.venv/Scripts/python -m thriftcast.bench grid      # throughput and memory, 0.8M-151M params
.venv/Scripts/python -m thriftcast.bench kernels   # which attention kernels run
.venv/Scripts/python -m thriftcast.bench soak      # 30 minutes at 25M: does it throttle?
```

Results are written to `runs/`.

## Data

```bash
.venv/Scripts/python -m thriftcast.corpus build   # sample of GiftEvalPretrain, about 36 GB download
.venv/Scripts/python -m thriftcast.synth build    # 2M synthetic series on the GPU
.venv/Scripts/python -m thriftcast.indian build   # frozen Indian held-out set
```

See [docs/data.md](docs/data.md).

## Evaluation

```bash
.venv/Scripts/python -m thriftcast.evaluate gifteval seasonal_naive
.venv/Scripts/python -m thriftcast.evaluate compare seasonal_naive Seasonal_Naive
.venv/Scripts/python -m thriftcast.evaluate indian auto_ets
```

Scores match the published GIFT-Eval numbers; see [docs/evaluation.md](docs/evaluation.md).

## Use

```python
import thriftcast

model = thriftcast.load("release/thriftcast-m5")
fc = model.forecast(series, horizon=12)   # fc.median, fc.interval(0.8), fc.to_frame()
```

See [docs/release.md](docs/release.md). Weights are not published yet; when they are, they
will be CC BY-NC 4.0 (non-commercial), the strictest terms among the training sources
([docs/data.md](docs/data.md)).

## Training

```bash
.venv/Scripts/python -m thriftcast.train --name m5 --flops 7.2e15     # 4.95M params, 0.25 GPU-hour
.venv/Scripts/python -m thriftcast.evaluate validation runs/m5/ckpt.pt
.venv/Scripts/python -m thriftcast.ablate run                           # Phase 4: 7 settings x 3 seeds
```

See [docs/model.md](docs/model.md).

## The fixed-budget study

```bash
.venv/Scripts/python -m thriftcast.study run --stage 1   # 15 runs at 0.25, 1 and 4 GPU-hours
.venv/Scripts/python -m thriftcast.study fit             # best size per budget, exponent, figure
```

See [docs/study.md](docs/study.md).

## Error analysis

```
.venv/Scripts/python -m thriftcast.analyse breakdown --by domain <models...>   # or frequency, term
.venv/Scripts/python -m thriftcast.analyse wins <model> <others...>           # configs won on MASE
.venv/Scripts/python -m thriftcast.analyse probe runs/<name>/ckpt.pt          # seasonal-period probe
```

Tables go to `results/analysis/`. The write-up draft is [docs/report.md](docs/report.md).

## Licence

Code: MIT. Model weights: CC BY-NC 4.0 (see above).
