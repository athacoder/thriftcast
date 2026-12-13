# Thriftcast

A small time-series foundation model, written from scratch in PyTorch and trained on one
6 GB laptop GPU. The question: for a fixed number of GPU-hours, which model size and which
mix of real and synthetic data forecast best on series the model has never seen?

**Status:** Phase 2 (baselines and evaluation). The data engine is built; no model trained yet.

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

## Licence

MIT.
