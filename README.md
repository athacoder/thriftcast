# Thriftcast

A small time-series foundation model, written from scratch in PyTorch and trained on one
6 GB laptop GPU. The question: for a fixed number of GPU-hours, which model size and which
mix of real and synthetic data forecast best on series the model has never seen?

**Status:** Phase 0 (setup and hardware measurement). No model trained yet.

## Setup

Windows, Python 3.13, an NVIDIA GPU:

```bash
py -3.13 -m venv .venv
.venv/Scripts/python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
.venv/Scripts/python -m pip install -e ".[dev]"
.venv/Scripts/python -m pytest -q
```

## Hardware measurement

```bash
.venv/Scripts/python -m thriftcast.bench grid      # throughput and memory, 0.8M-151M params
.venv/Scripts/python -m thriftcast.bench kernels   # which attention kernels run
.venv/Scripts/python -m thriftcast.bench soak      # 30 minutes at 25M: does it throttle?
```

Results are written to `runs/`.

## Licence

MIT.
