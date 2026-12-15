# The fixed-budget (IsoFLOP) study

`src/thriftcast/study.py`. The question: for a fixed training compute budget, what model
size gives the lowest validation loss, and how does that best size grow with the budget?

## Design

- **Budgets are FLOPs**, not wall time: 1 GPU-hour = 2.88e16 FLOPs (8 TFLOP/s). Small
  models use the GPU less well, so their runs take longer than the nominal hours.
- **Stage 1** (fixed before any run, in `configs/isoflop_plan.json`): 0.25, 1 and 4
  GPU-hours, 5 sizes each at 1/4, 1/2, 1, 2 and 4 times a starting guess of
  sqrt(C / 120) parameters (20 tokens per parameter, the language-model rule). All real
  data, seed 0. 1.9M to 124M parameters.
- **Stage 2** follows rules written in the plan file before stage 1 starts, applied by
  `study extend` to the stage 1 fit: the 16 GPU-hour sizes, the real/synthetic mix study,
  3 extra seeds of the best 1-hour run, and a repeat check on a quarter of the data.
  `extend --minimum` gives the plan's cut line (the 1-hour mix study only).
- **Shapes:** width a multiple of 64, 64-dimensional heads, width/layers between 40 and
  100, the parameter count nearest the target in log.
- **Same for every run:** 128 windows per step (the 124M size runs 64 x 2 accumulation),
  learning rate 1e-3 up to width 384 and 1e-3 x 384 / width above it, warm-up
  min(500, steps / 10), cosine decay to 10%.

The learning-rate rule is a fixed heuristic, not tuned per size. If it suits some sizes
better than others it shifts the best size; the seed and mix runs do not test this.

## Fit

- Per budget, a parabola of final validation loss against ln(parameters); its vertex is
  the best size. A budget whose parabola opens downward reports "no minimum" rather than
  an extrapolated size.
- Across budgets, best size = k x budget^alpha by least squares in log-log.
- The interval for alpha resamples each budget's runs with replacement (2,000 times) and
  refits; resamples with no minimum at some budget are dropped and counted.

`python -m thriftcast.study fit` writes `results/isoflop/fit.json`, `summary.md` and
`docs/figures/isoflop.png` (loss against size per budget, and best size against budget).

## Memory (measured 2026-12-15, `study probe`)

Peak at 128 windows: 0.34 GB (1.9M) to 3.15 GB (61M); 124M needs 64 x 2 (3.39 GB).
