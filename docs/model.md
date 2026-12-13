# Model

Written by hand in PyTorch (`src/thriftcast/model.py`); no Hugging Face model classes.

## Shape

| Part | What |
|---|---|
| Input | 1,040 points = 65 patches of 16; position t predicts patch t+1 |
| Normalisation | Causal: patch t is scaled by the mean and standard deviation of all observed points up to the end of patch t |
| Patch embedding | 16 scaled values + 16 observed flags, residual MLP to `d` |
| Blocks | Pre-norm (RMSNorm), causal self-attention with RoPE, GELU MLP (4d) |
| Head | Residual MLP to 16 points x 9 quantiles (0.1 ... 0.9) |
| Loss | Pinball loss in each position's own scale; missing targets and positions with nothing observed yet are left out |
| Forecasting | The last 1,024 points of context; roll forward a patch at a time, feeding the median back |

The default size (`d`=256, 6 layers, 4 heads) has 4.95M parameters.

## Why causal normalisation

Every position is trained at once. If each window were scaled by its own overall mean and
spread, position t would see statistics that include the points it is asked to predict.
Scaling patch t by statistics up to patch t removes that. At the last position the
statistics cover the whole context, so forecasting is ordinary instance normalisation.

Scaled values are clipped to +-100 and a flat stretch gets a floor of 1e-3 x |mean| on its
spread, so a jump after a constant run cannot produce huge inputs or targets.

## Training

`src/thriftcast/train.py`: AdamW (betas 0.9/0.95, weight decay 0.1 on matrices only),
linear warm-up then cosine decay to 10% of the peak learning rate, gradient clipping at
1.0, bf16 autocast on the GPU, gradient accumulation.

- Data: 75% real windows from the corpus minus the 8 validation groups, 25% synthetic
  (`real_fraction`). The batch for step s comes from a generator seeded by (seed, s), so a
  background thread can prepare batches ahead and a resumed run sees the same batches.
- Budgets: `--flops` sets the step count from 6N + 12·L·T·d FLOPs per token (as in the
  Phase 0 benchmark), so runs of different sizes can be compared at equal compute.
- Output: `runs/<name>/config.json`, `log.jsonl` (train loss every 25 steps, validation
  loss on fixed held-out batches), `ckpt.pt` (latest, written atomically; git-ignored).

## Checks

`tests/test_model.py` and `tests/test_train.py`: output shapes; changing a future point
leaves earlier outputs unchanged; the normalisation statistics; missing values and
padding; a tiny model overfits one batch; quantile forecasts are ordered; a run stopped
after 3 steps and resumed gives exactly the losses of an unbroken run (CPU).
