# Compute-optimal time-series foundation models on one consumer GPU

**Draft, 2026-12-16.** Sections marked *pending* wait for runs that have not finished: the
ablations (Phase 4), the fixed-budget study (Phase 5) and the final model.

## Summary

Thriftcast is a time-series foundation model written from scratch in PyTorch and trained
on a 6 GB laptop GPU. A time-series foundation model is one pretrained network that
forecasts series it has never seen, with no retraining ("zero-shot"). The project asks
two questions. For a fixed number of GPU-hours, which model size and which mix of real and
synthetic data give the lowest error? And how does a model of this size do against
classical methods and public models of the same size class, on the standard benchmark and
on Indian data that is not in the public pretraining corpora?

*Pending:* the fitted rule for the best size against the budget, and the final model's
scores.

## 1. What is new here

Scaling laws for time-series models are published (Edwards et al. 2024; Yao et al., ICLR
2025; Dai et al., arXiv 2610.05269), and small models exist at the top end (Toto 2.0 4M and
22M, Granite TTM, TinyCast, Tiny-TSM, arXiv 2511.19272). What this project adds:

1. **A fixed-budget (IsoFLOP) study at the small end.** Several model sizes are trained at
   the same compute, and the size with the lowest held-out loss is found for each budget.
   The published laws vary size or data, not size at fixed compute on one consumer GPU.
2. **The real/synthetic mix at fixed compute.** "Mix, Don't Pick" (arXiv 2606.09912) finds
   the best ratio depends on the architecture, but does not hold compute fixed.
3. **An Indian held-out set**: daily state electricity demand, monthly food prices and
   CPI, none of it in the public pretraining corpora.
4. **Each design choice tested by turning it off**, at equal compute and with three seeds.

An IsoFLOP study of tabular foundation models (arXiv 2611.24214) warns that picking
compute-optimal settings on too few evaluation datasets gives over-optimistic estimates.
This study selects on 8 held-out pretraining groups and reports the test sets separately.

## 2. Setup

**Hardware.** RTX 3050 6 GB Laptop GPU, 24 GB RAM, Windows. Measured: about 9 TFLOP/s in
bf16 for a 25M model over a 30-minute soak; the plan uses 8 TFLOP/s, so 1 GPU-hour is
2.88e16 FLOPs. Compute, not memory, is the limit: 151M parameters train in 2.4 GB with gradient
checkpointing.

**Data.**

- Pretraining: GiftEvalPretrain converted to 1.27M series and 7.05B points in 87 groups,
  plus 2M synthetic series (KernelSynth and a structural generator with trend, several
  seasonalities, regime switches and heavy-tailed noise).
- Validation: 8 whole groups held out from training, 256 series each. Every design choice
  and checkpoint pick uses only this set.
- Tests: GIFT-Eval (97 configurations) and the Indian set (electricity: 129 daily series;
  food prices: 1,140 monthly; CPI: 15 monthly). The Indian set was frozen and hashed on
  2026-12-12, before any model saw it.

**Evaluation.** GIFT-Eval's protocol, reimplemented because its pinned dependencies do not
install on Python 3.13: MASE on the median, WQL over the 9 quantiles, each configuration
divided by seasonal-naive, geometric mean over configurations. Seasonal-naive reproduces
the published file exactly on all 97 configurations. Chronos-Bolt-small matches on the 55
short-horizon configurations; on medium and long horizons it differs by up to 16% because
the library changed Bolt's long-horizon method after the published run (details in
`docs/evaluation.md`). All models here run on the same library version.

## 3. The model

A decoder-only transformer over patches of 16 points with a 1,024-point context:

- causal instance normalisation, so position t never sees statistics of the points it
  predicts;
- patch embedding of the scaled values plus observed flags, so missing values need no
  imputation;
- pre-norm blocks with RMSNorm, rotary position embedding and causal attention;
- a head that outputs 9 quantiles per point, trained with pinball loss;
- forecasts beyond one patch roll forward on the median.

Training: AdamW, warm-up then cosine decay, bf16, a step count set by a FLOP budget, and
exact resume (a resumed run reproduces an unbroken one step for step, checked on the GPU).

A first 5M-parameter model (0.25 GPU-hour) scores 0.440 MASE and 0.328 WQL on the
validation groups, relative to seasonal-naive.

## 4. Ablations

Seven settings of a 10.2M model at the same compute (1.44e16 FLOPs), three seeds each:
the base design; value bins with cross-entropy (Chronos' tokenisation); an encoder with
learned query tokens; no normalisation; a point forecast with conformal intervals; and
patches of 8 and 32. Confounds (bins uses a 512-point context, steps differ by token count)
are listed in `docs/model.md`.

*Pending:* the validation table and the chosen design.

## 5. The fixed-budget study

Budgets of 0.25, 1 and 4 GPU-hours, five sizes each (1/4 to 4 times a starting guess),
1.9M to 124M parameters, all fixed in `configs/isoflop_plan.json` before any run. Per
budget a parabola of validation loss against log size gives the best size; across budgets
a power law gives how the best size grows with compute, with a bootstrap interval. Stage 2
adds the real/synthetic mix study, extra seeds and a repeat check, by rules written before
stage 1. The learning-rate rule is fixed rather than tuned per size, which could shift the
best size.

*Pending:* the IsoFLOP figure, the fitted exponent and the mix result.

## 6. Results against the bars

Relative to seasonal-naive, geometric mean; lower is better. Baselines so far (the rest
are still running):

| Model | GIFT-Eval MASE / WQL | Indian set MASE / WQL |
|---|---|---|
| Chronos-Bolt-small (48M) | 0.826 / 0.564 | 0.873 / 0.786 |
| LightGBM, trained per dataset | 0.852 / 0.606 | 1.046 / 0.737 |
| AutoARIMA | 1.074 / 0.912 (published) | 0.888 / 0.807 |
| AutoETS | 1.212 / – (published intervals explode) | 0.863 / 0.848 |

Early findings from the error analysis (`python -m thriftcast.analyse`):

- Zero-shot Bolt-small beats LightGBM on 68 of 97 GIFT-Eval configurations, but loses on
  Web/CloudOps (MASE 1.056 vs 0.779), on sub-hourly data, and on medium and long horizons.
- On Indian daily electricity every model has a higher median error than seasonal-naive
  (MASE 1.27 to 3.15), while all of them beat it on CPI and food prices.

*Pending:* the final model in this table, and the breakdown by domain, frequency and
horizon for it.

## 7. What the model learns about seasonality

A linear probe (a logistic regression on the hidden states, averaged over tokens) tries to
recover a synthetic series' seasonal period from six close choices (20 to 30 points, heavy
noise). The control is the same network with random weights.

| Block | 5M model | Same shape, untrained |
|---|---|---|
| 1 | 0.818 | 0.282 |
| 2 | 0.819 | 0.267 |
| 3 | 0.782 | 0.301 |
| 4 | 0.759 | 0.280 |
| 5 | 0.746 | 0.275 |
| 6 | 0.749 | 0.271 |

Chance is 0.167. The period is most linearly readable after the first two blocks and fades
slightly in later ones. A first version with well-separated periods (7 to 168) and light
noise gave 0.87 even with random weights, so it measured the input rather than training;
the harder task fixes that.

*Pending:* the same probe on the final model.

## 8. Limits

- One laptop GPU: budgets stop at 4 GPU-hours in the minimum plan, far less than the
  public models trained with.
- The Indian set has three groups; its aggregate moves a lot with one group.
- Validation selection uses 8 groups, which the tabular IsoFLOP paper warns can be
  optimistic.
- Calibration windows for the point-forecast ablation may overlap training windows.
- The pretraining corpus is released for research use; whether derived weights can be
  published depends on each source's terms (`docs/release.md`).

## Reproduce

```
python -m thriftcast.evaluate gifteval <model>       # and: indian, validation
python -m thriftcast.ablate run && python -m thriftcast.ablate table
python -m thriftcast.study run && python -m thriftcast.study fit
python -m thriftcast.analyse breakdown --by domain <models...>
python -m thriftcast.analyse probe runs/<name>/ckpt.pt
```
