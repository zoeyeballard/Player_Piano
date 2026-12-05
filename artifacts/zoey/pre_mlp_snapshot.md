# Pre-MLP Snapshot

## Provenance and freshness

- Current branch at snapshot: `zoey/mlp`, branched from the tagged Part 2 state `pre-mlp-v1`.
- Current data split fingerprint: `5058ce5ca3d6`.
- Daniel stand-in: `True`; Hussain stand-in: `True`.
- Model artifacts were generated using code commit `f9ebb7c8ccc637d334a656066bf59b9427b1f811` and committed with the Part 2 output state at `86822c02335871dee0804d09b0325f010318767a`.
- The current fingerprint and both stand-in flags match the saved SVR/CNN artifacts and final-fit manifest; results are current, so `make all` is not required before MLP work.
- No MLP result/configuration exists yet.

## Existing cross-validation results

Mean and standard deviation are across the five CV folds, from `artifacts/zoey/oof_comparison.csv`.

| Model | RMSE mean | RMSE SD | MAE mean | MAE SD | R² mean | R² SD |
|---|---:|---:|---:|---:|---:|---:|
| Mean predictor | 0.247616 | 0.001707 | 0.209313 | 0.002707 | -0.000602 | 0.000518 |
| Linear SVR | 0.248435 | 0.002656 | 0.209346 | 0.002837 | -0.007217 | 0.009956 |
| RBF SVR | 0.247380 | 0.001905 | 0.209055 | 0.002736 | 0.001315 | 0.002407 |
| CNN, clustered skills | 0.247657 | 0.001773 | 0.209185 | 0.002591 | -0.000932 | 0.004029 |
| CNN, natural skills | 0.247629 | 0.001679 | 0.209154 | 0.002517 | -0.000704 | 0.003000 |
| CNN, shuffled skills | 0.247591 | 0.001779 | 0.209066 | 0.002589 | -0.000392 | 0.003928 |

## Selected CNN configuration

From `artifacts/zoey/selected_cnn.json`:

```json
{
  "lr": 0.001,
  "epochs": 1,
  "weight_decay": 0.0001,
  "batch_size": 64,
  "dense_hidden": [64, 32],
  "dense_dropout": 0.1,
  "head_hidden": 32,
  "conv_n_filters": 16,
  "conv_kernel_size": 3,
  "conv_out_dim": 32,
  "conv_dropout": 0.1
}
```

## CNN tuning history and skill correlations

- Distinct CNN learning-rate configurations evaluated: 5.
- Each complete sweep used 2 seeds × 5 folds = 10 fits per configuration, or 50 fold/seed training runs per sweep.
- Three full learning-rate sweep executions are recorded in the work history (including the original sweep later corrected for edge-smoothing, its corrected rerun, and the clean Phase 8 reproduction): 150 sweep training runs total. Development tests, OOF comparisons, integration controls, and final fits are not included in that tuning-run count.
- No Hussain convolution-tuning artifact (`artifacts/hussain/selected_conv.json`) is present; convolution filters/kernel were not separately tuned.
- Recomputed on fold 0 training data: mean absolute off-diagonal skill correlation is 0.020362 Pearson and 0.020421 Spearman.
- The low correlation indicates little structure for correlation-based skill ordering to exploit.

## Handoff document locations

- Daniel: `src/piano/daniel/Project_Piano_Daniel.md` exists; no root copy exists.
- Hussain: `src/piano/hussain/Project_Piano_Hussain.md` exists; no root copy exists.
