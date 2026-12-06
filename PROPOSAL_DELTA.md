# Proposal delta: current no-CNN submission

The proposal's convolutional model is not used in the current submission. Per the project
decision, the three submission notebooks report RBF/linear SVR and the feedforward MLP;
they contain no CNN code or results. Historical CNN artifacts are retained in
`artifacts/` for provenance and are not part of the current comparison tables.

The registered neural designation is MLP (Path A in the historical decision record).
That designation is not evidence that MLP outperforms the historical CNN or RBF SVR;
the CNN-dependent decision rule is not recomputed in the no-CNN notebooks.

## Verified CV and final-test results

The cross-validation values below use the fixed 2,400-row pool and five folds. Final-test
numbers come from the frozen references and are compared to the executed notebook output
in [NOTEBOOK_VERIFICATION.md](NOTEBOOK_VERIFICATION.md). Report writers should copy
numbers only from [REPORT_NUMBERS.md](REPORT_NUMBERS.md).

| Model | CV RMSE mean | CV fold SD | Final-test RMSE | Final-test MAE | Final-test R² |
|---|---:|---:|---:|---:|---:|
| Training-pool mean | 0.247616 | 0.001707 | 0.248824 | 0.212698 | -0.000058 |
| RBF SVR | 0.247380 | 0.001905 | 0.249863 | 0.213469 | -0.008430 |
| Linear SVR | 0.248438 | 0.002649 | 0.251644 | 0.214516 | -0.022854 |
| MLP (designated neural model) | 0.247634 | 0.001959 | 0.250095 | 0.213841 | -0.010300 |

No fitted model beats the training-pool-mean baseline on the final test RMSE, and all
fitted-model R² values are negative. The dataset is simulated, so these results do not
support real-world occupational forecasts.

## Test-set caveat

The final models and settings were frozen before scoring, but the held-out set was accessed
in repeated troubleshooting runs while aligning CPU thread settings. The current values
are therefore not a fresh one-shot evaluation. `artifacts/TEST_USED.lock` is unchanged;
that unchanged hash does not undo the prior evaluations.
