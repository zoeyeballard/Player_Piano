# Zoey Part 2 Notes

## RBF/linear SVR search

I searched RBF and linear SVR configurations with five-fold cross-validation on the 2,400-row 80% pool and aligned OOF predictions to stable row IDs. The RBF and linear candidates used fold features fit only within each fold.

Selected RBF: C=0.316228, epsilon=0.007500, gamma=0.0001, CV RMSE=0.247380 (sd=0.001905). Selected linear: C=0.100000, epsilon=0.100000, CV RMSE=0.248438 (sd=0.002649).

## Dense branch and combining layers

The dense branch receives the standardized salary, experience, ordinal education, AI exposure, and tech-growth inputs. It feeds ReLU/dropout hidden stacks into a shared combining head with the positional 1D convolution branch. The final head uses ReLU then a sigmoid output.

## CNN tuning protocol

I tested learning rates 1e-4, 3e-4, 1e-3, 3e-3, and 1e-2 for 150 epochs using 2 seeds and all 5 folds. The selected learning rate is 0.001; the selected fixed epoch is 10, with the within-0.5% flat region spanning epochs 1-7.

## OOF comparison

| method         |     rmse |      mae |        r2 |   rmse_sd |   mae_sd |    r2_sd |
|:---------------|---------:|---------:|----------:|----------:|---------:|---------:|
| mean_predictor | 0.247616 | 0.209313 | -0.000602 |  0.001707 | 0.002707 | 0.000518 |
| linear_svr     | 0.248438 | 0.209350 | -0.007239 |  0.002649 | 0.002832 | 0.009884 |
| rbf_svr        | 0.247380 | 0.209055 |  0.001315 |  0.001905 | 0.002736 | 0.002407 |
| cnn_clustered  | 0.247639 | 0.209080 | -0.000783 |  0.001817 | 0.002534 | 0.003791 |
| cnn_natural    | 0.247640 | 0.209070 | -0.000793 |  0.001772 | 0.002451 | 0.002991 |
| cnn_shuffled   | 0.247641 | 0.209070 | -0.000797 |  0.001850 | 0.002535 | 0.003891 |

## Caveats

- The data are simulated; findings describe fit quality on this dataset, not real-world occupation outcomes.
- Daniel's pipeline and Hussain's metrics/convolution branch are stand-ins until their real implementations pass the contracts.
- Ordered skill clustering is recomputed on each fold's training rows for CV, while the team plan uses ordering conventions that should be reconciled after swaps.
- The fixed final epoch was selected from 64%-size training folds and reused on the final 80% pool.
- CNN uncertainty is represented across seeds and folds only.
- The held-out test set was not used for tuning or reported metrics.

Final-fit split fingerprint: ac599db668cc
