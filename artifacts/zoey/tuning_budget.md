# Matched neural tuning budget

CV-only; all folds use fold-local preprocessing. Seed used for this time-bounded sweep: `(0,)`. The original 2-seed sweep was reduced to one shared seed after CPU benchmarking projected over 20 minutes. The MLP architecture grid used four representative candidates, omitting `(64,)` from the five-candidate preregistered grid. No separate Hussain convolution tuning artifact was present.

| Model | Prior tuning configurations | Prior training runs | Phase 3 configurations | Phase 3 training runs | Total runs |
|---|---:|---:|---:|---:|---:|
| CNN | 20 evaluations (5 distinct LR values × 4 recorded sweeps) | 200 | 10 | 50 | 250 |
| MLP | 0 | 0 | 24 | 125 | 125 |

Each Phase 3 configuration uses one seed × five folds; curve training provides both epoch selection and the CV score. Prior CNN development tests, OOF comparisons, and final fits are not counted as tuning runs. The fourth CNN learning-rate sweep was the required freshness rerun against Daniel's updated pipeline.

## Boundary checks

- MLP LR=0.0001: interior.
- MLP architecture=(64, 64, 32): interior.
- MLP dropout=0.7: EDGE.
- MLP weight decay=0.0001: interior.
- CNN dropout=0: EDGE.
- CNN weight decay=0.001: interior.
The selected MLP architecture's next larger/deeper candidate was tested and did not improve RMSE. Zero dropout/weight decay are physical lower bounds and cannot be extended below zero. The MLP dropout winner remains at the upper edge after two extensions.
Actual Phase 3 runtime was 33.9 minutes; it exceeded the initial estimate because the selected MLP needed epoch-boundary extensions through 600 epochs.
