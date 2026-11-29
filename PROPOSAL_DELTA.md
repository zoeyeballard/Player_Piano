# Proposal deviation: neural model comparison

The proposal specified a 1D CNN using correlation-ordered skill features. We retained that model and its clustered, natural, and shuffled ordering controls, and added a feedforward MLP using all standardized tabular and skill inputs without assuming an ordering among skills.

On the 80% training pool, five-fold CV with five seeds found a close MLP/CNN tie (`d = -0.00000720`, `s = 0.00017703`; paired bootstrap counts `k=0`, `k'=0`). The clustered CNN did not outperform the shuffled-order control, and mean absolute skill correlations were low (Pearson 0.020362; Spearman 0.020421). The preregistered rule therefore selected **Path A**: designate the MLP as the team's neural model. This is a rule-based designation, not evidence that it outperforms the CNN or RBF SVR.

The selected MLP uses 15 standardized features, hidden layers (64, 64, 32), dropout 0.7, weight decay 0.0001, learning rate 0.0001, and 458 epochs. Tuning used one seed per configuration because of the CPU budget; the final CV comparison used five seeds for each neural model. The MLP had a separate architecture search (24 configurations, 125 runs); the CNN had 10 matched Phase 3 configurations plus prior work (250 total runs). Results are from simulated data, and the held-out test set remains unused.

| Model | CV RMSE mean | Fold SD | CV MAE mean | CV R² mean | Seed RMSE SD |
|---|---:|---:|---:|---:|---:|
| MLP (Path A designation) | 0.247633 | 0.001952 | 0.209197 | -0.000729 | 0.000177 |
| CNN, clustered | 0.247640 | 0.001977 | 0.209081 | -0.000788 | 0.000079 |
| CNN, shuffled | 0.247573 | 0.001893 | 0.208957 | -0.000254 | 0.000033 |
| RBF SVR | 0.247380 | 0.001905 | 0.209055 | 0.001315 | — |
