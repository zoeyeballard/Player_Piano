# Pre-registered CNN-versus-MLP Decision Rule

This rule is fixed before any MLP result is generated. Do not change it after seeing MLP results.

## Data and protocol

Use the same 80% training/validation pool, the same five CV folds, and per-fold preprocessing fit only on each fold's training rows. Use seeds `(0, 1, 2, 3, 4)` for both neural models. Compute metrics with `piano.hussain.metrics`. Only CV results decide; do not consult the held-out test set.

## Pre-MLP reference values

The committed pre-MLP snapshot is `artifacts/zoey/pre_mlp_snapshot.md`, with split fingerprint `5058ce5ca3d6`.

- CNN clustered-order CV RMSE: `0.247657` (fold SD `0.001773`).
- CNN natural-order CV RMSE: `0.247629` (fold SD `0.001679`).
- CNN shuffled-order CV RMSE: `0.247591` (fold SD `0.001779`).
- Clustered minus shuffled RMSE: `+0.000067`; clustered ordering did not improve the saved CV comparison.
- Mean absolute skill correlation: Pearson `0.020362`, Spearman `0.020421` (both below `0.1`).
- Existing CNN configuration: learning rate `0.001`, selected epoch `1`, weight decay `0.0001`, batch size `64`, dense hidden `(64, 32)`, dense dropout `0.1`, head hidden `32`, convolution filters `16`, kernel size `3`, output dimension `32`, and convolution dropout `0.1`.
- The prior CNN tuning covered five learning-rate configurations with two seeds and five folds. No separate CNN dropout/weight-decay sweep or Hussain convolution architecture tuning is recorded.

## Fair-budget rule

Each neural model gets a learning-rate sweep, an early-stopping-epoch selection, and the same dropout-by-weight-decay sweep. The MLP additionally gets an architecture sweep over width and depth; the CNN's analogous structural tuning is whatever it already had (filters and kernel, if Hussain's tuning has been done). Tabulate configurations and total training runs for each model in the final report. If the MLP's budget is larger, say so.

## Quantities

- `d = mean CV RMSE(MLP) - mean CV RMSE(CNN)`, over all (seed, fold) entries.
- `s = max(sd_MLP, sd_CNN)`, where each SD is the seed-to-seed SD of the per-seed mean CV RMSE.
- `k` is the number of seeds (out of 5) for which the paired bootstrap 95% CI of `RMSE(CNN seed i) - RMSE(MLP seed i)`, computed on that seed's OOF predictions, excludes zero in the MLP's favor.
- `k'` is the corresponding number of seeds whose paired bootstrap CI excludes zero in the CNN's favor.

## Decision

- **Path A (MLP becomes the team's neural model)** if either:
  1. `d < -s` and `k >= 3`; or
  2. `|d| <= s` (a statistical tie) and the CNN's ordering evidence is weak: the CNN with the clustered skill order is not better than the same CNN with shuffled skill orders by more than the seed-to-seed SD, **or** the mean absolute skill correlation is below `0.1`.
- **Path B (CNN stays the team's neural model)** otherwise: if `d > s` with `k' >= 3`, or if it is a tie but the clustered order clearly beats shuffled orders.
- **Mixed or unclear** evidence (for example `d < -s` but `k < 3`) is treated as a tie and uses the tie clause above.

In both paths, include the MLP in the final fit and prediction interface. Final test evaluation reports SVR, CNN, and MLP, with the designated neural model from this rule as the headline neural comparison against SVR. The other neural model is descriptive.

## Honesty clause

Report both neural results whichever path wins. Call ties ties. Keep the simulated-data caveat.
