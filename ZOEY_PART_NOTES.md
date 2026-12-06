# Zoey Part Notes: Current Submission

## Methods and ownership

The submission notebooks use RBF SVR, linear SVR, and a feedforward MLP. CNN is not used
in the current submission; legacy CNN artifacts are retained only for historical
provenance. Notebook 02 is the canonical model/CV analysis, and report values are sourced
from [REPORT_NUMBERS.md](REPORT_NUMBERS.md).

## Selected configurations

- RBF SVR: C=0.31622776601683794, epsilon=0.0075, gamma=0.0001.
- Linear SVR: C=0.1, epsilon=0.1.
- MLP: hidden layers (64, 64, 32), dropout=0.7, learning rate=0.0001,
  weight decay=0.0001, batch size 64, 458 epochs; final comparison uses five seeds.
- Split fingerprint: `ac599db668cc`; 2,400 pool rows and 600 test rows.

## Results and limitations

The five-fold CV RMSE means are 0.247380 (RBF SVR), 0.248438 (linear SVR), and
0.247634 (MLP). Final-test RMSE values are 0.249863, 0.251644, and 0.250095,
respectively, compared with the training-pool-mean baseline of 0.248824. None of the
fitted models beats the baseline on the final test set; their R² values are negative.

The held-out set was accessed in repeated troubleshooting runs while matching the
persisted MLP's single-thread fit policy. These figures are not a fresh one-shot estimate.
The dataset is simulated and results should not be interpreted as real-world occupation
forecasts.

## Pool-only diagnostics

Job_Title has 20 levels and a large association with the simulated target (eta-squared
0.857520, ANOVA F=753.898). This post-hoc signal is diagnostic only; Job_Title is not
used by the registered SVR/MLP models. The strongest absolute univariate feature-target
Spearman correlation is 0.044442 (Skill_1), which remains weak.

The test-lock file hash is unchanged, and the Phase 4 verifier checks saved notebook
outputs without accessing test rows.
