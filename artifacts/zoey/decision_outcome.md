# Preregistered neural-model decision

**Path A: MLP is designated.**

Decision rule commit: `ddee15e6b35843b34e8b71502679112e5f0a04e5`.
Decision clause: Statistical tie (|d| <= s after applying the mixed-result clause) and weak clustered-order evidence (clustered CNN is not better than shuffled CNN by more than s, or mean absolute skill correlation is below 0.1).

## Rule quantities

- `d = mean MLP CV RMSE - mean CNN CV RMSE = -0.00000720`.
- `s = max(seed SDs) = 0.00017703`.
- MLP seed-to-seed CV RMSE mean/SD: 0.24763265 / 0.00017703.
- CNN seed-to-seed CV RMSE mean/SD: 0.24763984 / 0.00007860.
- `k=0`; `k'=0` from per-seed paired 95% bootstrap CIs.
- Clustered CNN RMSE: 0.24763984; shuffled CNN RMSE: 0.24757347; clustered-order advantage: -0.00006637; threshold `s=0.00017703`.
- Mean absolute skill correlation: Pearson 0.02036160; Spearman 0.02042094; cutoff 0.1.

## What this means

- The preregistered rule selects Path A for the neural-model designation.
- Mean CV RMSEs are closely spaced; these results are descriptive CV evidence.
- Neither neural method meaningfully beats RBF SVR by paired bootstrap: no per-seed CI excludes zero in neural-model favor.
- The data are simulated; no test-set rows were read.

## Reproducibility and budget

- Five seeds per clustered CNN and MLP; five CNN shuffle orders (one training seed each).
- Mean fit time: CNN 0.40s; MLP 11.42s.
- This phase took 5.29 minutes.

## Stand-ins

- Stand-ins: Daniel=False; Hussain=True.

No override has been applied.
