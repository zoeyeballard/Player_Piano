# Pool-Only Phase 2 Signal Diagnostics

## Summary

- [POOL] The target is bounded and the 2400-row pool has mean 0.501125 and median 0.500000.
- [POOL] Risk-category targets are strongly separated: Low 0.050-0.300, Medium 0.310-0.700, High 0.710-0.950.
- [POOL] No univariate feature was overwhelmingly predictive; the largest absolute Spearman correlation was 0.044442 for Skill_1. Bootstrap CIs excluded zero for 4 of 30 method/feature pairs.
- [POOL] Job_Title has 20 levels, eta-squared 0.857520, and one-way ANOVA F=753.898 (p=0.000e+00).
- [CV OOF] RBF-SVR real RMSE=0.247380; the 50 label permutations give p=0.000.
- [CV OOF] MLP real RMSE=0.247756 with 100 epochs; the 10 label permutations give p=0.700.
- [CV OOF] Flexible RF/GB and the exploratory title models are reported below; the Job_Title result is post hoc and never evaluated on the test set.

## Diagnostic Tables

- [POOL] Target quantiles: `target_quantiles.csv`
- [POOL] Target by risk category: `target_by_risk_category.csv`
- [POOL] Univariate correlations and mutual information: `univariate_screen.csv`
- [POOL] Job title means and ANOVA: `job_title_summary.csv`, `job_title_anova.csv`
- [CV OOF] Permutation baselines: `rbf_svr_permutation.png`, `mlp_permutation.png`
- [CV OOF] Flexible-model sanity check: `flexible_cv.csv`
- [CV OOF] Post-hoc title check: `posthoc_job_title_cv.csv`

## All model diagnostics

| model                  |   cv_rmse |      cv_r2 |    rmse_sd | section                 |
|:-----------------------|----------:|-----------:|-----------:|:------------------------|
| RandomForest           |  0.249487 | -0.015765  | 0.00223683 | Flexible CV             |
| GradientBoosting       |  0.249958 | -0.0196488 | 0.0018813  | Flexible CV             |
| RBF_SVR_title          |  0.168567 |  0.536291  | 0.00234411 | Post-hoc with Job_Title |
| RandomForest_title     |  0.106906 |  0.813441  | 0.00301068 | Post-hoc with Job_Title |
| GradientBoosting_title |  0.103216 |  0.826095  | 0.00298954 | Post-hoc with Job_Title |