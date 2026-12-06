# Report Numbers

Authoritative numeric source for the report. Copy values from this file, not by hand from notebook outputs. Each row records its split label and source notebook cell.

The test set was scored in the main run and re-scored in reproductions; it was never used for model selection.

## Notebook 01

### Dataset And Split

| Quantity | Value | Split label | Source cell |
|---|---|---|---:|
| rows | 3000 | full cleaned dataset and fixed train/test split | 21 |
| pool_rows | 2400 | full cleaned dataset and fixed train/test split | 21 |
| test_rows | 600 | full cleaned dataset and fixed train/test split | 21 |
| fingerprint | ac599db668cc | full cleaned dataset and fixed train/test split | 21 |
| seed | 42 | full cleaned dataset and fixed train/test split | 21 |

### Skill Correlations

| Quantity | Value | Split label | Source cell |
|---|---|---|---:|
| mean_abs_pearson | 0.0177497387298 | POOL, diagnostic | 21 |
| mean_abs_spearman | 0.0178179062362 | POOL, diagnostic | 21 |

### Diagnostics

| Quantity | Value | Split label | Source cell |
|---|---|---|---:|
| cleaning[0].raw_rows | 3000 | POOL diagnostic and CV OOF | 21 |
| cleaning[0].clean_rows | 3000 | POOL diagnostic and CV OOF | 21 |
| cleaning[0].removed_rows | 0 | POOL diagnostic and CV OOF | 21 |
| cleaning[0].columns | 18 | POOL diagnostic and CV OOF | 21 |
| risk_summary[0].Risk_Category | Low | POOL diagnostic and CV OOF | 21 |
| risk_summary[0].count | 591 | POOL diagnostic and CV OOF | 21 |
| risk_summary[0].min | 0.05 | POOL diagnostic and CV OOF | 21 |
| risk_summary[0].max | 0.3 | POOL diagnostic and CV OOF | 21 |
| risk_summary[0].mean | 0.175956006768 | POOL diagnostic and CV OOF | 21 |
| risk_summary[0].std | 0.0731128087757 | POOL diagnostic and CV OOF | 21 |
| risk_summary[1].Risk_Category | Medium | POOL diagnostic and CV OOF | 21 |
| risk_summary[1].count | 1217 | POOL diagnostic and CV OOF | 21 |
| risk_summary[1].min | 0.31 | POOL diagnostic and CV OOF | 21 |
| risk_summary[1].max | 0.7 | POOL diagnostic and CV OOF | 21 |
| risk_summary[1].mean | 0.499704190633 | POOL diagnostic and CV OOF | 21 |
| risk_summary[1].std | 0.111082049114 | POOL diagnostic and CV OOF | 21 |
| risk_summary[2].Risk_Category | High | POOL diagnostic and CV OOF | 21 |
| risk_summary[2].count | 592 | POOL diagnostic and CV OOF | 21 |
| risk_summary[2].min | 0.71 | POOL diagnostic and CV OOF | 21 |
| risk_summary[2].max | 0.95 | POOL diagnostic and CV OOF | 21 |
| risk_summary[2].mean | 0.828665540541 | POOL diagnostic and CV OOF | 21 |
| risk_summary[2].std | 0.0708283807608 | POOL diagnostic and CV OOF | 21 |
| target_quantiles[0].quantile | 0 | POOL diagnostic and CV OOF | 21 |
| target_quantiles[0].target | 0.05 | POOL diagnostic and CV OOF | 21 |
| target_quantiles[1].quantile | 0.05 | POOL diagnostic and CV OOF | 21 |
| target_quantiles[1].target | 0.1 | POOL diagnostic and CV OOF | 21 |
| target_quantiles[2].quantile | 0.25 | POOL diagnostic and CV OOF | 21 |
| target_quantiles[2].target | 0.31 | POOL diagnostic and CV OOF | 21 |
| target_quantiles[3].quantile | 0.5 | POOL diagnostic and CV OOF | 21 |
| target_quantiles[3].target | 0.5 | POOL diagnostic and CV OOF | 21 |
| target_quantiles[4].quantile | 0.75 | POOL diagnostic and CV OOF | 21 |
| target_quantiles[4].target | 0.7 | POOL diagnostic and CV OOF | 21 |
| target_quantiles[5].quantile | 0.95 | POOL diagnostic and CV OOF | 21 |
| target_quantiles[5].target | 0.9 | POOL diagnostic and CV OOF | 21 |
| target_quantiles[6].quantile | 1 | POOL diagnostic and CV OOF | 21 |
| target_quantiles[6].target | 0.95 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[0].feature | Average_Salary | POOL diagnostic and CV OOF | 21 |
| univariate_screen[0].pearson | -0.019313607764 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[0].pearson_lo | -0.0587505838582 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[0].pearson_hi | 0.0203035290018 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[0].spearman | -0.0177289443556 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[0].spearman_lo | -0.0576996769987 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[0].spearman_hi | 0.0227981444166 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[0].mutual_information | 0 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[1].feature | Years_Experience | POOL diagnostic and CV OOF | 21 |
| univariate_screen[1].pearson | -0.0235831071147 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[1].pearson_lo | -0.0628786754922 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[1].pearson_hi | 0.0140703677773 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[1].spearman | -0.0248813208209 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[1].spearman_lo | -0.0641417460552 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[1].spearman_hi | 0.0132164558387 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[1].mutual_information | 0 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[2].feature | Education_Level | POOL diagnostic and CV OOF | 21 |
| univariate_screen[2].pearson | -0.0185557100984 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[2].pearson_lo | -0.0584209789664 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[2].pearson_hi | 0.0224739299957 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[2].spearman | -0.0199999714265 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[2].spearman_lo | -0.0604903316559 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[2].spearman_hi | 0.02100535292 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[2].mutual_information | 0.00187981234498 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[3].feature | AI_Exposure_Index | POOL diagnostic and CV OOF | 21 |
| univariate_screen[3].pearson | 0.0122533913305 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[3].pearson_lo | -0.0285335303572 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[3].pearson_hi | 0.0511308051611 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[3].spearman | 0.0108966419535 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[3].spearman_lo | -0.0300582608764 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[3].spearman_hi | 0.0497079909985 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[3].mutual_information | 0.0420101063518 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[4].feature | Tech_Growth_Factor | POOL diagnostic and CV OOF | 21 |
| univariate_screen[4].pearson | 0.0429153606863 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[4].pearson_lo | 0.0013682850222 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[4].pearson_hi | 0.0853654946515 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[4].spearman | 0.0434763552776 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[4].spearman_lo | 0.00157583394248 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[4].spearman_hi | 0.0861466000769 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[4].mutual_information | 0 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[5].feature | Skill_1 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[5].pearson | 0.0450758011547 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[5].pearson_lo | 0.00478401443248 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[5].pearson_hi | 0.0839904584875 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[5].spearman | 0.0444422923939 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[5].spearman_lo | 0.00363915032878 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[5].spearman_hi | 0.0826922187325 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[5].mutual_information | 0 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[6].feature | Skill_2 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[6].pearson | 0.0234790498968 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[6].pearson_lo | -0.0204326740358 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[6].pearson_hi | 0.0666899891159 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[6].spearman | 0.0234161937349 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[6].spearman_lo | -0.0204986240502 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[6].spearman_hi | 0.0665093694313 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[6].mutual_information | 0.0103394740019 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[7].feature | Skill_3 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[7].pearson | -0.0234847688795 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[7].pearson_lo | -0.0629178782602 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[7].pearson_hi | 0.0181991126677 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[7].spearman | -0.0230813480914 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[7].spearman_lo | -0.062753329352 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[7].spearman_hi | 0.0185184874908 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[7].mutual_information | 0.00622097394768 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[8].feature | Skill_4 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[8].pearson | 0.00564031451421 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[8].pearson_lo | -0.0346293575123 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[8].pearson_hi | 0.0470835958198 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[8].spearman | 0.0065262855899 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[8].spearman_lo | -0.0343270299481 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[8].spearman_hi | 0.046999203639 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[8].mutual_information | 0 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[9].feature | Skill_5 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[9].pearson | -0.020792807112 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[9].pearson_lo | -0.0594825646841 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[9].pearson_hi | 0.0171458906978 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[9].spearman | -0.0220963712881 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[9].spearman_lo | -0.0605951140644 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[9].spearman_hi | 0.016149548236 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[9].mutual_information | 0.014067459126 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[10].feature | Skill_6 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[10].pearson | -0.00336039940384 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[10].pearson_lo | -0.0416593506585 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[10].pearson_hi | 0.0359743596147 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[10].spearman | -0.00320096537617 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[10].spearman_lo | -0.0416533362152 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[10].spearman_hi | 0.0362307155145 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[10].mutual_information | 0 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[11].feature | Skill_7 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[11].pearson | 0.00378413525042 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[11].pearson_lo | -0.033668205247 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[11].pearson_hi | 0.0447235987151 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[11].spearman | 0.00424573333033 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[11].spearman_lo | -0.0338484950973 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[11].spearman_hi | 0.046163361398 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[11].mutual_information | 0 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[12].feature | Skill_8 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[12].pearson | -0.0312080847853 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[12].pearson_lo | -0.0726955277171 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[12].pearson_hi | 0.009710226564 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[12].spearman | -0.0317464838642 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[12].spearman_lo | -0.0731012613621 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[12].spearman_hi | 0.00921580520967 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[12].mutual_information | 0.00511631332354 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[13].feature | Skill_9 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[13].pearson | 0.0276368793981 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[13].pearson_lo | -0.0133906660097 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[13].pearson_hi | 0.0677750562214 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[13].spearman | 0.0272163180143 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[13].spearman_lo | -0.0144639540995 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[13].spearman_hi | 0.0675208547354 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[13].mutual_information | 0.00376528200724 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[14].feature | Skill_10 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[14].pearson | 0.00603990428201 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[14].pearson_lo | -0.0336429181341 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[14].pearson_hi | 0.0452118136086 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[14].spearman | 0.00415109307792 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[14].spearman_lo | -0.0354028028277 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[14].spearman_hi | 0.043550601876 | POOL diagnostic and CV OOF | 21 |
| univariate_screen[14].mutual_information | 0 | POOL diagnostic and CV OOF | 21 |
| job_title.levels | 20 | POOL diagnostic and CV OOF | 21 |
| job_title.eta_squared | 0.857519634318 | POOL diagnostic and CV OOF | 21 |
| job_title.anova_f | 753.897681529 | POOL diagnostic and CV OOF | 21 |
| job_title.anova_p | 0 | POOL diagnostic and CV OOF | 21 |
| permutation.rbf_cv_rmse | 0.247379560799 | POOL diagnostic and CV OOF | 21 |
| permutation.rbf_permutation_k | 0 | POOL diagnostic and CV OOF | 21 |
| permutation.rbf_permutation_n | 50 | POOL diagnostic and CV OOF | 21 |
| permutation.rbf_permutation_p | 0.0196078431373 | POOL diagnostic and CV OOF | 21 |
| permutation.mlp_50_epoch_cv_rmse | 0.247898694943 | POOL diagnostic and CV OOF | 21 |
| permutation.mlp_permutation_k | 0 | POOL diagnostic and CV OOF | 21 |
| permutation.mlp_permutation_n | 10 | POOL diagnostic and CV OOF | 21 |
| permutation.mlp_permutation_p | 0.0909090909091 | POOL diagnostic and CV OOF | 21 |
| flexible_cv[0].model | RandomForest | POOL diagnostic and CV OOF | 21 |
| flexible_cv[0].cv_rmse | 0.249486505324 | POOL diagnostic and CV OOF | 21 |
| flexible_cv[0].cv_r2 | -0.0157649975143 | POOL diagnostic and CV OOF | 21 |
| flexible_cv[0].rmse_sd | 0.00223683434789 | POOL diagnostic and CV OOF | 21 |
| flexible_cv[1].model | GradientBoosting | POOL diagnostic and CV OOF | 21 |
| flexible_cv[1].cv_rmse | 0.249958353137 | POOL diagnostic and CV OOF | 21 |
| flexible_cv[1].cv_r2 | -0.0196487914606 | POOL diagnostic and CV OOF | 21 |
| flexible_cv[1].rmse_sd | 0.00188129759955 | POOL diagnostic and CV OOF | 21 |
| title_inclusive_posthoc_cv[0].model | RBF_SVR_with_Job_Title | POOL diagnostic and CV OOF | 21 |
| title_inclusive_posthoc_cv[0].cv_rmse | 0.168567468451 | POOL diagnostic and CV OOF | 21 |
| title_inclusive_posthoc_cv[0].cv_r2 | 0.536290963302 | POOL diagnostic and CV OOF | 21 |
| title_inclusive_posthoc_cv[0].rmse_sd | 0.0023441121906 | POOL diagnostic and CV OOF | 21 |
| title_inclusive_posthoc_cv[1].model | RandomForest_with_Job_Title | POOL diagnostic and CV OOF | 21 |
| title_inclusive_posthoc_cv[1].cv_rmse | 0.106905793426 | POOL diagnostic and CV OOF | 21 |
| title_inclusive_posthoc_cv[1].cv_r2 | 0.813441184948 | POOL diagnostic and CV OOF | 21 |
| title_inclusive_posthoc_cv[1].rmse_sd | 0.00301068444191 | POOL diagnostic and CV OOF | 21 |
| title_inclusive_posthoc_cv[2].model | GradientBoosting_with_Job_Title | POOL diagnostic and CV OOF | 21 |
| title_inclusive_posthoc_cv[2].cv_rmse | 0.103216405311 | POOL diagnostic and CV OOF | 21 |
| title_inclusive_posthoc_cv[2].cv_r2 | 0.826095414282 | POOL diagnostic and CV OOF | 21 |
| title_inclusive_posthoc_cv[2].rmse_sd | 0.00298954053578 | POOL diagnostic and CV OOF | 21 |

## Notebook 02

### Model Settings

| Quantity | Value | Split label | Source cell |
|---|---|---|---:|
| RBF SVR.kernel | rbf | frozen configuration | 15 |
| RBF SVR.C | 0.316227766017 | frozen configuration | 15 |
| RBF SVR.epsilon | 0.0075 | frozen configuration | 15 |
| RBF SVR.gamma | 0.0001 | frozen configuration | 15 |
| Linear SVR.kernel | linear | frozen configuration | 15 |
| Linear SVR.C | 0.1 | frozen configuration | 15 |
| Linear SVR.epsilon | 0.1 | frozen configuration | 15 |
| MLP.lr | 0.0001 | frozen configuration | 15 |
| MLP.weight_decay | 0.0001 | frozen configuration | 15 |
| MLP.batch_size | 64 | frozen configuration | 15 |
| MLP.epochs | 458 | frozen configuration | 15 |
| MLP.hidden[0] | 64 | frozen configuration | 15 |
| MLP.hidden[1] | 64 | frozen configuration | 15 |
| MLP.hidden[2] | 32 | frozen configuration | 15 |
| MLP.dropout | 0.7 | frozen configuration | 15 |

### Cross Validation

| Quantity | Value | Split label | Source cell |
|---|---|---|---:|
| oof_comparison[0].model | Per-fold training-mean baseline | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[0].rmse | 0.247620640907 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[0].mae | 0.209312860243 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[0].r2 | -0.000217458160328 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[1].model | RBF SVR | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[1].rmse | 0.247385429041 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[1].mae | 0.209054623664 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[1].r2 | 0.00168182733413 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[2].model | Linear SVR | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[2].rmse | 0.248448930914 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[2].mae | 0.209349576142 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[2].r2 | -0.00692009708261 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[3].model | MLP seed 0 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[3].rmse | 0.247407296253 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[3].mae | 0.208882904429 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[3].r2 | 0.00150533134859 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[4].model | MLP seed 1 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[4].rmse | 0.247538569973 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[4].mae | 0.209141563387 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[4].r2 | 0.00044545246937 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[5].model | MLP seed 2 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[5].rmse | 0.247739028991 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[5].mae | 0.209309413173 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[5].r2 | -0.00117410002111 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[6].model | MLP seed 3 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[6].rmse | 0.247866392485 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[6].mae | 0.209331087467 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[6].r2 | -0.00220377878633 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[7].model | MLP seed 4 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[7].rmse | 0.24764302114 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[7].mae | 0.20932251171 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[7].r2 | -0.000398267894085 | CV OOF, five pool folds and five MLP seeds | 15 |
| bootstrap[0].seed | 0 | CV OOF, five pool folds and five MLP seeds | 15 |
| bootstrap[0].diff | -2.18670819427e-05 | CV OOF, five pool folds and five MLP seeds | 15 |
| bootstrap[0].lo | -0.000380967042883 | CV OOF, five pool folds and five MLP seeds | 15 |
| bootstrap[0].hi | 0.00033679198716 | CV OOF, five pool folds and five MLP seeds | 15 |
| bootstrap[0].excludes_zero | False | CV OOF, five pool folds and five MLP seeds | 15 |
| bootstrap[1].seed | 1 | CV OOF, five pool folds and five MLP seeds | 15 |
| bootstrap[1].diff | -0.000153140801985 | CV OOF, five pool folds and five MLP seeds | 15 |
| bootstrap[1].lo | -0.000476411353027 | CV OOF, five pool folds and five MLP seeds | 15 |
| bootstrap[1].hi | 0.000147447619103 | CV OOF, five pool folds and five MLP seeds | 15 |
| bootstrap[1].excludes_zero | False | CV OOF, five pool folds and five MLP seeds | 15 |
| bootstrap[2].seed | 2 | CV OOF, five pool folds and five MLP seeds | 15 |
| bootstrap[2].diff | -0.00035359982007 | CV OOF, five pool folds and five MLP seeds | 15 |
| bootstrap[2].lo | -0.000704982731235 | CV OOF, five pool folds and five MLP seeds | 15 |
| bootstrap[2].hi | 5.75185998049e-06 | CV OOF, five pool folds and five MLP seeds | 15 |
| bootstrap[2].excludes_zero | False | CV OOF, five pool folds and five MLP seeds | 15 |
| bootstrap[3].seed | 3 | CV OOF, five pool folds and five MLP seeds | 15 |
| bootstrap[3].diff | -0.000480963313877 | CV OOF, five pool folds and five MLP seeds | 15 |
| bootstrap[3].lo | -0.000808951521573 | CV OOF, five pool folds and five MLP seeds | 15 |
| bootstrap[3].hi | -0.000136155297428 | CV OOF, five pool folds and five MLP seeds | 15 |
| bootstrap[3].excludes_zero | True | CV OOF, five pool folds and five MLP seeds | 15 |
| bootstrap[4].seed | 4 | CV OOF, five pool folds and five MLP seeds | 15 |
| bootstrap[4].diff | -0.000257591968882 | CV OOF, five pool folds and five MLP seeds | 15 |
| bootstrap[4].lo | -0.000705380252626 | CV OOF, five pool folds and five MLP seeds | 15 |
| bootstrap[4].hi | 0.000195367615447 | CV OOF, five pool folds and five MLP seeds | 15 |
| bootstrap[4].excludes_zero | False | CV OOF, five pool folds and five MLP seeds | 15 |
| mlp_selection.selection_basis | pool-only CV sweep results | CV OOF, five pool folds and five MLP seeds | 15 |
| mlp_selection.selected_config.lr | 0.0001 | CV OOF, five pool folds and five MLP seeds | 15 |
| mlp_selection.selected_config.weight_decay | 0.0001 | CV OOF, five pool folds and five MLP seeds | 15 |
| mlp_selection.selected_config.batch_size | 64 | CV OOF, five pool folds and five MLP seeds | 15 |
| mlp_selection.selected_config.epochs | 458 | CV OOF, five pool folds and five MLP seeds | 15 |
| mlp_selection.selected_config.hidden[0] | 64 | CV OOF, five pool folds and five MLP seeds | 15 |
| mlp_selection.selected_config.hidden[1] | 64 | CV OOF, five pool folds and five MLP seeds | 15 |
| mlp_selection.selected_config.hidden[2] | 32 | CV OOF, five pool folds and five MLP seeds | 15 |
| mlp_selection.selected_config.dropout | 0.7 | CV OOF, five pool folds and five MLP seeds | 15 |
| mlp_selection.mean_fold_cv_rmse | 0.247632647591 | CV OOF, five pool folds and five MLP seeds | 15 |
| mlp_selection.seed_rmse_sd | 0.000177032093111 | CV OOF, five pool folds and five MLP seeds | 15 |
| cv_fold_summary.Per-fold training-mean baseline.rmse_mean | 0.247615934401 | CV OOF, five pool folds and five MLP seeds | 15 |
| cv_fold_summary.Per-fold training-mean baseline.mae_mean | 0.209312860243 | CV OOF, five pool folds and five MLP seeds | 15 |
| cv_fold_summary.Per-fold training-mean baseline.r2_mean | -0.000601952731931 | CV OOF, five pool folds and five MLP seeds | 15 |
| cv_fold_summary.Per-fold training-mean baseline.rmse_fold_sd | 0.0017069103028 | CV OOF, five pool folds and five MLP seeds | 15 |
| cv_fold_summary.Per-fold training-mean baseline.mae_fold_sd | 0.00270663635141 | CV OOF, five pool folds and five MLP seeds | 15 |
| cv_fold_summary.Per-fold training-mean baseline.r2_fold_sd | 0.000517718566744 | CV OOF, five pool folds and five MLP seeds | 15 |
| cv_fold_summary.RBF SVR.rmse_mean | 0.247379560799 | CV OOF, five pool folds and five MLP seeds | 15 |
| cv_fold_summary.RBF SVR.mae_mean | 0.209054623664 | CV OOF, five pool folds and five MLP seeds | 15 |
| cv_fold_summary.RBF SVR.r2_mean | 0.00131474154438 | CV OOF, five pool folds and five MLP seeds | 15 |
| cv_fold_summary.RBF SVR.rmse_fold_sd | 0.00190505940481 | CV OOF, five pool folds and five MLP seeds | 15 |
| cv_fold_summary.RBF SVR.mae_fold_sd | 0.00273582957524 | CV OOF, five pool folds and five MLP seeds | 15 |
| cv_fold_summary.RBF SVR.r2_fold_sd | 0.00240686520224 | CV OOF, five pool folds and five MLP seeds | 15 |
| cv_fold_summary.Linear SVR.rmse_mean | 0.24843762954 | CV OOF, five pool folds and five MLP seeds | 15 |
| cv_fold_summary.Linear SVR.mae_mean | 0.209349576142 | CV OOF, five pool folds and five MLP seeds | 15 |
| cv_fold_summary.Linear SVR.r2_mean | -0.00723879241628 | CV OOF, five pool folds and five MLP seeds | 15 |
| cv_fold_summary.Linear SVR.rmse_fold_sd | 0.0026494104515 | CV OOF, five pool folds and five MLP seeds | 15 |
| cv_fold_summary.Linear SVR.mae_fold_sd | 0.00283181515726 | CV OOF, five pool folds and five MLP seeds | 15 |
| cv_fold_summary.Linear SVR.r2_fold_sd | 0.00988365698475 | CV OOF, five pool folds and five MLP seeds | 15 |
| cv_fold_summary.MLP.rmse_mean | 0.247632647591 | CV OOF, five pool folds and five MLP seeds | 15 |
| cv_fold_summary.MLP.mae_mean | 0.209197495746 | CV OOF, five pool folds and five MLP seeds | 15 |
| cv_fold_summary.MLP.r2_mean | -0.000728524317087 | CV OOF, five pool folds and five MLP seeds | 15 |
| cv_fold_summary.MLP.rmse_fold_sd | 0.00196068120559 | CV OOF, five pool folds and five MLP seeds | 15 |
| cv_fold_summary.MLP.mae_fold_sd | 0.00282222980003 | CV OOF, five pool folds and five MLP seeds | 15 |
| cv_fold_summary.MLP.r2_fold_sd | 0.00290658610994 | CV OOF, five pool folds and five MLP seeds | 15 |
| cv_fold_summary.MLP.rmse_seed_sd | 0.000177032093111 | CV OOF, five pool folds and five MLP seeds | 15 |
| cv_fold_summary.MLP.mae_seed_sd | 0.00019241710422 | CV OOF, five pool folds and five MLP seeds | 15 |
| cv_fold_summary.MLP.r2_seed_sd | 0.00143072242833 | CV OOF, five pool folds and five MLP seeds | 15 |

## Notebook 03

### Final Evaluation

| Quantity | Value | Split label | Source cell |
|---|---|---|---:|
| dataset.rows | 3000 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| dataset.pool_rows | 2400 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| dataset.test_rows | 600 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| dataset.fingerprint | ac599db668cc | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| dataset.split_label | [TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection] | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| final_test_metrics[0].model | Training-pool mean | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| final_test_metrics[0].rmse | 0.248823856807 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| final_test_metrics[0].mae | 0.212698332686 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| final_test_metrics[0].r2 | -5.7801623276e-05 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| final_test_metrics[1].model | RBF SVR | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| final_test_metrics[1].rmse | 0.249863236568 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| final_test_metrics[1].mae | 0.213468670991 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| final_test_metrics[1].r2 | -0.00843007597383 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| final_test_metrics[2].model | Linear SVR | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| final_test_metrics[2].rmse | 0.25164380136 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| final_test_metrics[2].mae | 0.214516151772 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| final_test_metrics[2].r2 | -0.0228537494085 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| final_test_metrics[3].model | MLP mean | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| final_test_metrics[3].rmse | 0.250094739253 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| final_test_metrics[3].mae | 0.213841178158 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| final_test_metrics[3].r2 | -0.0102997868194 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| mlp_seed_metrics[0].seed | 0 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| mlp_seed_metrics[0].rmse | 0.250231955556 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| mlp_seed_metrics[0].mae | 0.213959284791 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| mlp_seed_metrics[0].r2 | -0.0114085186783 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| mlp_seed_metrics[1].seed | 1 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| mlp_seed_metrics[1].rmse | 0.250056639102 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| mlp_seed_metrics[1].mae | 0.213785759329 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| mlp_seed_metrics[1].r2 | -0.00999179762852 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| mlp_seed_metrics[2].seed | 2 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| mlp_seed_metrics[2].rmse | 0.250164864018 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| mlp_seed_metrics[2].mae | 0.213970915793 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| mlp_seed_metrics[2].r2 | -0.0108662389716 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| mlp_seed_metrics[3].seed | 3 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| mlp_seed_metrics[3].rmse | 0.250107357453 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| mlp_seed_metrics[3].mae | 0.213823555379 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| mlp_seed_metrics[3].r2 | -0.0104015473041 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| mlp_seed_metrics[4].seed | 4 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| mlp_seed_metrics[4].rmse | 0.249912880134 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| mlp_seed_metrics[4].mae | 0.213666375497 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| mlp_seed_metrics[4].r2 | -0.00883083151445 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| bootstrap[0].comparison | RBF SVR minus MLP seed 0 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| bootstrap[0].seed | 0 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| bootstrap[0].diff | -0.000368718988289 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| bootstrap[0].lo | -0.00118100695086 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| bootstrap[0].hi | 0.000482677164657 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| bootstrap[0].excludes_zero | False | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| bootstrap[1].comparison | RBF SVR minus MLP seed 1 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| bootstrap[1].seed | 1 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| bootstrap[1].diff | -0.000193402534551 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| bootstrap[1].lo | -0.00109298145354 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| bootstrap[1].hi | 0.0006857750309 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| bootstrap[1].excludes_zero | False | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| bootstrap[2].comparison | RBF SVR minus MLP seed 2 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| bootstrap[2].seed | 2 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| bootstrap[2].diff | -0.00030162745079 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| bootstrap[2].lo | -0.00117855355799 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| bootstrap[2].hi | 0.00059049648413 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| bootstrap[2].excludes_zero | False | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| bootstrap[3].comparison | RBF SVR minus MLP seed 3 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| bootstrap[3].seed | 3 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| bootstrap[3].diff | -0.000244120885501 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| bootstrap[3].lo | -0.00124497126053 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| bootstrap[3].hi | 0.000758324584128 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| bootstrap[3].excludes_zero | False | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| bootstrap[4].comparison | RBF SVR minus MLP seed 4 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| bootstrap[4].seed | 4 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| bootstrap[4].diff | -4.96435659539e-05 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| bootstrap[4].lo | -0.000836392894926 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| bootstrap[4].hi | 0.000785826848501 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| bootstrap[4].excludes_zero | False | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| prediction_summary.minimum | 0.470161515121 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| prediction_summary.maximum | 0.539172226514 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| prediction_summary.sd | 0.0113592706098 | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |
| conclusion | Across 600 held-out rows, any model RMSE below the training-mean baseline: False; any model R-squared positive: False. SVR-versus-MLP paired intervals exclude zero for 0 of 5 seeds. The frozen models show no predictive skill beyond the training mean. | TEST, 600 rows; scored in main run and re-scored in reproductions, never used for selection | 17 |

### Selected Models

| Quantity | Value | Split label | Source cell |
|---|---|---|---:|
| manifest_commit | acc4d3d44b8304522fe406e7f6d2d542337ca0c3 | frozen settings | 17 |
| split_fingerprint | ac599db668cc | frozen settings | 17 |
| rbf_svr.kernel | rbf | frozen settings | 17 |
| rbf_svr.C | 0.316227766017 | frozen settings | 17 |
| rbf_svr.epsilon | 0.0075 | frozen settings | 17 |
| rbf_svr.gamma | 0.0001 | frozen settings | 17 |
| linear_svr.kernel | linear | frozen settings | 17 |
| linear_svr.C | 0.1 | frozen settings | 17 |
| linear_svr.epsilon | 0.1 | frozen settings | 17 |
| mlp.lr | 0.0001 | frozen settings | 17 |
| mlp.weight_decay | 0.0001 | frozen settings | 17 |
| mlp.batch_size | 64 | frozen settings | 17 |
| mlp.epochs | 458 | frozen settings | 17 |
| mlp.hidden[0] | 64 | frozen settings | 17 |
| mlp.hidden[1] | 64 | frozen settings | 17 |
| mlp.hidden[2] | 32 | frozen settings | 17 |
| mlp.dropout | 0.7 | frozen settings | 17 |
