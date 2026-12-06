# Report Numbers

Authoritative numeric source for the report. Copy values from this file, not by hand from notebook outputs. Each row records its split label and source notebook cell.

The current submission intentionally excludes CNN results. Legacy CNN artifacts remain in `artifacts/` for provenance and are not part of these report tables.

The held-out set was accessed in repeated troubleshooting runs while aligning CPU thread settings. Its results are frozen-reference checks, not a fresh one-shot evaluation.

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
| permutation.rbf_permutation_p | 0 | POOL diagnostic and CV OOF | 21 |
| permutation.mlp_50_epoch_cv_rmse | 0.247898694937 | POOL diagnostic and CV OOF | 21 |
| permutation.mlp_permutation_p | 0 | POOL diagnostic and CV OOF | 21 |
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
| oof_comparison[0].model | Training-pool mean | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[0].rmse | 0.247593721733 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[0].mae | 0.209274270833 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[0].r2 | 0 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[1].model | RBF SVR | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[1].rmse | 0.247385429041 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[1].mae | 0.209054623664 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[1].r2 | 0.00168182733413 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[2].model | Linear SVR | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[2].rmse | 0.248448930914 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[2].mae | 0.209349576142 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[2].r2 | -0.00692009708261 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[3].model | MLP seed 0 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[3].rmse | 0.247405819782 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[3].mae | 0.208882121535 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[3].r2 | 0.00151724889564 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[4].model | MLP seed 1 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[4].rmse | 0.247542741897 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[4].mae | 0.209145070375 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[4].r2 | 0.000411759938148 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[5].model | MLP seed 2 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[5].rmse | 0.24773973988 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[5].mae | 0.209309497551 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[5].r2 | -0.0011798457778 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[6].model | MLP seed 3 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[6].rmse | 0.247868617723 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[6].mae | 0.209335920033 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[6].r2 | -0.00222177357279 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[7].model | MLP seed 4 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[7].rmse | 0.247644287537 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[7].mae | 0.209321291193 | CV OOF, five pool folds and five MLP seeds | 15 |
| oof_comparison[7].r2 | -0.000408499597242 | CV OOF, five pool folds and five MLP seeds | 15 |
| bootstrap[0].seed | 0 | CV OOF, five pool folds and five MLP seeds | 15 |
| bootstrap[0].diff | -2.03906109191e-05 | CV OOF, five pool folds and five MLP seeds | 15 |
| bootstrap[0].lo | -0.00038205000536 | CV OOF, five pool folds and five MLP seeds | 15 |
| bootstrap[0].hi | 0.000334738312043 | CV OOF, five pool folds and five MLP seeds | 15 |
| bootstrap[0].excludes_zero | False | CV OOF, five pool folds and five MLP seeds | 15 |
| bootstrap[1].seed | 1 | CV OOF, five pool folds and five MLP seeds | 15 |
| bootstrap[1].diff | -0.000157312725737 | CV OOF, five pool folds and five MLP seeds | 15 |
| bootstrap[1].lo | -0.000479753886191 | CV OOF, five pool folds and five MLP seeds | 15 |
| bootstrap[1].hi | 0.000143139482592 | CV OOF, five pool folds and five MLP seeds | 15 |
| bootstrap[1].excludes_zero | False | CV OOF, five pool folds and five MLP seeds | 15 |
| bootstrap[2].seed | 2 | CV OOF, five pool folds and five MLP seeds | 15 |
| bootstrap[2].diff | -0.000354310708486 | CV OOF, five pool folds and five MLP seeds | 15 |
| bootstrap[2].lo | -0.000705266863671 | CV OOF, five pool folds and five MLP seeds | 15 |
| bootstrap[2].hi | 4.47037677828e-06 | CV OOF, five pool folds and five MLP seeds | 15 |
| bootstrap[2].excludes_zero | False | CV OOF, five pool folds and five MLP seeds | 15 |
| bootstrap[3].seed | 3 | CV OOF, five pool folds and five MLP seeds | 15 |
| bootstrap[3].diff | -0.000483188551337 | CV OOF, five pool folds and five MLP seeds | 15 |
| bootstrap[3].lo | -0.000814587639919 | CV OOF, five pool folds and five MLP seeds | 15 |
| bootstrap[3].hi | -0.000136946662216 | CV OOF, five pool folds and five MLP seeds | 15 |
| bootstrap[3].excludes_zero | True | CV OOF, five pool folds and five MLP seeds | 15 |
| bootstrap[4].seed | 4 | CV OOF, five pool folds and five MLP seeds | 15 |
| bootstrap[4].diff | -0.000258858366218 | CV OOF, five pool folds and five MLP seeds | 15 |
| bootstrap[4].lo | -0.000703580539286 | CV OOF, five pool folds and five MLP seeds | 15 |
| bootstrap[4].hi | 0.000192563276402 | CV OOF, five pool folds and five MLP seeds | 15 |
| bootstrap[4].excludes_zero | False | CV OOF, five pool folds and five MLP seeds | 15 |
| decision.designated_neural_model | MLP | CV OOF, five pool folds and five MLP seeds | 15 |
| decision.decision_was_preregistered_before_final_test | True | CV OOF, five pool folds and five MLP seeds | 15 |
| decision.fingerprint | ac599db668cc | CV OOF, five pool folds and five MLP seeds | 15 |
| decision.cv_mlp_mean_rmse | 0.247634036743 | CV OOF, five pool folds and five MLP seeds | 15 |
| decision.cv_rbf_rmse | 0.247379560799 | CV OOF, five pool folds and five MLP seeds | 15 |
| decision.paired_bootstrap_excludes_zero_count | 1 | CV OOF, five pool folds and five MLP seeds | 15 |
| cv_fold_summary.Training-pool mean.rmse_mean | 0.247615934401 | CV OOF, five pool folds and five MLP seeds | 15 |
| cv_fold_summary.Training-pool mean.mae_mean | 0.209312860243 | CV OOF, five pool folds and five MLP seeds | 15 |
| cv_fold_summary.Training-pool mean.r2_mean | -0.000601952731931 | CV OOF, five pool folds and five MLP seeds | 15 |
| cv_fold_summary.Training-pool mean.rmse_fold_sd | 0.0017069103028 | CV OOF, five pool folds and five MLP seeds | 15 |
| cv_fold_summary.Training-pool mean.mae_fold_sd | 0.00270663635141 | CV OOF, five pool folds and five MLP seeds | 15 |
| cv_fold_summary.Training-pool mean.r2_fold_sd | 0.000517718566744 | CV OOF, five pool folds and five MLP seeds | 15 |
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
| cv_fold_summary.MLP.rmse_mean | 0.247634036743 | CV OOF, five pool folds and five MLP seeds | 15 |
| cv_fold_summary.MLP.mae_mean | 0.209198779848 | CV OOF, five pool folds and five MLP seeds | 15 |
| cv_fold_summary.MLP.r2_mean | -0.000739805683691 | CV OOF, five pool folds and five MLP seeds | 15 |
| cv_fold_summary.MLP.rmse_fold_sd | 0.00195919772769 | CV OOF, five pool folds and five MLP seeds | 15 |
| cv_fold_summary.MLP.mae_fold_sd | 0.00282209314388 | CV OOF, five pool folds and five MLP seeds | 15 |
| cv_fold_summary.MLP.r2_fold_sd | 0.00289339344954 | CV OOF, five pool folds and five MLP seeds | 15 |
| cv_fold_summary.MLP.rmse_seed_sd | 0.000177747188919 | CV OOF, five pool folds and five MLP seeds | 15 |
| cv_fold_summary.MLP.mae_seed_sd | 0.000193152824953 | CV OOF, five pool folds and five MLP seeds | 15 |
| cv_fold_summary.MLP.r2_seed_sd | 0.00143647641152 | CV OOF, five pool folds and five MLP seeds | 15 |

## Notebook 03

### Dataset And Split

| Quantity | Value | Split label | Source cell |
|---|---|---|---:|
| rows | 3000 | full dataset and fixed split; pool=2400, held-out test=600 | 17 |
| pool_rows | 2400 | full dataset and fixed split; pool=2400, held-out test=600 | 17 |
| test_rows | 600 | full dataset and fixed split; pool=2400, held-out test=600 | 17 |
| seed | 42 | full dataset and fixed split; pool=2400, held-out test=600 | 17 |
| fingerprint | ac599db668cc | full dataset and fixed split; pool=2400, held-out test=600 | 17 |

### Selected Models

| Quantity | Value | Split label | Source cell |
|---|---|---|---:|
| RBF_SVR.kernel | rbf | frozen settings; CNN excluded from current submission | 7 |
| RBF_SVR.C | 0.316227766017 | frozen settings; CNN excluded from current submission | 7 |
| RBF_SVR.epsilon | 0.0075 | frozen settings; CNN excluded from current submission | 7 |
| RBF_SVR.gamma | 0.0001 | frozen settings; CNN excluded from current submission | 7 |
| RBF_SVR.cv_rmse_mean | 0.247379560799 | frozen settings; CNN excluded from current submission | 7 |
| RBF_SVR.cv_rmse_sd | 0.00190505940481 | frozen settings; CNN excluded from current submission | 7 |
| Linear_SVR.kernel | linear | frozen settings; CNN excluded from current submission | 7 |
| Linear_SVR.C | 0.1 | frozen settings; CNN excluded from current submission | 7 |
| Linear_SVR.epsilon | 0.1 | frozen settings; CNN excluded from current submission | 7 |
| Linear_SVR.cv_rmse_mean | 0.24843762954 | frozen settings; CNN excluded from current submission | 7 |
| Linear_SVR.cv_rmse_sd | 0.0026494104515 | frozen settings; CNN excluded from current submission | 7 |
| MLP.lr | 0.0001 | frozen settings; CNN excluded from current submission | 7 |
| MLP.weight_decay | 0.0001 | frozen settings; CNN excluded from current submission | 7 |
| MLP.batch_size | 64 | frozen settings; CNN excluded from current submission | 7 |
| MLP.epochs | 458 | frozen settings; CNN excluded from current submission | 7 |
| MLP.hidden[0] | 64 | frozen settings; CNN excluded from current submission | 7 |
| MLP.hidden[1] | 64 | frozen settings; CNN excluded from current submission | 7 |
| MLP.hidden[2] | 32 | frozen settings; CNN excluded from current submission | 7 |
| MLP.dropout | 0.7 | frozen settings; CNN excluded from current submission | 7 |
| CNN_status | excluded from current submission per project scope | frozen settings; CNN excluded from current submission | 7 |

### Final Test Metrics

| Quantity | Value | Split label | Source cell |
|---|---|---|---:|
| Baseline.rmse | 0.248823856289 | TEST, 600 rows; frozen result, repeated during troubleshooting | 17 |
| Baseline.mae | 0.212698333333 | TEST, 600 rows; frozen result, repeated during troubleshooting | 17 |
| Baseline.r2 | -5.78003263974e-05 | TEST, 600 rows; frozen result, repeated during troubleshooting | 17 |
| RBF SVR.rmse | 0.249863236209 | TEST, 600 rows; frozen result, repeated during troubleshooting | 17 |
| RBF SVR.mae | 0.213468671282 | TEST, 600 rows; frozen result, repeated during troubleshooting | 17 |
| RBF SVR.r2 | -0.00843007597698 | TEST, 600 rows; frozen result, repeated during troubleshooting | 17 |
| Linear SVR.rmse | 0.251643801023 | TEST, 600 rows; frozen result, repeated during troubleshooting | 17 |
| Linear SVR.mae | 0.214516152151 | TEST, 600 rows; frozen result, repeated during troubleshooting | 17 |
| Linear SVR.r2 | -0.0228537496145 | TEST, 600 rows; frozen result, repeated during troubleshooting | 17 |
| MLP Mean.rmse | 0.250094738976 | TEST, 600 rows; frozen result, repeated during troubleshooting | 17 |
| MLP Mean.mae | 0.213841178507 | TEST, 600 rows; frozen result, repeated during troubleshooting | 17 |
| MLP Mean.r2 | -0.0102997874868 | TEST, 600 rows; frozen result, repeated during troubleshooting | 17 |

### Final Mlp Seed Metrics

| Quantity | Value | Split label | Source cell |
|---|---|---|---:|
| seed_0.rmse | 0.250231955357 | TEST, 600 rows; frozen result, repeated during troubleshooting | 11 |
| seed_0.mae | 0.213959285055 | TEST, 600 rows; frozen result, repeated during troubleshooting | 11 |
| seed_0.r2 | -0.0114085199784 | TEST, 600 rows; frozen result, repeated during troubleshooting | 11 |
| seed_1.rmse | 0.250056638766 | TEST, 600 rows; frozen result, repeated during troubleshooting | 11 |
| seed_1.mae | 0.213785759755 | TEST, 600 rows; frozen result, repeated during troubleshooting | 11 |
| seed_1.r2 | -0.00999179781503 | TEST, 600 rows; frozen result, repeated during troubleshooting | 11 |
| seed_2.rmse | 0.250164863483 | TEST, 600 rows; frozen result, repeated during troubleshooting | 11 |
| seed_2.mae | 0.213970915989 | TEST, 600 rows; frozen result, repeated during troubleshooting | 11 |
| seed_2.r2 | -0.0108662375445 | TEST, 600 rows; frozen result, repeated during troubleshooting | 11 |
| seed_3.rmse | 0.250107357312 | TEST, 600 rows; frozen result, repeated during troubleshooting | 11 |
| seed_3.mae | 0.213823555819 | TEST, 600 rows; frozen result, repeated during troubleshooting | 11 |
| seed_3.r2 | -0.0104015490664 | TEST, 600 rows; frozen result, repeated during troubleshooting | 11 |
| seed_4.rmse | 0.249912879962 | TEST, 600 rows; frozen result, repeated during troubleshooting | 11 |
| seed_4.mae | 0.213666375919 | TEST, 600 rows; frozen result, repeated during troubleshooting | 11 |
| seed_4.r2 | -0.00883083302965 | TEST, 600 rows; frozen result, repeated during troubleshooting | 11 |

### Final Test Bootstrap

| Quantity | Value | Split label | Source cell |
|---|---|---|---:|
| seed_0.diff | -0.000368719148192 | TEST, paired RBF-SVR minus MLP per seed | 13 |
| seed_0.lo | -0.00118100708424 | TEST, paired RBF-SVR minus MLP per seed | 13 |
| seed_0.hi | 0.000482677173324 | TEST, paired RBF-SVR minus MLP per seed | 13 |
| seed_0.excludes_zero | False | TEST, paired RBF-SVR minus MLP per seed | 13 |
| seed_1.diff | -0.00019340255697 | TEST, paired RBF-SVR minus MLP per seed | 13 |
| seed_1.lo | -0.00104112787755 | TEST, paired RBF-SVR minus MLP per seed | 13 |
| seed_1.hi | 0.000647451436724 | TEST, paired RBF-SVR minus MLP per seed | 13 |
| seed_1.excludes_zero | False | TEST, paired RBF-SVR minus MLP per seed | 13 |
| seed_2.diff | -0.000301627273387 | TEST, paired RBF-SVR minus MLP per seed | 13 |
| seed_2.lo | -0.00123698275035 | TEST, paired RBF-SVR minus MLP per seed | 13 |
| seed_2.hi | 0.000570919311029 | TEST, paired RBF-SVR minus MLP per seed | 13 |
| seed_2.excludes_zero | False | TEST, paired RBF-SVR minus MLP per seed | 13 |
| seed_3.diff | -0.000244121102868 | TEST, paired RBF-SVR minus MLP per seed | 13 |
| seed_3.lo | -0.00126159059093 | TEST, paired RBF-SVR minus MLP per seed | 13 |
| seed_3.hi | 0.000817133855484 | TEST, paired RBF-SVR minus MLP per seed | 13 |
| seed_3.excludes_zero | False | TEST, paired RBF-SVR minus MLP per seed | 13 |
| seed_4.diff | -4.96437531682e-05 | TEST, paired RBF-SVR minus MLP per seed | 13 |
| seed_4.lo | -0.000874669006724 | TEST, paired RBF-SVR minus MLP per seed | 13 |
| seed_4.hi | 0.000770235211312 | TEST, paired RBF-SVR minus MLP per seed | 13 |
| seed_4.excludes_zero | False | TEST, paired RBF-SVR minus MLP per seed | 13 |

### Prediction Summary

| Quantity | Value | Split label | Source cell |
|---|---|---|---:|
| minimum | 0.470161515121 | TEST, RBF SVR residual diagnostics | 15 |
| maximum | 0.539172226514 | TEST, RBF SVR residual diagnostics | 15 |
| sd | 0.0113592706098 | TEST, RBF SVR residual diagnostics | 15 |
