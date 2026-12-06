# Notebook Verification

Offline verification of the currently executed submission notebooks. This script reads saved notebook outputs and repository references; it does not execute notebooks or read test rows.

- Split fingerprint: `ac599db668cc`
- Dataset/pool/test rows: 3000 / 2400 / 600
- `TEST_USED.lock` SHA-256: `B0EB34EEE50E9DF5E7C49E60A327ECBF47D8FDADFD006C754BA7040835131955`
- Model scope: SVR and MLP; shuffled feature-order controls are absent.

## Notebook runtimes

| Notebook | Seconds |
|---|---:|
| 01_data_splits_and_signal_diagnostics.ipynb | 120.31 |
| 02_models_and_cv_tuning.ipynb | 248.42 |
| 03_final_evaluation.ipynb | 76.52 |

## Verification results

| Check | Result | Evidence |
|---|---|---|
| 01_data_splits_and_signal_diagnostics.ipynb: execution errors | **PASS** | 0 == 0 |
| 01_data_splits_and_signal_diagnostics.ipynb: missing execution counts | **PASS** | 0 == 0 |
| 01_data_splits_and_signal_diagnostics.ipynb: removed-model and obsolete controls absent | **PASS** | False == False |
| 01_data_splits_and_signal_diagnostics.ipynb: no piano package import | **PASS** | False == False |
| 01_data_splits_and_signal_diagnostics.ipynb: no artifact reads | **PASS** | False == False |
| 02_models_and_cv_tuning.ipynb: execution errors | **PASS** | 0 == 0 |
| 02_models_and_cv_tuning.ipynb: missing execution counts | **PASS** | 0 == 0 |
| 02_models_and_cv_tuning.ipynb: removed-model and obsolete controls absent | **PASS** | False == False |
| 02_models_and_cv_tuning.ipynb: no piano package import | **PASS** | False == False |
| 02_models_and_cv_tuning.ipynb: no artifact reads | **PASS** | False == False |
| 03_final_evaluation.ipynb: execution errors | **PASS** | 0 == 0 |
| 03_final_evaluation.ipynb: missing execution counts | **PASS** | 0 == 0 |
| 03_final_evaluation.ipynb: removed-model and obsolete controls absent | **PASS** | False == False |
| 03_final_evaluation.ipynb: no piano package import | **PASS** | False == False |
| 03_final_evaluation.ipynb: no artifact reads | **PASS** | False == False |
| Notebook 01 skill-correlation diagnostic is computed | **PASS** | True == True |
| Notebook 01 permutation p uses plus-one correction | **PASS** | True == True |
| Notebook 02 displays the recorded SVR and MLP sweeps | **PASS** | True == True |
| CV RMSE dot plot starts at zero and uses integer seed ticks | **PASS** | True == True |
| Test RMSE dot plot starts at zero and uses integer seed ticks | **PASS** | True == True |
| Total rows | **PASS** | 3000 == 3000 |
| Pool rows | **PASS** | 2400 == 2400 |
| Test rows | **PASS** | 600 == 600 |
| Split fingerprint vs splits.json | **PASS** | ac599db668cc == ac599db668cc |
| Notebook 01: pool rows | **PASS** | 2400 vs 2400; tolerance 0 |
| Notebook 01: split fingerprint | **PASS** | ac599db668cc == ac599db668cc |
| RBF SVR selected hyperparameters | **PASS** | {'kernel': 'rbf', 'C': 0.31622776601683794, 'epsilon': 0.0075, 'gamma': 0.0001} == {'kernel': 'rbf', 'C': 0.31622776601683794, 'epsilon': 0.0075, 'gamma': 0.0001} |
| Linear SVR selected hyperparameters | **PASS** | {'kernel': 'linear', 'C': 0.1, 'epsilon': 0.1} == {'kernel': 'linear', 'C': 0.1, 'epsilon': 0.1} |
| MLP selected hyperparameters | **PASS** | {'lr': 0.0001, 'weight_decay': 0.0001, 'batch_size': 64, 'epochs': 458, 'hidden': [64, 64, 32], 'dropout': 0.7} vs {'lr': 9.999999999999999e-05, 'weight_decay': 0.0001, 'batch_size': 64, 'epochs': 458, 'hidden': [64, 64, 32], 'dropout': 0.7}; tolerance 1e-12 |
| Notebook 03 RBF SVR settings | **PASS** | {'kernel': 'rbf', 'C': 0.31622776601683794, 'epsilon': 0.0075, 'gamma': 0.0001} == {'kernel': 'rbf', 'C': 0.31622776601683794, 'epsilon': 0.0075, 'gamma': 0.0001} |
| Notebook 03 linear SVR settings | **PASS** | {'kernel': 'linear', 'C': 0.1, 'epsilon': 0.1} == {'kernel': 'linear', 'C': 0.1, 'epsilon': 0.1} |
| Notebook 03 MLP settings | **PASS** | {'lr': 0.0001, 'weight_decay': 0.0001, 'batch_size': 64, 'epochs': 458, 'hidden': [64, 64, 32], 'dropout': 0.7} vs {'lr': 9.999999999999999e-05, 'weight_decay': 0.0001, 'batch_size': 64, 'epochs': 458, 'hidden': [64, 64, 32], 'dropout': 0.7}; tolerance 1e-12 |
| MLP seed list vs manifest | **PASS** | [0, 1, 2, 3, 4] == [0, 1, 2, 3, 4] |
| Notebook 02 vs neural_comparison.csv: RBF SVR CV RMSE | **PASS** | 0.247380 vs 0.24737956079855955; tolerance 1e-06 |
| Notebook 02 reference value: RBF SVR CV RMSE | **PASS** | 0.247380 vs 0.24737956079855955; tolerance 1e-06 |
| Notebook 02 emitted CV result: RBF SVR CV RMSE | **PASS** | PASS == PASS |
| Notebook 02 vs neural_comparison.csv: MLP CV RMSE | **PASS** | 0.247633 vs 0.24763264759124315; tolerance 1e-06 |
| Notebook 02 reference value: MLP CV RMSE | **PASS** | 0.247633 vs 0.24763264759124315; tolerance 1e-06 |
| Notebook 02 emitted CV result: MLP CV RMSE | **PASS** | PASS == PASS |
| Notebook 02 vs neural_comparison.csv: MLP seed SD | **PASS** | 0.000177 vs 0.00017703209311098573; tolerance 1e-06 |
| Notebook 02 reference value: MLP seed SD | **PASS** | 0.000177 vs 0.00017703209311098573; tolerance 1e-06 |
| Notebook 02 emitted CV result: MLP seed SD | **PASS** | PASS == PASS |
| Notebook 02 uses a plain MLP-selection section | **PASS** | True == True |
| Notebook 02 selection is based on pool-only CV | **PASS** | True == True |
| Notebook 02 obsolete designation and preregistration fields absent | **PASS** | False == False |
| Notebook 02 decision-rule section removed | **PASS** | False == False |
| Notebook 02 OOF table uses the per-fold training-mean baseline | **PASS** | True == True |
| Notebook 03 feature order is training-pool-derived | **PASS** | True == True |
| Notebook 03 test-use disclosure is accurate | **PASS** | True == True |
| OOF bootstrap seed 0: signed difference | **PASS** | 2.2e-05 vs 2.186708194273912e-05; tolerance 0.0001 |
| OOF bootstrap seed 0: lower bound | **PASS** | -0.000337 vs -0.0003367919871595411; tolerance 0.0001 |
| OOF bootstrap seed 0: upper bound | **PASS** | 0.000381 vs 0.0003809670428827934; tolerance 0.0001 |
| OOF bootstrap seed 1: signed difference | **PASS** | 0.000153 vs 0.00015314080198519653; tolerance 0.0001 |
| OOF bootstrap seed 1: lower bound | **PASS** | -0.000147 vs -0.00014744761910260792; tolerance 0.0001 |
| OOF bootstrap seed 1: upper bound | **PASS** | 0.000476 vs 0.0004764113530265629; tolerance 0.0001 |
| OOF bootstrap seed 2: signed difference | **PASS** | 0.000354 vs 0.00035359982006974433; tolerance 0.0001 |
| OOF bootstrap seed 2: lower bound | **PASS** | -6e-06 vs -5.751859980487883e-06; tolerance 0.0001 |
| OOF bootstrap seed 2: upper bound | **PASS** | 0.000705 vs 0.000704982731234572; tolerance 0.0001 |
| OOF bootstrap seed 3: signed difference | **PASS** | 0.000481 vs 0.0004809633138771474; tolerance 0.0001 |
| OOF bootstrap seed 3: lower bound | **PASS** | 0.000136 vs 0.0001361552974276134; tolerance 0.0001 |
| OOF bootstrap seed 3: upper bound | **PASS** | 0.000809 vs 0.0008089515215731223; tolerance 0.0001 |
| OOF bootstrap seed 4: signed difference | **PASS** | 0.000258 vs 0.0002575919688820316; tolerance 0.0001 |
| OOF bootstrap seed 4: lower bound | **PASS** | -0.000195 vs -0.0001953676154466004; tolerance 0.0001 |
| OOF bootstrap seed 4: upper bound | **PASS** | 0.000705 vs 0.0007053802526257805; tolerance 0.0001 |
| Final test Training-pool mean rmse | **PASS** | 0.248824 vs 0.24882385628860698; tolerance 1e-06 |
| Final test embedded reference Training-pool mean rmse | **PASS** | 0.248824 vs 0.24882385628860698; tolerance 1e-06 |
| Final test emitted result Training-pool mean rmse | **PASS** | PASS == PASS |
| Final test Training-pool mean mae | **PASS** | 0.212698 vs 0.21269833333333332; tolerance 1e-06 |
| Final test embedded reference Training-pool mean mae | **PASS** | 0.212698 vs 0.21269833333333332; tolerance 1e-06 |
| Final test emitted result Training-pool mean mae | **PASS** | PASS == PASS |
| Final test Training-pool mean r2 | **PASS** | -0.000058 vs -5.780032639735033e-05; tolerance 1e-06 |
| Final test embedded reference Training-pool mean r2 | **PASS** | -0.000058 vs -5.780032639735033e-05; tolerance 1e-06 |
| Final test emitted result Training-pool mean r2 | **PASS** | PASS == PASS |
| Final test RBF SVR rmse | **PASS** | 0.249863 vs 0.24986323620918824; tolerance 1e-06 |
| Final test embedded reference RBF SVR rmse | **PASS** | 0.249863 vs 0.24986323620918824; tolerance 1e-06 |
| Final test emitted result RBF SVR rmse | **PASS** | PASS == PASS |
| Final test RBF SVR mae | **PASS** | 0.213469 vs 0.21346867128214678; tolerance 1e-06 |
| Final test embedded reference RBF SVR mae | **PASS** | 0.213469 vs 0.21346867128214678; tolerance 1e-06 |
| Final test emitted result RBF SVR mae | **PASS** | PASS == PASS |
| Final test RBF SVR r2 | **PASS** | -0.008430 vs -0.008430075976982643; tolerance 1e-06 |
| Final test embedded reference RBF SVR r2 | **PASS** | -0.008430 vs -0.008430075976982643; tolerance 1e-06 |
| Final test emitted result RBF SVR r2 | **PASS** | PASS == PASS |
| Final test Linear SVR rmse | **PASS** | 0.251644 vs 0.25164380102340544; tolerance 1e-06 |
| Final test embedded reference Linear SVR rmse | **PASS** | 0.251644 vs 0.25164380102340544; tolerance 1e-06 |
| Final test emitted result Linear SVR rmse | **PASS** | PASS == PASS |
| Final test Linear SVR mae | **PASS** | 0.214516 vs 0.21451615215080655; tolerance 1e-06 |
| Final test embedded reference Linear SVR mae | **PASS** | 0.214516 vs 0.21451615215080655; tolerance 1e-06 |
| Final test emitted result Linear SVR mae | **PASS** | PASS == PASS |
| Final test Linear SVR r2 | **PASS** | -0.022854 vs -0.022853749614492047; tolerance 1e-06 |
| Final test embedded reference Linear SVR r2 | **PASS** | -0.022854 vs -0.022853749614492047; tolerance 1e-06 |
| Final test emitted result Linear SVR r2 | **PASS** | PASS == PASS |
| Final test MLP mean rmse | **PASS** | 0.250095 vs 0.2500947389761051; tolerance 1e-06 |
| Final test embedded reference MLP mean rmse | **PASS** | 0.250095 vs 0.2500947389761051; tolerance 1e-06 |
| Final test emitted result MLP mean rmse | **PASS** | PASS == PASS |
| Final test MLP mean mae | **PASS** | 0.213841 vs 0.21384117850740753; tolerance 1e-06 |
| Final test embedded reference MLP mean mae | **PASS** | 0.213841 vs 0.21384117850740753; tolerance 1e-06 |
| Final test emitted result MLP mean mae | **PASS** | PASS == PASS |
| Final test MLP mean r2 | **PASS** | -0.010300 vs -0.010299787486800493; tolerance 1e-06 |
| Final test embedded reference MLP mean r2 | **PASS** | -0.010300 vs -0.010299787486800493; tolerance 1e-06 |
| Final test emitted result MLP mean r2 | **PASS** | PASS == PASS |
| Final MLP seed 0 rmse | **PASS** | 0.250232 vs 0.25023195535738024; tolerance 1e-06 |
| Final MLP seed 0 mae | **PASS** | 0.213959 vs 0.21395928505460424; tolerance 1e-06 |
| Final MLP seed 0 r2 | **PASS** | -0.011409 vs -0.011408519978410858; tolerance 1e-06 |
| Final MLP seed 1 rmse | **PASS** | 0.250057 vs 0.250056638766158; tolerance 1e-06 |
| Final MLP seed 1 mae | **PASS** | 0.213786 vs 0.21378575975497563; tolerance 1e-06 |
| Final MLP seed 1 r2 | **PASS** | -0.009992 vs -0.009991797815025016; tolerance 1e-06 |
| Final MLP seed 2 rmse | **PASS** | 0.250165 vs 0.250164863482575; tolerance 1e-06 |
| Final MLP seed 2 mae | **PASS** | 0.213971 vs 0.21397091598908105; tolerance 1e-06 |
| Final MLP seed 2 r2 | **PASS** | -0.010866 vs -0.010866237544525648; tolerance 1e-06 |
| Final MLP seed 3 rmse | **PASS** | 0.250107 vs 0.25010735731205574; tolerance 1e-06 |
| Final MLP seed 3 mae | **PASS** | 0.213824 vs 0.21382355581919352; tolerance 1e-06 |
| Final MLP seed 3 r2 | **PASS** | -0.010402 vs -0.010401549066394455; tolerance 1e-06 |
| Final MLP seed 4 rmse | **PASS** | 0.249913 vs 0.2499128799623564; tolerance 1e-06 |
| Final MLP seed 4 mae | **PASS** | 0.213666 vs 0.2136663759191831; tolerance 1e-06 |
| Final MLP seed 4 r2 | **PASS** | -0.008831 vs -0.00883083302964649; tolerance 1e-06 |
| Final bootstrap seed 0 diff | **PASS** | -0.000369 vs -0.0003687191481920038; tolerance 0.0001 |
| Final bootstrap seed 0 lo | **PASS** | -0.001181 vs -0.001181007084244351; tolerance 0.0001 |
| Final bootstrap seed 0 hi | **PASS** | 0.000483 vs 0.0004826771733239745; tolerance 0.0001 |
| Final bootstrap seed 0 excludes zero | **PASS** | False == False |
| Final bootstrap seed 1 diff | **PASS** | -0.000193 vs -0.00019340255696978503; tolerance 0.0001 |
| Final bootstrap seed 1 lo | **PASS** | -0.001093 vs -0.0010411278775484423; tolerance 0.0001 |
| Final bootstrap seed 1 hi | **PASS** | 0.000686 vs 0.0006474514367243089; tolerance 0.0001 |
| Final bootstrap seed 1 excludes zero | **PASS** | False == False |
| Final bootstrap seed 2 diff | **PASS** | -0.000302 vs -0.00030162727338675643; tolerance 0.0001 |
| Final bootstrap seed 2 lo | **PASS** | -0.001179 vs -0.0012369827503522265; tolerance 0.0001 |
| Final bootstrap seed 2 hi | **PASS** | 0.000590 vs 0.0005709193110286698; tolerance 0.0001 |
| Final bootstrap seed 2 excludes zero | **PASS** | False == False |
| Final bootstrap seed 3 diff | **PASS** | -0.000244 vs -0.0002441211028675061; tolerance 0.0001 |
| Final bootstrap seed 3 lo | **PASS** | -0.001245 vs -0.001261590590929114; tolerance 0.0001 |
| Final bootstrap seed 3 hi | **PASS** | 0.000758 vs 0.0008171338554840593; tolerance 0.0001 |
| Final bootstrap seed 3 excludes zero | **PASS** | False == False |
| Final bootstrap seed 4 diff | **PASS** | -0.000050 vs -4.9643753168154836e-05; tolerance 0.0001 |
| Final bootstrap seed 4 lo | **PASS** | -0.000836 vs -0.0008746690067236364; tolerance 0.0001 |
| Final bootstrap seed 4 hi | **PASS** | 0.000786 vs 0.0007702352113119392; tolerance 0.0001 |
| Final bootstrap seed 4 excludes zero | **PASS** | False == False |
| TEST_USED.lock hash vs Phase 0 | **PASS** | B0EB34EEE50E9DF5E7C49E60A327ECBF47D8FDADFD006C754BA7040835131955 == B0EB34EEE50E9DF5E7C49E60A327ECBF47D8FDADFD006C754BA7040835131955 |
| No test-row extraction in notebooks 01/02 | **PASS** | [] == [] |
| Markdown numeric literals have computed support | **PASS** | {} == {} |
| Structured report-number sections | **PASS** | {'notebook_03', 'notebook_02', 'notebook_01'} == {'notebook_03', 'notebook_02', 'notebook_01'} |
| Notebook 01 report schema | **PASS** | {'skill_correlations', 'diagnostics', 'dataset_and_split'} == {'skill_correlations', 'diagnostics', 'dataset_and_split'} |
| Notebook 02 report schema | **PASS** | {'cross_validation', 'model_settings'} == {'cross_validation', 'model_settings'} |
| Notebook 03 report schema | **PASS** | {'final_evaluation', 'selected_models'} == {'final_evaluation', 'selected_models'} |
| Every report number has split and source metadata | **PASS** | [] == [] |
| notebook_01: notebook source persists report numbers | **PASS** | True == True |
| notebook_02: notebook source persists report numbers | **PASS** | True == True |
| notebook_03: notebook source persists report numbers | **PASS** | True == True |
| Report numbers CV reference: cv_fold_summary.Per-fold training-mean baseline.rmse_mean | **PASS** | 0.24761593440075697 vs 0.24761593426561018; tolerance 1e-06 |
| Report numbers CV reference: cv_fold_summary.RBF SVR.rmse_mean | **PASS** | 0.24737956079855955 vs 0.24737956079855955; tolerance 1e-06 |
| Report numbers CV reference: cv_fold_summary.Linear SVR.rmse_mean | **PASS** | 0.24843762954030554 vs 0.24843762954030554; tolerance 1e-06 |
| Report numbers CV reference: cv_fold_summary.MLP.rmse_mean | **PASS** | 0.2476326475912432 vs 0.24763264759124315; tolerance 1e-06 |
| Report numbers contain no removed-model or decision fields | **PASS** | False == False |
| Report numbers contain no decision keys | **PASS** | False == False |
| Notebook 02 report numbers include MLP selection | **PASS** | True == True |
| Recorded sweep copy: svr_cv_results.csv | **PASS** | True == True |
| Recorded sweep copy: mlp_arch_cv_results.csv | **PASS** | True == True |
| Recorded sweep copy: mlp_lr_cv_results.csv | **PASS** | True == True |
| Recorded sweep copy: mlp_wd_cv_results.csv | **PASS** | True == True |
| Report numbers final test: final_test_metrics[0].rmse | **PASS** | 0.24882385680734243 vs 0.24882385628860698; tolerance 1e-06 |
| Report numbers final test: final_test_metrics[0].mae | **PASS** | 0.2126983326859772 vs 0.21269833333333332; tolerance 1e-06 |
| Report numbers final test: final_test_metrics[0].r2 | **PASS** | -5.780162327595484e-05 vs -5.780032639735033e-05; tolerance 1e-06 |
| Report numbers final test: final_test_metrics[1].rmse | **PASS** | 0.2498632365676879 vs 0.24986323620918824; tolerance 1e-06 |
| Report numbers final test: final_test_metrics[1].mae | **PASS** | 0.21346867099082908 vs 0.21346867128214678; tolerance 1e-06 |
| Report numbers final test: final_test_metrics[1].r2 | **PASS** | -0.008430075973827611 vs -0.008430075976982643; tolerance 1e-06 |
| Report numbers final test: final_test_metrics[2].rmse | **PASS** | 0.25164380135951225 vs 0.25164380102340544; tolerance 1e-06 |
| Report numbers final test: final_test_metrics[2].mae | **PASS** | 0.2145161517720687 vs 0.21451615215080655; tolerance 1e-06 |
| Report numbers final test: final_test_metrics[2].r2 | **PASS** | -0.022853749408483948 vs -0.022853749614492047; tolerance 1e-06 |
| Report numbers final test: final_test_metrics[3].rmse | **PASS** | 0.2500947392527048 vs 0.2500947389761051; tolerance 1e-06 |
| Report numbers final test: final_test_metrics[3].mae | **PASS** | 0.21384117815767728 vs 0.21384117850740753; tolerance 1e-06 |
| Report numbers final test: final_test_metrics[3].r2 | **PASS** | -0.010299786819404976 vs -0.010299787486800493; tolerance 1e-06 |
| Report numbers final MLP seed 0 rmse | **PASS** | 0.2502319555559765 vs 0.25023195535738024; tolerance 1e-06 |
| Report numbers final MLP seed 0 mae | **PASS** | 0.21395928479110202 vs 0.21395928505460424; tolerance 1e-06 |
| Report numbers final MLP seed 0 r2 | **PASS** | -0.01140851867834769 vs -0.011408519978410858; tolerance 1e-06 |
| Report numbers final MLP seed 1 rmse | **PASS** | 0.25005663910223863 vs 0.250056638766158; tolerance 1e-06 |
| Report numbers final MLP seed 1 mae | **PASS** | 0.21378575932855406 vs 0.21378575975497563; tolerance 1e-06 |
| Report numbers final MLP seed 1 r2 | **PASS** | -0.009991797628520205 vs -0.009991797815025016; tolerance 1e-06 |
| Report numbers final MLP seed 2 rmse | **PASS** | 0.25016486401847776 vs 0.250164863482575; tolerance 1e-06 |
| Report numbers final MLP seed 2 mae | **PASS** | 0.2139709157931308 vs 0.21397091598908105; tolerance 1e-06 |
| Report numbers final MLP seed 2 r2 | **PASS** | -0.010866238971566355 vs -0.010866237544525648; tolerance 1e-06 |
| Report numbers final MLP seed 3 rmse | **PASS** | 0.25010735745318935 vs 0.25010735731205574; tolerance 1e-06 |
| Report numbers final MLP seed 3 mae | **PASS** | 0.21382355537886422 vs 0.21382355581919352; tolerance 1e-06 |
| Report numbers final MLP seed 3 r2 | **PASS** | -0.010401547304141667 vs -0.010401549066394455; tolerance 1e-06 |
| Report numbers final MLP seed 4 rmse | **PASS** | 0.24991288013364185 vs 0.2499128799623564; tolerance 1e-06 |
| Report numbers final MLP seed 4 mae | **PASS** | 0.21366637549673517 vs 0.2136663759191831; tolerance 1e-06 |
| Report numbers final MLP seed 4 r2 | **PASS** | -0.008830831514448967 vs -0.00883083302964649; tolerance 1e-06 |

## Scope notes

- Markdown contains only notebook section numbers and, in notebook 03, the 80%/600-row split description; the latter agree with the computed 2400/600 split.
- All three notebooks were executed in FAST mode from fresh kernels; Notebook 03's explicit unlock was run, and its test set was scored in the main run and re-scored in reproductions without being used for model selection.
- The four displayed SVR/MLP sweep CSVs are byte-for-byte copies of their repository sources.

**Overall:** PASS (0 failed checks out of 184).
