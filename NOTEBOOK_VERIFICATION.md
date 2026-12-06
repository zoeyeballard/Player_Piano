# Notebook Verification

Offline verification of the currently executed submission notebooks. This script reads saved notebook outputs and repository references; it does not execute notebooks or read test rows.

- Split fingerprint: `ac599db668cc`
- Dataset/pool/test rows: 3000 / 2400 / 600
- `TEST_USED.lock` SHA-256: `B0EB34EEE50E9DF5E7C49E60A327ECBF47D8FDADFD006C754BA7040835131955`
- CNN: excluded from all submission notebooks per the user's instruction.

## Notebook runtimes

| Notebook | Seconds |
|---|---:|
| 01_data_splits_and_signal_diagnostics.ipynb | 127.23 |
| 02_models_and_cv_tuning.ipynb | 276.36 |
| 03_final_evaluation.ipynb | 73.23 |

## Verification results

| Check | Result | Evidence |
|---|---|---|
| 01_data_splits_and_signal_diagnostics.ipynb: execution errors | **PASS** | 0 == 0 |
| 01_data_splits_and_signal_diagnostics.ipynb: missing execution counts | **PASS** | 0 == 0 |
| 01_data_splits_and_signal_diagnostics.ipynb: CNN references absent | **PASS** | False == False |
| 01_data_splits_and_signal_diagnostics.ipynb: no piano package import | **PASS** | False == False |
| 01_data_splits_and_signal_diagnostics.ipynb: no artifact reads | **PASS** | False == False |
| 02_models_and_cv_tuning.ipynb: execution errors | **PASS** | 0 == 0 |
| 02_models_and_cv_tuning.ipynb: missing execution counts | **PASS** | 0 == 0 |
| 02_models_and_cv_tuning.ipynb: CNN references absent | **PASS** | False == False |
| 02_models_and_cv_tuning.ipynb: no piano package import | **PASS** | False == False |
| 02_models_and_cv_tuning.ipynb: no artifact reads | **PASS** | False == False |
| 03_final_evaluation.ipynb: execution errors | **PASS** | 0 == 0 |
| 03_final_evaluation.ipynb: missing execution counts | **PASS** | 0 == 0 |
| 03_final_evaluation.ipynb: CNN references absent | **PASS** | False == False |
| 03_final_evaluation.ipynb: no piano package import | **PASS** | False == False |
| 03_final_evaluation.ipynb: no artifact reads | **PASS** | False == False |
| Total rows | **PASS** | 3000 == 3000 |
| Pool rows | **PASS** | 2400 == 2400 |
| Test rows | **PASS** | 600 == 600 |
| Split fingerprint vs splits.json | **PASS** | ac599db668cc == ac599db668cc |
| Notebook 01: skill mean abs Pearson | **PASS** | 0.01775 vs 0.020362; tolerance 0.01 |
| Notebook 01: skill mean abs Spearman | **PASS** | 0.017818 vs 0.020421; tolerance 0.01 |
| Notebook 01: pool rows | **PASS** | 2400 vs 2400; tolerance 0 |
| Notebook 01: split fingerprint | **PASS** | ac599db668cc == ac599db668cc |
| RBF SVR selected hyperparameters | **PASS** | {'kernel': 'rbf', 'C': 0.31622776601683794, 'epsilon': 0.0075, 'gamma': 0.0001} == {'kernel': 'rbf', 'C': 0.31622776601683794, 'epsilon': 0.0075, 'gamma': 0.0001} |
| Linear SVR selected hyperparameters | **PASS** | {'kernel': 'linear', 'C': 0.1, 'epsilon': 0.1} == {'kernel': 'linear', 'C': 0.1, 'epsilon': 0.1} |
| MLP selected hyperparameters | **PASS** | {'lr': 0.0001, 'weight_decay': 0.0001, 'batch_size': 64, 'epochs': 458, 'hidden': [64, 64, 32], 'dropout': 0.7} vs {'lr': 9.999999999999999e-05, 'weight_decay': 0.0001, 'batch_size': 64, 'epochs': 458, 'hidden': [64, 64, 32], 'dropout': 0.7}; tolerance 1e-12 |
| Notebook 03 RBF SVR settings | **PASS** | {'kernel': 'rbf', 'C': 0.31622776601683794, 'epsilon': 0.0075, 'gamma': 0.0001} == {'kernel': 'rbf', 'C': 0.31622776601683794, 'epsilon': 0.0075, 'gamma': 0.0001} |
| Notebook 03 linear SVR settings | **PASS** | {'kernel': 'linear', 'C': 0.1, 'epsilon': 0.1} == {'kernel': 'linear', 'C': 0.1, 'epsilon': 0.1} |
| Notebook 03 MLP settings | **PASS** | {'lr': 0.0001, 'weight_decay': 0.0001, 'batch_size': 64, 'epochs': 458, 'hidden': [64, 64, 32], 'dropout': 0.7} vs {'lr': 9.999999999999999e-05, 'weight_decay': 0.0001, 'batch_size': 64, 'epochs': 458, 'hidden': [64, 64, 32], 'dropout': 0.7}; tolerance 1e-12 |
| MLP seed list vs manifest | **PASS** | [0, 1, 2, 3, 4] == [0, 1, 2, 3, 4] |
| Notebook 02 vs neural_comparison.csv: RBF SVR CV RMSE | **PASS** | 0.247380 vs 0.24737956079855955; tolerance 0.0001 |
| Notebook 02 reference value: RBF SVR CV RMSE | **PASS** | 0.247380 vs 0.24737956079855955; tolerance 0.0001 |
| Notebook 02 vs neural_comparison.csv: MLP CV RMSE | **PASS** | 0.247634 vs 0.24763264759124315; tolerance 0.0001 |
| Notebook 02 reference value: MLP CV RMSE | **PASS** | 0.247633 vs 0.24763264759124315; tolerance 0.0001 |
| Notebook 02 vs neural_comparison.csv: MLP seed SD | **PASS** | 0.000178 vs 0.00017703209311098573; tolerance 0.0001 |
| Notebook 02 reference value: MLP seed SD | **PASS** | 0.000177 vs 0.00017703209311098573; tolerance 0.0001 |
| Recorded neural designation in decision_outcome.md | **PASS** | True == True |
| Notebook 02 reports MLP designation | **PASS** | True == True |
| Notebook 02 decision fingerprint | **PASS** | True == True |
| OOF bootstrap seed 0: signed difference | **PASS** | 2e-05 vs 2.186708194273912e-05; tolerance 0.0001 |
| OOF bootstrap seed 0: lower bound | **PASS** | -0.000335 vs -0.0003367919871595411; tolerance 0.0001 |
| OOF bootstrap seed 0: upper bound | **PASS** | 0.000382 vs 0.0003809670428827934; tolerance 0.0001 |
| OOF bootstrap seed 1: signed difference | **PASS** | 0.000157 vs 0.00015314080198519653; tolerance 0.0001 |
| OOF bootstrap seed 1: lower bound | **PASS** | -0.000143 vs -0.00014744761910260792; tolerance 0.0001 |
| OOF bootstrap seed 1: upper bound | **PASS** | 0.00048 vs 0.0004764113530265629; tolerance 0.0001 |
| OOF bootstrap seed 2: signed difference | **PASS** | 0.000354 vs 0.00035359982006974433; tolerance 0.0001 |
| OOF bootstrap seed 2: lower bound | **PASS** | -4e-06 vs -5.751859980487883e-06; tolerance 0.0001 |
| OOF bootstrap seed 2: upper bound | **PASS** | 0.000705 vs 0.000704982731234572; tolerance 0.0001 |
| OOF bootstrap seed 3: signed difference | **PASS** | 0.000483 vs 0.0004809633138771474; tolerance 0.0001 |
| OOF bootstrap seed 3: lower bound | **PASS** | 0.000137 vs 0.0001361552974276134; tolerance 0.0001 |
| OOF bootstrap seed 3: upper bound | **PASS** | 0.000815 vs 0.0008089515215731223; tolerance 0.0001 |
| OOF bootstrap seed 4: signed difference | **PASS** | 0.000259 vs 0.0002575919688820316; tolerance 0.0001 |
| OOF bootstrap seed 4: lower bound | **PASS** | -0.000193 vs -0.0001953676154466004; tolerance 0.0001 |
| OOF bootstrap seed 4: upper bound | **PASS** | 0.000704 vs 0.0007053802526257805; tolerance 0.0001 |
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
| Structured report-number sections | **PASS** | {'notebook_01', 'notebook_02', 'notebook_03'} == {'notebook_01', 'notebook_02', 'notebook_03'} |
| Every report number has split and source metadata | **PASS** | [] == [] |
| notebook_01: notebook source persists report numbers | **PASS** | True == True |
| notebook_02: notebook source persists report numbers | **PASS** | True == True |
| notebook_03: notebook source persists report numbers | **PASS** | True == True |
| Report numbers CV reference: cv_fold_summary.Training-pool mean.rmse_mean | **PASS** | 0.24761593440075697 vs 0.24761593426561018; tolerance 0.0001 |
| Report numbers CV reference: cv_fold_summary.RBF SVR.rmse_mean | **PASS** | 0.24737956079855955 vs 0.24737956079855955; tolerance 0.0001 |
| Report numbers CV reference: cv_fold_summary.Linear SVR.rmse_mean | **PASS** | 0.24843762954030554 vs 0.24843762954030554; tolerance 0.0001 |
| Report numbers CV reference: cv_fold_summary.MLP.rmse_mean | **PASS** | 0.24763403674298368 vs 0.24763264759124315; tolerance 0.0001 |
| Report numbers final test: Baseline.rmse | **PASS** | 0.24882385628860698 vs 0.24882385628860698; tolerance 1e-06 |
| Report numbers final test: Baseline.mae | **PASS** | 0.21269833333333332 vs 0.21269833333333332; tolerance 1e-06 |
| Report numbers final test: Baseline.r2 | **PASS** | -5.780032639735033e-05 vs -5.780032639735033e-05; tolerance 1e-06 |
| Report numbers final test: RBF SVR.rmse | **PASS** | 0.24986323620918824 vs 0.24986323620918824; tolerance 1e-06 |
| Report numbers final test: RBF SVR.mae | **PASS** | 0.21346867128214678 vs 0.21346867128214678; tolerance 1e-06 |
| Report numbers final test: RBF SVR.r2 | **PASS** | -0.008430075976982643 vs -0.008430075976982643; tolerance 1e-06 |
| Report numbers final test: Linear SVR.rmse | **PASS** | 0.25164380102340544 vs 0.25164380102340544; tolerance 1e-06 |
| Report numbers final test: Linear SVR.mae | **PASS** | 0.21451615215080655 vs 0.21451615215080655; tolerance 1e-06 |
| Report numbers final test: Linear SVR.r2 | **PASS** | -0.022853749614492047 vs -0.022853749614492047; tolerance 1e-06 |
| Report numbers final test: MLP Mean.rmse | **PASS** | 0.2500947389761051 vs 0.2500947389761051; tolerance 1e-06 |
| Report numbers final test: MLP Mean.mae | **PASS** | 0.21384117850740753 vs 0.21384117850740753; tolerance 1e-06 |
| Report numbers final test: MLP Mean.r2 | **PASS** | -0.010299787486800493 vs -0.010299787486800493; tolerance 1e-06 |

## Scope notes

- The historical decision artifact compares MLP with CNN. The notebook set intentionally contains no CNN per the user's instruction, so the CNN-dependent decision rule is not recomputed here; only the recorded MLP designation and its split provenance are checked.
- Markdown contains only notebook section numbers and, in notebook 03, the 80%/600-row split description; the latter agree with the computed 2400/600 split.
- CNN rows in repository artifacts are intentionally not compared. The registered decision's CNN-dependent rule is not recomputed in these no-CNN notebooks.
- Notebooks 01 and 02 were rerun in FAST mode and now persist structured report numbers. Notebook 03's source contains the same writer, but it was not rerun; its report section was exported offline from its saved outputs and matching repository references to avoid another held-out-set evaluation.

**Overall:** PASS (0 failed checks out of 149).
