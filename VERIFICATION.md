# Submission verification

Result: **PASS** (127/127 checks passed).

## PASS/FAIL checks

| Status | Check | Details |
|---|---|---|
| PASS | Valid JSON and nbformat: 01_data_splits_and_signal_diagnostics.ipynb | loaded and validated |
| PASS | Valid JSON and nbformat: 02_models_and_cv_tuning.ipynb | loaded and validated |
| PASS | Valid JSON and nbformat: 03_final_evaluation.ipynb | loaded and validated |
| PASS | All three notebooks load |  |
| PASS | Sequential execution counts: 01_data_splits_and_signal_diagnostics.ipynb | counts=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12] |
| PASS | Code-cell syntax: 01_data_splits_and_signal_diagnostics.ipynb |  |
| PASS | No saved error outputs: 01_data_splits_and_signal_diagnostics.ipynb |  |
| PASS | Saved outputs present where expected: 01_data_splits_and_signal_diagnostics.ipynb | code-cell positions without outputs=[] |
| PASS | Notebook under 25 MB: 01_data_splits_and_signal_diagnostics.ipynb | 203362 bytes |
| PASS | Sequential execution counts: 02_models_and_cv_tuning.ipynb | counts=[1, 2, 3, 4, 5, 6, 7, 8, 9] |
| PASS | Code-cell syntax: 02_models_and_cv_tuning.ipynb |  |
| PASS | No saved error outputs: 02_models_and_cv_tuning.ipynb |  |
| PASS | Saved outputs present where expected: 02_models_and_cv_tuning.ipynb | code-cell positions without outputs=[] |
| PASS | Notebook under 25 MB: 02_models_and_cv_tuning.ipynb | 420174 bytes |
| PASS | Sequential execution counts: 03_final_evaluation.ipynb | counts=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10] |
| PASS | Code-cell syntax: 03_final_evaluation.ipynb |  |
| PASS | No saved error outputs: 03_final_evaluation.ipynb |  |
| PASS | Saved outputs present where expected: 03_final_evaluation.ipynb | code-cell positions without outputs=[] |
| PASS | Notebook under 25 MB: 03_final_evaluation.ipynb | 301867 bytes |
| PASS | No absolute local paths in sources or outputs |  |
| PASS | No local piano imports |  |
| PASS | No CNN or Conv1d text |  |
| PASS | No prohibited one-time scoring wording | [] |
| PASS | Required interpretation wording |  |
| PASS | Notebook 01 first code cell seeds and prints versions |  |
| PASS | Job_Title analysis identified as post hoc CV-only |  |
| PASS | How-to-run guidance in all notebooks |  |
| PASS | FAST runtime estimates |  |
| PASS | No test-row reads in notebooks 01 and 02 | test-data symbols=[]; model calls mentioning test indices=[] |
| PASS | Training-only standardization and fixed ordinal mapping |  |
| PASS | TestGuard precedes final test scoring |  |
| PASS | R-squared implementation uses evaluation-set SST |  |
| PASS | Seeds and fixed SVR protocol |  |
| PASS | CV dot-plot requirements |  |
| PASS | Test dot-plot requirements |  |
| PASS | Figure titles, axis labels, split tags, and 300 dpi |  |
| PASS | Repository report figure set and 300 dpi | skill_correlations.png: (299.9994, 299.9994); target_distribution.png: (299.9994, 299.9994); permutation_baselines.png: (299.9994, 299.9994); cv_rmse_dotplot.png: (299.9994, 299.9994); oof_bootstrap.png: (299.9994, 299.9994); mlp_learning_curve.png: (299.9994, 299.9994); test_rmse_dotplot.png: (299.9994, 299.9994); final_test_bootstrap.png: (299.9994, 299.9994); test_residual_analysis.png: (299.9994, 299.9994) |
| PASS | Notebook 02 CV baseline and fold summary |  |
| PASS | Notebook 03 residual-use notes |  |
| PASS | Pinned notebook requirements |  |
| PASS | Recorded tuning CSVs present |  |
| PASS | Runtime versions match pinned environment | Python 3.12.10, NumPy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1, SciPy 1.18.1, PyTorch 2.15.0+cpu |
| PASS | Raw-data independent recomputations | completed without notebook outputs |
| PASS | Split sizes, fold structure, and fingerprint | [(1920, 480), (1920, 480), (1920, 480), (1920, 480), (1920, 480)] |
| PASS | Registered feature matrix has 15 columns | ['Average_Salary', 'Years_Experience', 'Education_Level', 'AI_Exposure_Index', 'Tech_Growth_Factor', 'Skill_7', 'Skill_4', 'Skill_6', 'Skill_9', 'Skill_5', 'Skill_10', 'Skill_8', 'Skill_1', 'Skill_3', 'Skill_2'] |
| PASS | Independent held-out training-mean baseline | {'rmse': 0.24882385633511075, 'mae': 0.2126983404159546, 'r2': -5.7816505432128906e-05} |
| PASS | Independent held-out RBF SVR | {'rmse': 0.2498632365676879, 'mae': 0.21346867099082908, 'r2': -0.008430075973827611} |
| PASS | Independent five-fold CV baseline | {'rmse': 0.24762064090738767, 'mae': 0.20931286024305554, 'r2': -0.00021745816032803233} |
| PASS | Independent Job_Title eta-squared | 0.8575196343175518 |
| PASS | Independent Job_Title and target dispersion | F=753.8976815286852, within=0.09385000085181612, overall=0.24764531988348126 |
| PASS | Independent test residual summaries | risk means={'High': 0.33192958058443345, 'Low': -0.32491439774637504, 'Medium': -0.004359721970620404}, high-risk RMSE=0.3333529429130105 |
| PASS | Independent RBF prediction range and spread | 0.4701615151207648..0.5391722265144347, SD=0.011359270609770761 |
| PASS | Independent skill-correlation summaries | top correlations=[('Skill_1', 0.04507580115472132), ('Tech_Growth_Factor', 0.04291536068626843)] |
| PASS | R-squared convention uses evaluation-set SST | baseline and RBF R-squared use the evaluation set's own SST |
| PASS | Clean-copy FAST execution | all three completed |
| PASS | Saved and clean-rerun report numbers match | all report quantities match |
| PASS | CV bootstrap excludes zero only for seed 3 | expected [False, False, False, True, False] |
| PASS | TEST bootstrap excludes zero for no seeds | expected zero intervals excluding zero |
| PASS | Reference permutation counts | expected RBF 0/50 and MLP 0/10 |
| PASS | Reference CV model RMSE 0 | 0.24762064090738767 (expected 0.247621) |
| PASS | Reference CV model RMSE 1 | 0.24738542904131786 (expected 0.247385) |
| PASS | Reference CV model RMSE 2 | 0.2484489309137765 (expected 0.248449) |
| PASS | Reference CV 0 rmse | 0.24762064090738767 (expected 0.247621) |
| PASS | Reference CV 0 mae | 0.20931286024305554 (expected 0.209313) |
| PASS | Reference CV 0 r2 | -0.00021745816032803233 (expected -0.000217) |
| PASS | Reference CV 1 rmse | 0.24738542904131786 (expected 0.247385) |
| PASS | Reference CV 1 mae | 0.20905462366411412 (expected 0.209055) |
| PASS | Reference CV 1 r2 | 0.0016818273341262513 (expected 0.001682) |
| PASS | Reference CV 2 rmse | 0.2484489309137765 (expected 0.248449) |
| PASS | Reference CV 2 mae | 0.20934957614162847 (expected 0.20935) |
| PASS | Reference CV 2 r2 | -0.006920097082614651 (expected -0.00692) |
| PASS | Reference CV MLP seed 0 RMSE | 0.24740729625316646 (expected 0.247407) |
| PASS | Reference CV MLP seed 1 RMSE | 0.24753856997320892 (expected 0.247539) |
| PASS | Reference CV MLP seed 2 RMSE | 0.24773902899129346 (expected 0.247739) |
| PASS | Reference CV MLP seed 3 RMSE | 0.24786639248510087 (expected 0.247866) |
| PASS | Reference CV MLP seed 4 RMSE | 0.24764302114010575 (expected 0.247643) |
| PASS | Reference CV MLP mean RMSE | 0.24763886176857508 (expected 0.247639) |
| PASS | Reference CV MLP seed SD | 0.00017713132979911504 (expected 0.000177) |
| PASS | Reference fold mean RMSE RBF SVR | 0.24737956079855955 (expected 0.24738) |
| PASS | Reference fold SD RBF SVR | 0.00190505940480867 (expected 0.001905) |
| PASS | Reference fold mean RMSE Linear SVR | 0.24843762954030554 (expected 0.248438) |
| PASS | Reference fold SD Linear SVR | 0.0026494104514980217 (expected 0.002649) |
| PASS | Reference fold mean RMSE MLP | 0.2476326475912432 (expected 0.24763) |
| PASS | Reference fold SD MLP | 0.001960681205593676 (expected 0.0019) |
| PASS | Reference CV bootstrap seed 3 diff | -0.0004809633138771474 (expected -0.000481) |
| PASS | Reference TEST MLP RMSE standard deviation | 0.0001208608459072112 (expected 0.000121) |
| PASS | Reference CV bootstrap seed 3 lower | -0.000808951521573123 (expected -0.000809) |
| PASS | Reference CV bootstrap seed 3 upper | -0.00013615529742761522 (expected -0.000136) |
| PASS | Reference TEST 0 rmse | 0.24882385680734243 (expected 0.248824) |
| PASS | Reference TEST 0 mae | 0.2126983326859772 (expected 0.212698) |
| PASS | Reference TEST 0 r2 | -5.780162327595484e-05 (expected -5.8e-05) |
| PASS | Reference TEST 1 rmse | 0.2498632365676879 (expected 0.249863) |
| PASS | Reference TEST 1 mae | 0.21346867099082908 (expected 0.213469) |
| PASS | Reference TEST 1 r2 | -0.008430075973827611 (expected -0.00843) |
| PASS | Reference TEST 2 rmse | 0.25164380135951225 (expected 0.251644) |
| PASS | Reference TEST 2 mae | 0.2145161517720687 (expected 0.214516) |
| PASS | Reference TEST 2 r2 | -0.022853749408483948 (expected -0.022854) |
| PASS | Reference TEST 3 rmse | 0.2500947392527048 (expected 0.250095) |
| PASS | Reference TEST 3 mae | 0.21384117815767728 (expected 0.213841) |
| PASS | Reference TEST 3 r2 | -0.010299786819404976 (expected -0.0103) |
| PASS | Reference TEST bootstrap seed 0 diff | -0.00036871898828857996 (expected -0.000369) |
| PASS | Reference TEST bootstrap seed 1 diff | -0.00019340253455071843 (expected -0.000193) |
| PASS | Reference TEST bootstrap seed 2 diff | -0.00030162745078984865 (expected -0.000302) |
| PASS | Reference TEST bootstrap seed 3 diff | -0.0002441208855014365 (expected -0.000244) |
| PASS | Reference TEST bootstrap seed 4 diff | -4.9643565953938484e-05 (expected -5e-05) |
| PASS | Reference prediction_summary.minimum | 0.4701615151207648 (expected 0.4702) |
| PASS | Reference prediction_summary.maximum | 0.5391722265144347 (expected 0.5392) |
| PASS | Reference prediction_summary.sd | 0.011359270609770761 (expected 0.01136) |
| PASS | Reference mean absolute Pearson skill correlation | 0.017749738729750365 (expected 0.01775) |
| PASS | Reference mean absolute Spearman skill correlation | 0.017817906236217807 (expected 0.017818) |
| PASS | Reference RBF permutation p-value | 0.0196078431372549 (expected 0.0196078431372549) |
| PASS | Reference MLP permutation p-value | 0.09090909090909091 (expected 0.09090909090909091) |
| PASS | Reference Job_Title eta-squared | 0.8575196343175518 (expected 0.85752) |
| PASS | Reference Job_Title ANOVA F | 753.8976815286852 (expected 753.898) |
| PASS | Reference numeric-only flexible CV R-squared 0 | -0.015764997514251488 (expected -0.015765) |
| PASS | Reference numeric-only flexible CV R-squared 1 | -0.019648791460627146 (expected -0.019649) |
| PASS | Reference Job_Title CV RMSE 0 | 0.1685674684509739 (expected 0.168567) |
| PASS | Reference Job_Title CV R-squared 0 | 0.5362909633022536 (expected 0.536291) |
| PASS | Reference Job_Title CV RMSE 1 | 0.10690579342568791 (expected 0.106906) |
| PASS | Reference Job_Title CV R-squared 1 | 0.8134411849482845 (expected 0.813441) |
| PASS | Reference Job_Title CV RMSE 2 | 0.10321640531069236 (expected 0.103216) |
| PASS | Reference Job_Title CV R-squared 2 | 0.8260954142821453 (expected 0.826095) |
| PASS | Reference max feature Pearson correlation Skill_1 | 0.04507580115472132 (expected 0.045076) |
| PASS | Reference max feature Pearson correlation Tech_Growth_Factor | 0.04291536068626843 (expected 0.042915) |
| PASS | All nine report figures generated at 300 dpi | skill_correlations.png: (299.9994, 299.9994); target_distribution.png: (299.9994, 299.9994); permutation_baselines.png: (299.9994, 299.9994); cv_rmse_dotplot.png: (299.9994, 299.9994); oof_bootstrap.png: (299.9994, 299.9994); mlp_learning_curve.png: (299.9994, 299.9994); test_rmse_dotplot.png: (299.9994, 299.9994); final_test_bootstrap.png: (299.9994, 299.9994); test_residual_analysis.png: (299.9994, 299.9994) |
| PASS | FAST MLP learning curve displayed |  |
| PASS | Optional DOCX report cross-check | report DOCX is absent |

## Commands used

```powershell
.\.venv\Scripts\python.exe scripts\build_submission_notebooks.py
.\.venv\Scripts\python.exe -m py_compile scripts\build_submission_notebooks.py verify_submission.py
$env:MODE = 'FAST'
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 notebooks\submission\01_data_splits_and_signal_diagnostics.ipynb
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 notebooks\submission\02_models_and_cv_tuning.ipynb
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 notebooks\submission\03_final_evaluation.ipynb
.\.venv\Scripts\python.exe verify_submission.py
git diff --check
```

## Result changes

No model settings, split assignments, predictions, or reference metrics were edited. The clean-copy run is compared against the saved report numbers and the reference table; see the checks above for exact outcomes.

## Not verified

- FULL tuning mode was not executed; FAST is the documented default submission run.
- `Project_Piano_Final_Report.docx` is absent, so the optional DOCX cross-check was not applicable.

## Outstanding failures

None.
