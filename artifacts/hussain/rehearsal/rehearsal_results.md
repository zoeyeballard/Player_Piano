# Rehearsal Results

**REHEARSAL ONLY - NOT FINAL RESULTS**

Daniel stand-in: False

Hussain stand-in: True

Model Daniel stand-in: False

Model Hussain stand-in: True

Split fingerprint: ac599db668cc

Git commit: ec697b51a8aa451b3a95e5321ad031158ee750bf

Model commit: acc4d3d44b8304522fe406e7f6d2d542337ca0c3

## Model Performance

|            |     rmse |      mae |        r2 |
|:-----------|---------:|---------:|----------:|
| Baseline   | 0.249135 | 0.210037 | -0.001076 |
| RBF SVR    | 0.248216 | 0.208673 |  0.006299 |
| Linear SVR | 0.248598 | 0.207942 |  0.003237 |
| MLP Mean   | 0.247176 | 0.207848 |  0.014602 |
| CNN Mean   | 0.248650 | 0.209302 |  0.002819 |

## MLP Mean and Standard Deviation

|      |     mean |      std |
|:-----|---------:|---------:|
| rmse | 0.247176 | 0.000270 |
| mae  | 0.207848 | 0.000280 |
| r2   | 0.014602 | 0.002156 |

## SVR vs MLP Bootstrap Comparison

|   seed_index |     diff |        lo |       hi | excludes_zero   |
|-------------:|---------:|----------:|---------:|:----------------|
|            0 | 0.001389 |  0.000492 | 0.002317 | True            |
|            1 | 0.001029 |  0.000161 | 0.001871 | True            |
|            2 | 0.001169 |  0.000185 | 0.002106 | True            |
|            3 | 0.000658 | -0.000445 | 0.001668 | False           |
|            4 | 0.000951 |  0.000044 | 0.001813 | True            |

Confidence intervals excluding zero: 4/5

Positive RMSE differences favor MLP.

## CNN Summary (Secondary Model)

|      |     mean |      std |
|:-----|---------:|---------:|
| rmse | 0.248650 | 0.000165 |
| mae  | 0.209302 | 0.000256 |
| r2   | 0.002819 | 0.001323 |

## SVR vs CNN Bootstrap Comparison

|   seed_index |      diff |        lo |       hi | excludes_zero   |
|-------------:|----------:|----------:|---------:|:----------------|
|            0 | -0.000497 | -0.001216 | 0.000244 | False           |
|            1 | -0.000542 | -0.001252 | 0.000206 | False           |
|            2 | -0.000613 | -0.001344 | 0.000165 | False           |
|            3 | -0.000254 | -0.000962 | 0.000486 | False           |
|            4 | -0.000265 | -0.000865 | 0.000359 | False           |

## SVR Residual Analysis

High-risk RMSE: 0.339673

Heteroscedasticity correlation: -0.010416

### Error by Risk Category

| Risk_Category   |      mean |      std |
|:----------------|----------:|---------:|
| High            |  0.331972 | 0.072220 |
| Low             | -0.322490 | 0.072360 |
| Medium          |  0.004083 | 0.106536 |

### Worst 10 Predictions

| Job_Title           |   actual |   predicted |   residual |   absolute_error |
|:--------------------|---------:|------------:|-----------:|-----------------:|
| Nurse               | 0.060000 |    0.529530 |  -0.469530 |         0.469530 |
| Construction Worker | 0.940000 |    0.481454 |   0.458546 |         0.458546 |
| Research Scientist  | 0.050000 |    0.506665 |  -0.456665 |         0.456665 |
| AI Engineer         | 0.060000 |    0.508745 |  -0.448745 |         0.448745 |
| Construction Worker | 0.950000 |    0.501615 |   0.448385 |         0.448385 |
| Truck Driver        | 0.950000 |    0.502932 |   0.447068 |         0.447068 |
| Truck Driver        | 0.930000 |    0.483398 |   0.446602 |         0.446602 |
| Security Guard      | 0.920000 |    0.473906 |   0.446094 |         0.446094 |
| AI Engineer         | 0.050000 |    0.495198 |  -0.445198 |         0.445198 |
| Security Guard      | 0.950000 |    0.505407 |   0.444593 |         0.444593 |

## Limitations

- The dataset is simulated.
- Results do not establish real-world automation risk.
- Rehearsal uses training-pool data.
- These are not official test results.
