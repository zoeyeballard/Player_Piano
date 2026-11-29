# Rehearsal Evaluation Results

**REHEARSAL ONLY - NOT FINAL RESULTS**

**Stand-in components are still in use.**

Split fingerprint: ac599db668cc

Git commit: fa9329e1763c9f1a4f006a0bc4e2a0cac068b15c

Local uncommitted changes may also be present.

## Model Performance

|            |     rmse |      mae |        r2 |
|:-----------|---------:|---------:|----------:|
| Baseline   | 0.249135 | 0.210037 | -0.001076 |
| RBF SVR    | 0.248216 | 0.208673 |  0.006299 |
| Linear SVR | 0.248598 | 0.207942 |  0.003237 |

## Residual Analysis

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
- Rehearsal uses training-pool data.
- MLP integration is pending.
- These are not official test results.
