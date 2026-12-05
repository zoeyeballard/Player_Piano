# Final Test Results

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
| Baseline   | 0.248824 | 0.212698 | -0.000058 |
| RBF SVR    | 0.249863 | 0.213469 | -0.008430 |
| Linear SVR | 0.251644 | 0.214516 | -0.022854 |
| MLP Mean   | 0.250095 | 0.213841 | -0.010300 |
| CNN Mean   | 0.249452 | 0.213334 | -0.005112 |

## MLP Mean and Standard Deviation

|      |      mean |      std |
|:-----|----------:|---------:|
| rmse |  0.250095 | 0.000121 |
| mae  |  0.213841 | 0.000127 |
| r2   | -0.010300 | 0.000976 |

## SVR vs MLP Bootstrap Comparison

|   seed_index |      diff |        lo |       hi | excludes_zero   |
|-------------:|----------:|----------:|---------:|:----------------|
|            0 | -0.000369 | -0.001181 | 0.000483 | False           |
|            1 | -0.000193 | -0.001041 | 0.000647 | False           |
|            2 | -0.000302 | -0.001237 | 0.000571 | False           |
|            3 | -0.000244 | -0.001262 | 0.000817 | False           |
|            4 | -0.000050 | -0.000875 | 0.000770 | False           |

Confidence intervals excluding zero: 0/5

Positive RMSE differences favor MLP.

## CNN Summary (Secondary Model)

|      |      mean |      std |
|:-----|----------:|---------:|
| rmse |  0.249452 | 0.000288 |
| mae  |  0.213334 | 0.000230 |
| r2   | -0.005112 | 0.002318 |

## SVR vs CNN Bootstrap Comparison

|   seed_index |      diff |        lo |       hi | excludes_zero   |
|-------------:|----------:|----------:|---------:|:----------------|
|            0 |  0.000523 | -0.000122 | 0.001192 | False           |
|            1 |  0.000652 | -0.000024 | 0.001335 | False           |
|            2 |  0.000606 | -0.000090 | 0.001337 | False           |
|            3 |  0.000330 | -0.000309 | 0.001003 | False           |
|            4 | -0.000053 | -0.000582 | 0.000511 | False           |

## SVR Residual Analysis

High-risk RMSE: 0.333353

Heteroscedasticity correlation: -0.098113

### Error by Risk Category

| Risk_Category   |      mean |      std |
|:----------------|----------:|---------:|
| High            |  0.331930 | 0.067348 |
| Low             | -0.324914 | 0.070793 |
| Medium          | -0.004360 | 0.116597 |

### Worst 10 Predictions

| Job_Title          |   actual |   predicted |   residual |   absolute_error |
|:-------------------|---------:|------------:|-----------:|-----------------:|
| AI Engineer        | 0.060000 |    0.522899 |  -0.462899 |         0.462899 |
| Research Scientist | 0.050000 |    0.510500 |  -0.460500 |         0.460500 |
| Customer Support   | 0.950000 |    0.492171 |   0.457829 |         0.457829 |
| Customer Support   | 0.930000 |    0.472324 |   0.457676 |         0.457676 |
| Doctor             | 0.050000 |    0.504032 |  -0.454032 |         0.454032 |
| Teacher            | 0.060000 |    0.513762 |  -0.453762 |         0.453762 |
| Nurse              | 0.050000 |    0.501929 |  -0.451929 |         0.451929 |
| AI Engineer        | 0.070000 |    0.517678 |  -0.447678 |         0.447678 |
| Retail Worker      | 0.930000 |    0.485107 |   0.444893 |         0.444893 |
| Truck Driver       | 0.940000 |    0.498773 |   0.441227 |         0.441227 |

## Limitations

- The dataset is simulated.
- Results do not establish real-world automation risk.
