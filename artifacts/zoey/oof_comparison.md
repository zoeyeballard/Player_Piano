# Zoey OOF Comparison

| method         |     rmse |      mae |        r2 |   rmse_sd |   mae_sd |    r2_sd |
|:---------------|---------:|---------:|----------:|----------:|---------:|---------:|
| mean_predictor | 0.247616 | 0.209313 | -0.000602 |  0.001707 | 0.002707 | 0.000518 |
| linear_svr     | 0.248435 | 0.209346 | -0.007217 |  0.002656 | 0.002837 | 0.009956 |
| rbf_svr        | 0.247380 | 0.209055 |  0.001315 |  0.001905 | 0.002736 | 0.002407 |
| cnn_clustered  | 0.247657 | 0.209185 | -0.000932 |  0.001773 | 0.002591 | 0.004029 |
| cnn_natural    | 0.247629 | 0.209154 | -0.000704 |  0.001679 | 0.002517 | 0.003000 |
| cnn_shuffled   | 0.247591 | 0.209066 | -0.000392 |  0.001779 | 0.002589 | 0.003928 |

## Bootstrap RMSE differences

- RBF vs CNN-clustered: {"diff": -0.0002585802112134161, "hi": 0.00015208428228570152, "lo": -0.0006835598830817822}
- CNN-clustered vs CNN-shuffled: {"diff": -3.088637654205528e-05, "hi": 0.000243867696246394, "lo": -0.0002921470960363451}
- RBF vs linear: {"diff": -0.0010608109005712518, "hi": -0.00022573196032150787, "lo": -0.001950197193419123}

## Stand-ins

- Daniel pipeline: STAND_IN=True
- Hussain metrics and convolution branch: STAND_IN=True

## Daniel shuffled-control integration

| order         |    score |
|:--------------|---------:|
| clustered     | 0.247634 |
| shuffled_1    | 0.247618 |
| shuffled_2    | 0.247615 |
| shuffled_3    | 0.247460 |
| shuffled_4    | 0.247673 |
| shuffled_5    | 0.247796 |
| shuffled_mean | 0.247632 |
| shuffled_std  | 0.000121 |

The control callback uses one fixed ordering for all folds. Row 4 recomputes clustered skill ordering per fold.