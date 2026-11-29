# Zoey OOF Comparison

| method         |     rmse |      mae |        r2 |   rmse_sd |   mae_sd |    r2_sd |
|:---------------|---------:|---------:|----------:|----------:|---------:|---------:|
| mean_predictor | 0.247616 | 0.209313 | -0.000602 |  0.001707 | 0.002707 | 0.000518 |
| linear_svr     | 0.248438 | 0.209350 | -0.007239 |  0.002649 | 0.002832 | 0.009884 |
| rbf_svr        | 0.247380 | 0.209055 |  0.001315 |  0.001905 | 0.002736 | 0.002407 |
| cnn_clustered  | 0.247639 | 0.209080 | -0.000783 |  0.001817 | 0.002534 | 0.003791 |
| cnn_natural    | 0.247640 | 0.209070 | -0.000793 |  0.001772 | 0.002451 | 0.002991 |
| cnn_shuffled   | 0.247641 | 0.209070 | -0.000797 |  0.001850 | 0.002535 | 0.003891 |

## Bootstrap RMSE differences

- RBF vs CNN-clustered: {"diff": -0.00019309095770242424, "hi": 0.00017166532526212533, "lo": -0.0006172535537324047}
- CNN-clustered vs CNN-shuffled: {"diff": -4.5313451300210694e-05, "hi": 0.00013626618539365113, "lo": -0.00022608594549688513}
- RBF vs linear: {"diff": -0.0010635018800113083, "hi": -0.0002207755020319187, "lo": -0.001954614149377327}

## Stand-ins

- Daniel pipeline: STAND_IN=False
- Hussain metrics and convolution branch: STAND_IN=True

## Daniel shuffled-control integration

| condition   | seed   | order                                                                            |    score |
|:------------|:-------|:---------------------------------------------------------------------------------|---------:|
| clustered   | <NA>   | Skill_7,Skill_4,Skill_6,Skill_9,Skill_5,Skill_10,Skill_8,Skill_1,Skill_3,Skill_2 | 0.247626 |
| shuffled    | 42     | Skill_6,Skill_7,Skill_1,Skill_8,Skill_4,Skill_3,Skill_5,Skill_10,Skill_2,Skill_9 | 0.247587 |
| shuffled    | 43     | Skill_3,Skill_9,Skill_10,Skill_6,Skill_8,Skill_2,Skill_5,Skill_7,Skill_1,Skill_4 | 0.247588 |
| shuffled    | 44     | Skill_4,Skill_1,Skill_3,Skill_6,Skill_5,Skill_2,Skill_9,Skill_7,Skill_10,Skill_8 | 0.247513 |
| shuffled    | 45     | Skill_10,Skill_7,Skill_3,Skill_8,Skill_9,Skill_6,Skill_5,Skill_1,Skill_2,Skill_4 | 0.247606 |
| shuffled    | 46     | Skill_3,Skill_7,Skill_1,Skill_6,Skill_5,Skill_2,Skill_9,Skill_10,Skill_8,Skill_4 | 0.247582 |

The control callback uses one fixed ordering for all folds. Row 4 recomputes clustered skill ordering per fold.