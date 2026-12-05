# Neural model CV comparison

> Stand-ins: Daniel=False; Hussain=True. CV-only; split fingerprint `ac599db668cc`; five matched seeds `(0, 1, 2, 3, 4)`; test set untouched.

| model          |   rmse_mean |   rmse_sd_folds |   mae_mean |   mae_sd_folds |   r2_mean |   r2_sd_folds | parameter_count   |   mean_training_seconds_per_fit |   seed_rmse_mean |   seed_rmse_sd |   seed_mae_mean |   seed_mae_sd |   seed_r2_mean |   seed_r2_sd |   n_replicates |
|:---------------|------------:|----------------:|-----------:|---------------:|----------:|--------------:|:------------------|--------------------------------:|-----------------:|---------------:|----------------:|--------------:|---------------:|-------------:|---------------:|
| cnn_clustered  |    0.247640 |        0.001977 |   0.209081 |       0.002759 | -0.000788 |      0.003757 | 9793              |                        0.400244 |         0.247640 |       0.000079 |        0.209081 |      0.000120 |      -0.000788 |     0.000634 |              5 |
| cnn_natural    |    0.247640 |        0.001930 |   0.209070 |       0.002669 | -0.000791 |      0.002805 | 9793              |                        0.389074 |         0.247640 |       0.000050 |        0.209070 |      0.000072 |      -0.000791 |     0.000403 |              5 |
| cnn_shuffled   |    0.247573 |        0.001893 |   0.208957 |       0.002782 | -0.000254 |      0.003108 | 9793              |                        0.371363 |         0.247573 |       0.000033 |        0.208957 |      0.000071 |      -0.000254 |     0.000266 |              5 |
| mlp            |    0.247633 |        0.001952 |   0.209197 |       0.002814 | -0.000729 |      0.002499 | 7297              |                       11.415069 |         0.247633 |       0.000177 |        0.209197 |      0.000192 |      -0.000729 |     0.001431 |              5 |
| rbf_svr        |    0.247380 |        0.001905 |   0.209055 |       0.002736 |  0.001315 |      0.002407 | non-parametric    |                        0.119786 |       nan        |     nan        |      nan        |    nan        |     nan        |   nan        |              0 |
| linear_svr     |    0.248438 |        0.002649 |   0.209350 |       0.002832 | -0.007239 |      0.009884 | non-parametric    |                        0.110152 |       nan        |     nan        |      nan        |    nan        |     nan        |   nan        |              0 |
| mean_predictor |    0.247616 |        0.001707 |   0.209313 |       0.002707 | -0.000602 |      0.000518 | 0                 |                        0.000000 |       nan        |     nan        |      nan        |    nan        |     nan        |   nan        |              0 |

## Paired OOF bootstrap RMSE differences

- Seed 0, CNN - MLP (positive favors MLP): diff=0.000171, 95% CI [-0.000235, 0.000592].
- Seed 0, MLP - RBF SVR (positive favors RBF): diff=0.000022, 95% CI [-0.000337, 0.000381].
- Seed 0, CNN - RBF SVR (positive favors RBF): diff=0.000193, 95% CI [-0.000172, 0.000617].
- Seed 1, CNN - MLP (positive favors MLP): diff=0.000113, 95% CI [-0.000272, 0.000516].
- Seed 1, MLP - RBF SVR (positive favors RBF): diff=0.000153, 95% CI [-0.000147, 0.000476].
- Seed 1, CNN - RBF SVR (positive favors RBF): diff=0.000266, 95% CI [-0.000108, 0.000649].
- Seed 2, CNN - MLP (positive favors MLP): diff=-0.000184, 95% CI [-0.000526, 0.000182].
- Seed 2, MLP - RBF SVR (positive favors RBF): diff=0.000354, 95% CI [-0.000006, 0.000705].
- Seed 2, CNN - RBF SVR (positive favors RBF): diff=0.000169, 95% CI [-0.000193, 0.000576].
- Seed 3, CNN - MLP (positive favors MLP): diff=-0.000154, 95% CI [-0.000595, 0.000310].
- Seed 3, MLP - RBF SVR (positive favors RBF): diff=0.000481, 95% CI [0.000136, 0.000809].
- Seed 3, CNN - RBF SVR (positive favors RBF): diff=0.000327, 95% CI [-0.000151, 0.000803].
- Seed 4, CNN - MLP (positive favors MLP): diff=0.000091, 95% CI [-0.000360, 0.000541].
- Seed 4, MLP - RBF SVR (positive favors RBF): diff=0.000258, 95% CI [-0.000195, 0.000705].
- Seed 4, CNN - RBF SVR (positive favors RBF): diff=0.000349, 95% CI [-0.000092, 0.000789].

Paired CNN-versus-MLP bootstrap counts: `k=0` in MLP's favor; `k'=0` in CNN's favor.

Mean CNN natural-order RMSE: 0.247640. Mean CNN shuffled-order RMSE: 0.247573.

CNN natural-order replicates use five training seeds; shuffled-order replicates use five shuffle orders with training seed 0. Both controls were recomputed because the selected CNN configuration changed in Phase 3.
