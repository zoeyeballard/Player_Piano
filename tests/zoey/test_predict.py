import numpy as np

from piano.daniel.data import load_clean, load_splits
from piano.zoey.data_access import pool_df
from piano.zoey.final_fit import fit_final
from piano.zoey.predict import load_final_models, predict_cnn, predict_svr
from piano.hussain.metrics import rmse


def test_final_save_load_round_trip_and_pool_rmse():
    df = load_clean()
    splits = load_splits()
    fit_final(seeds=(0, 1, 2, 3, 4))
    models = load_final_models()

    pool = pool_df(df, splits)
    rbf = predict_svr(models, pool, kernel="rbf")
    linear = predict_svr(models, pool, kernel="linear")
    cnn = predict_cnn(models, pool)

    assert rbf.shape == (len(pool),)
    assert linear.shape == (len(pool),)
    assert cnn.shape == (5, len(pool))
    assert np.isfinite(rbf).all()
    assert np.isfinite(linear).all()
    assert np.isfinite(cnn).all()
    assert np.all(cnn >= 0) and np.all(cnn <= 1)

    loaded_again = load_final_models()
    rbf_again = predict_svr(loaded_again, pool, kernel="rbf")
    cnn_again = predict_cnn(loaded_again, pool)
    np.testing.assert_allclose(rbf, rbf_again, rtol=0, atol=1e-6)
    np.testing.assert_allclose(cnn, cnn_again, rtol=0, atol=1e-6)

    y = pool["Automation_Probability_2030"].to_numpy(dtype=np.float64)
    rbf_train_rmse = rmse(y, rbf)
    cnn_train_rmse = rmse(y, cnn.mean(axis=0))
    print("Final pool RBF RMSE:", rbf_train_rmse)
    print("Final pool CNN mean RMSE:", cnn_train_rmse)
    print("Phase 3 RBF CV RMSE: 0.24737956072420286")
    print("Phase 5 CNN CV RMSE: 0.24756106507171372")

    assert rbf_train_rmse <= 0.24737956072420286 + 0.02
    assert cnn_train_rmse <= 0.24756106507171372 + 0.02
