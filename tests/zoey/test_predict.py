import numpy as np
import json

from piano.daniel.data import load_clean, load_splits
from piano.zoey.data_access import pool_df
import piano.zoey.final_fit as final_fit
import piano.zoey.mlp_net as mlp_net
import piano.zoey.predict as predict_api
import piano.zoey.piano_net as piano_net
from piano.hussain.metrics import rmse


def test_final_save_load_round_trip_and_pool_rmse(tmp_path, monkeypatch):
    artifact_dir = tmp_path / "artifacts"
    zoey_dir = artifact_dir / "zoey"
    zoey_dir.mkdir(parents=True)
    (zoey_dir / "selected_svr.json").write_text(json.dumps({
        "best_rbf": {"kernel": "rbf", "C": 1.0, "epsilon": 0.1, "gamma": "scale"},
        "best_linear": {"kernel": "linear", "C": 1.0, "epsilon": 0.1},
    }), encoding="utf-8")
    (zoey_dir / "selected_cnn.json").write_text(json.dumps({
        "lr": 0.001,
        "epochs": 1,
        "batch_size": 128,
        "dense_hidden": [16],
        "dense_dropout": 0.0,
        "head_hidden": 8,
        "conv_n_filters": 4,
        "conv_kernel_size": 3,
        "conv_out_dim": 4,
        "conv_dropout": 0.0,
    }), encoding="utf-8")
    (zoey_dir / "selected_mlp.json").write_text(json.dumps({
        "lr": 0.001,
        "weight_decay": 0.0,
        "batch_size": 128,
        "epochs": 1,
        "hidden": [16],
        "dropout": 0.0,
    }), encoding="utf-8")
    monkeypatch.setattr(final_fit, "ARTIFACT_DIR", artifact_dir)
    monkeypatch.setattr(predict_api, "ARTIFACT_DIR", artifact_dir)
    monkeypatch.setattr(mlp_net, "ARTIFACT_DIR", artifact_dir)
    monkeypatch.setattr(piano_net, "ARTIFACT_DIR", artifact_dir)

    df = load_clean()
    splits = load_splits()
    final_fit.fit_final(seeds=(0, 1))
    models = predict_api.load_final_models()

    pool = pool_df(df, splits)
    rbf = predict_api.predict_svr(models, pool, kernel="rbf")
    linear = predict_api.predict_svr(models, pool, kernel="linear")
    cnn = predict_api.predict_cnn(models, pool)
    mlp = predict_api.predict_mlp(models, pool)

    assert rbf.shape == (len(pool),)
    assert linear.shape == (len(pool),)
    assert cnn.shape == (2, len(pool))
    assert mlp.shape == (2, len(pool))
    assert np.isfinite(rbf).all()
    assert np.isfinite(linear).all()
    assert np.isfinite(cnn).all()
    assert np.isfinite(mlp).all()
    assert np.all(cnn >= 0) and np.all(cnn <= 1)
    assert np.all(mlp >= 0) and np.all(mlp <= 1)
    manifest = json.loads(
        (artifact_dir / "zoey" / "models" / "manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert manifest["designated_neural"] == "mlp"
    assert manifest["decision_rule_commit_hash"] == final_fit.DECISION_RULE_COMMIT
    assert manifest["selected_mlp"]["hidden"] == [16]

    loaded_again = predict_api.load_final_models()
    rbf_again = predict_api.predict_svr(loaded_again, pool, kernel="rbf")
    cnn_again = predict_api.predict_cnn(loaded_again, pool)
    mlp_again = predict_api.predict_mlp(loaded_again, pool)
    np.testing.assert_allclose(rbf, rbf_again, rtol=0, atol=1e-6)
    np.testing.assert_allclose(cnn, cnn_again, rtol=0, atol=1e-6)
    np.testing.assert_allclose(mlp, mlp_again, rtol=0, atol=1e-6)
    for seed in (0, 1):
        config_path = (
            artifact_dir / "zoey" / "models" / f"mlp_seed_{seed}_config.json"
        )
        assert config_path.is_file()

    y = pool["Automation_Probability_2030"].to_numpy(dtype=np.float64)
    rbf_train_rmse = rmse(y, rbf)
    cnn_train_rmse = rmse(y, cnn.mean(axis=0))
    print("Final pool RBF RMSE:", rbf_train_rmse)
    print("Final pool CNN mean RMSE:", cnn_train_rmse)

    assert rbf_train_rmse < 0.30
    assert cnn_train_rmse < 0.30
