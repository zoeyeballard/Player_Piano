import pandas as pd
import matplotlib.pyplot as plt

from piano.hussain.metrics import evaluate_all

# Calculate the mean and standard deviation across CV folds
def summary_cv_results(fold):
    df = pd.DataFrame(fold)
    mean = df.mean()
    std = df.std()

    summary = pd.DataFrame({
        "mean": mean,
        "std": std
    })

    return summary

# Compare MLP and SVR performance with evaluation metrics
def compare_models(y_true, y_pred_mlp, y_pred_svr):
    mlp_results = evaluate_all(y_true, y_pred_mlp)
    svr_results = evaluate_all(y_true, y_pred_svr)

    summary = pd.DataFrame({
        "MLP": mlp_results,
        "SVR": svr_results
    })

    return summary

# Visual of the performance differences between MLP and SVR
def plot_model_comparison(comparison):
    comparison.plot(kind="bar", rot=0)
    plt.xlabel("Metrics")
    plt.ylabel("Score")
    plt.title("MLP vs SVR Performance")