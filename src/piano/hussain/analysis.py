import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy import stats
from piano.config import COLS
from piano.hussain.metrics import rmse

#Visual for actual vs predicted values
def plot_predictions(y_true, y_pred):
    plt.figure()
    plt.scatter(y_true, y_pred)
    plt.plot([0, 1], [0, 1], color="red", linestyle="--")

    plt.xlabel("Actual Values")
    plt.ylabel("Predicted Values")
    plt.title("Actual vs Predicted")

#Visual for prediction errors vs predicted values
def plot_residuals(y_true, y_pred):
    residuals = y_true - y_pred

    plt.figure()
    plt.scatter(y_pred, residuals)
    plt.axhline(0, color='red', linewidth=1, linestyle='--')
    plt.xlabel("Predicted Values")
    plt.ylabel("Residual Values")
    plt.title("Residual Plot")

#Distribution visualization of predicted errors
def plot_residuals_histogram(y_true, y_pred):
    residuals = y_true - y_pred

    plt.figure()
    plt.hist(residuals, bins=20, edgecolor="black")
    plt.axvline(0, color="red", linestyle="--")
    plt.xlabel("Residuals")
    plt.ylabel("Frequency")
    plt.title("Residual Distribution")

# Create a table containing actual values, predictions and residuals
def residual_table(y_true, y_pred, df_rows):
    df = df_rows.copy()

    df["actual"] = y_true
    df["predicted"] = y_pred
    df["residual"] = y_true - y_pred

    return df

# Check whether residuals follow a normal distribution
def plot_qq(y_true, y_pred):
    residuals = y_true - y_pred

    plt.figure()
    stats.probplot(residuals, dist="norm", plot=plt)
    plt.title("Normal QQ Plot")

# Calculate residual statistics by risk category
def error_by_risk(df):
    summary = df.groupby(COLS["risk_category"])["residual"].agg(["mean", "std"])

    return summary

# Calculate RMSE for the highest-risk occupations
def high_risk_rmse(df):
    threshold = df["actual"].quantile(0.75)

    high_risk = df[df["actual"] >= threshold]

    return rmse(high_risk["actual"], high_risk["predicted"])

# Identify systematic errors across feature quartiles
def systematic_error(df, feature):
    data = df.copy()

    data["quartile"] = pd.qcut(data[feature], q=4, duplicates="drop")

    data["absolute_error"] = data["residual"].abs()

    overall_mae = data["absolute_error"].mean()

    summary = data.groupby("quartile", observed=True).agg(
        mean_residual=("residual", "mean"),
        mean_absolute_error=("absolute_error", "mean")
    )

    summary["flagged"] = (summary["mean_absolute_error"] > 1.5 * overall_mae)

    return summary

# Check whether error magnitude changes with predicted values
def heteroscedasticity_check(df):
    absolute_error = df["residual"].abs()

    correlation = absolute_error.corr(df["predicted"])

    return correlation

# Identify the predictions with the largest errors
def worst_predictions(df, n=10):
    data = df.copy()

    data["absolute_error"] = data["residual"].abs()

    return data.nlargest(n, "absolute_error")

