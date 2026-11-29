"""Metrics and diagnostic plots for a serialized energy pipeline."""

import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score
from src.regression.preprocessing import extract_temporal_features

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUTPUT_DIR = os.path.join(ROOT, "results", "regression")


def evaluate_regression(pipeline_path: str, X_test, y_test):
    pipeline = joblib.load(pipeline_path)
    X_test = pd.DataFrame(X_test)
    columns = getattr(pipeline, "feature_columns_", None)
    # Keep raw CSV evaluation consistent with training: derive temporal
    # fields, remove the raw timestamp and the excluded `lights` column.
    if "date" in X_test.columns:
        X_test = extract_temporal_features(X_test)
        X_test = X_test.drop(columns=["date", "lights"], errors="ignore")
    if columns is not None:
        X_test = X_test.reindex(columns=columns)
    y_pred = pipeline.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    rmse = float(np.sqrt(mse))
    r2 = r2_score(y_test, y_pred)
    metrics = {"MSE": float(mse), "RMSE": rmse, "R2": float(r2)}
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    pd.DataFrame([metrics]).to_csv(os.path.join(OUTPUT_DIR, "regression_metrics.csv"), index=False)

    actual = np.asarray(y_test, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    low = float(min(actual.min(), predicted.min()))
    high = float(max(actual.max(), predicted.max()))
    plt.figure(figsize=(7, 6))
    plt.scatter(actual, predicted, alpha=0.3, color="royalblue", edgecolors="k", s=20)
    plt.plot([low, high], [low, high], "r--", lw=2, label="Perfect Fit")
    plt.xlabel("Actual Energy Consumption (Wh)")
    plt.ylabel("Predicted Energy Consumption (Wh)")
    plt.title(f"Actual vs. Predicted Energy (R² = {r2:.3f})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "actual_vs_predicted.png"), dpi=160, bbox_inches="tight")
    plt.close()

    residuals = actual - predicted
    plt.figure(figsize=(7, 4))
    plt.scatter(predicted, residuals, alpha=0.3, color="crimson", edgecolors="k", s=20)
    plt.axhline(0, color="black", linestyle="--", lw=1.5)
    plt.xlabel("Predicted Energy Consumption (Wh)")
    plt.ylabel("Residuals (Actual - Predicted)")
    plt.title("Residual Analysis Plot")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "residual_plot.png"), dpi=160, bbox_inches="tight")
    plt.close()
    return metrics
