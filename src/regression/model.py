"""Train, compare, serialize, and serve energy regression models."""

import argparse
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src.contracts import validate_energy_input, validate_energy_output
from src.regression.preprocessing import prepare_energy_data

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODEL_PATH = os.path.join(ROOT, "models", "regression", "energy_pipeline.pkl")
COMPARISON_PATH = os.path.join(ROOT, "results", "regression", "model_comparison.csv")


def _tune(estimator, param_distributions, X, y):
    """Small chronological search that avoids random CV leakage."""
    search = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=param_distributions,
        n_iter=4,
        scoring="neg_root_mean_squared_error",
        cv=TimeSeriesSplit(n_splits=3),
        random_state=42,
        n_jobs=1,
        refit=True,
    )
    search.fit(X, y)
    return search.best_estimator_, search.best_params_


def train_and_compare_regression(data_path: str):
    X_train, X_test, y_train, y_test, preprocessor, feature_names = prepare_energy_data(data_path)
    if len(X_train) < 8:
        raise ValueError("At least 8 training rows are required for three-fold time-series tuning")

    rf, rf_params = _tune(
        RandomForestRegressor(random_state=42, n_jobs=-1),
        {"n_estimators": [100, 200, 300], "max_depth": [8, 12, None],
         "min_samples_leaf": [1, 2, 4], "max_features": [0.7, 1.0]},
        X_train, y_train,
    )
    xgb, xgb_params = _tune(
        XGBRegressor(random_state=42, n_jobs=1, objective="reg:squarederror", verbosity=0),
        {"n_estimators": [100, 150, 250], "learning_rate": [0.03, 0.05, 0.1],
         "max_depth": [3, 5, 7], "subsample": [0.8, 1.0],
         "colsample_bytree": [0.8, 1.0]},
        X_train, y_train,
    )
    models = {
        "Linear Regression": (LinearRegression(), {}),
        "Random Forest Regressor": (rf, rf_params),
        "XGBoost Regressor": (xgb, xgb_params),
    }

    results = []
    best_name, best_r2, best_regressor = None, -float("inf"), None
    for name, (regressor, params) in models.items():
        regressor.fit(X_train, y_train)
        predictions = regressor.predict(X_test)
        mse = mean_squared_error(y_test, predictions)
        r2 = r2_score(y_test, predictions)
        results.append({"Model": name, "MSE": mse, "RMSE": float(np.sqrt(mse)),
                        "R2": r2, "Best Params": str(params)})
        print(f"{name} -> RMSE: {np.sqrt(mse):.2f} Wh | R2: {r2:.4f}")
        if r2 > best_r2:
            best_name, best_r2, best_regressor = name, r2, regressor

    # This pipeline accepts raw feature frames (including a raw `date` column).
    full_pipeline = Pipeline([("preprocessor", preprocessor), ("regressor", best_regressor)])
    full_pipeline.feature_columns_ = feature_names
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    os.makedirs(os.path.dirname(COMPARISON_PATH), exist_ok=True)
    joblib.dump(full_pipeline, MODEL_PATH)
    pd.DataFrame(results).to_csv(COMPARISON_PATH, index=False)
    print(f"Saved champion {best_name} (R2={best_r2:.4f}) to {MODEL_PATH}")
    return full_pipeline, pd.DataFrame(results)


def _align_features(frame: pd.DataFrame, columns) -> pd.DataFrame:
    """Match inference columns to training order; absent optional sensors impute."""
    return frame.reindex(columns=columns)


def predict_energy(features: dict) -> dict:
    validated = validate_energy_input(features)
    if os.path.exists(MODEL_PATH):
        pipeline = joblib.load(MODEL_PATH)
        frame = _align_features(pd.DataFrame([validated]), pipeline.feature_columns_)
        prediction = pipeline.predict(frame)[0]
        model_name = type(pipeline.named_steps["regressor"]).__name__
    else:
        hour = float(validated["hour"])
        prediction = max(20.0, 50.0 + float(validated["T1"]) * 1.5 + (25.0 if 17 <= hour <= 21 else 5.0))
        model_name = "Baseline Empirical (Model not trained)"
    result = {"predicted_energy_Wh": round(max(0.0, float(prediction)), 2),
              "unit": "Watt-hour (Wh)", "model_used": model_name}
    validate_energy_output(result)
    return result


def main():
    parser = argparse.ArgumentParser(description="Train and compare energy regression models")
    parser.add_argument("data", nargs="?", default=os.path.join(ROOT, "datasets", "regression", "raw_energy_data.csv"),
                        help="CSV containing Appliances and predictor columns")
    args = parser.parse_args()
    train_and_compare_regression(args.data)


if __name__ == "__main__":
    main()
