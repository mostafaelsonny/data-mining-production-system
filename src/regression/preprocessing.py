import os
import joblib
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from src.contracts import ENERGY_REQUIRED_NUMERIC_FEATURES


TARGET_COLUMN = "Appliances"
DATE_COLUMN = "date"


def extract_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract hour and day_of_week from the date column."""
    df = df.copy()

    if DATE_COLUMN not in df.columns:
        raise ValueError(f"Required column '{DATE_COLUMN}' not found.")

    df[DATE_COLUMN] = pd.to_datetime(df[DATE_COLUMN], errors="coerce")

    if df[DATE_COLUMN].isna().any():
        raise ValueError("Invalid or missing values found in date column.")

    df["hour"] = df[DATE_COLUMN].dt.hour
    df["day_of_week"] = df[DATE_COLUMN].dt.day_of_week

    return df


def prepare_energy_data(
    filepath: str,
    test_ratio: float = 0.2,
    save_preprocessor_path: str = None
):
    """
    Load, engineer temporal features, split chronologically,
    and preprocess energy consumption data.

    Returns:
        X_train_proc, X_test_proc, y_train, y_test,
        preprocessor, feature_names
    """

    if not 0 < test_ratio < 1:
        raise ValueError("test_ratio must be between 0 and 1.")

    df = pd.read_csv(filepath)
    df = df.drop_duplicates().reset_index(drop=True)

    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found.")

    df = extract_temporal_features(df)

    df = df.sort_values(DATE_COLUMN).reset_index(drop=True)

    df = df.drop(columns=[DATE_COLUMN])

    if "lights" in df.columns:
        df = df.drop(columns=["lights"])

    feature_names = ENERGY_REQUIRED_NUMERIC_FEATURES

    missing_features = [
        col for col in feature_names if col not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing required regression features: {missing_features}"
        )

    X = df[feature_names]
    y = df[TARGET_COLUMN]

    split_idx = int(len(df) * (1 - test_ratio))

    if split_idx == 0 or split_idx == len(df):
        raise ValueError("Train/Test split resulted in an empty partition.")

    X_train = X.iloc[:split_idx].copy()
    X_test = X.iloc[split_idx:].copy()

    y_train = y.iloc[:split_idx].copy()
    y_test = y.iloc[split_idx:].copy()

    preprocessor = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)

    if save_preprocessor_path:
        directory = os.path.dirname(save_preprocessor_path)

        if directory:
            os.makedirs(directory, exist_ok=True)

        joblib.dump(preprocessor, save_preprocessor_path)

    return (
        X_train_proc,
        X_test_proc,
        y_train,
        y_test,
        preprocessor,
        feature_names
    )
