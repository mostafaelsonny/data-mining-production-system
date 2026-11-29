
import numpy as np
import pandas as pd
import pytest

from src.regression.preprocessing import (
    extract_temporal_features,
    prepare_energy_data,
)
from src.contracts import ENERGY_REQUIRED_NUMERIC_FEATURES


@pytest.fixture
def sample_energy_data(tmp_path):
    """Create a small chronological energy dataset for testing."""

    rows = []

    for i in range(10):
        row = {
            # Different days ensure day_of_week has varying values
            "date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=i, hours=i),
            "Appliances": 50 + i * 10,
            "lights": i,
        }

        for j, feature in enumerate(ENERGY_REQUIRED_NUMERIC_FEATURES):
            if feature == "hour":
                row[feature] = i % 24
            elif feature == "day_of_week":
                # This value is recalculated from date by the pipeline
                row[feature] = i % 7
            else:
                row[feature] = float(i + j + 1)

        rows.append(row)

    filepath = tmp_path / "energy.csv"
    pd.DataFrame(rows).to_csv(filepath, index=False)

    return str(filepath)


def test_extract_temporal_features():
    df = pd.DataFrame({
        "date": [
            "2016-01-11 17:00:00",
            "2016-01-12 09:30:00",
        ]
    })

    result = extract_temporal_features(df)

    assert "hour" in result.columns
    assert "day_of_week" in result.columns

    assert result["hour"].tolist() == [17, 9]
    assert result["day_of_week"].tolist() == [0, 1]

    # Original dataframe should remain unchanged
    assert "hour" not in df.columns
    assert "day_of_week" not in df.columns


def test_extract_temporal_features_missing_date():
    df = pd.DataFrame({"Appliances": [100]})

    with pytest.raises(ValueError, match="date"):
        extract_temporal_features(df)


def test_extract_temporal_features_invalid_date():
    df = pd.DataFrame({"date": ["invalid-date"]})

    with pytest.raises(ValueError, match="Invalid or missing"):
        extract_temporal_features(df)


def test_prepare_energy_data_shapes(sample_energy_data):
    result = prepare_energy_data(sample_energy_data)

    X_train, X_test, y_train, y_test, preprocessor, features = result

    assert X_train.shape == (8, 28)
    assert X_test.shape == (2, 28)

    assert len(y_train) == 8
    assert len(y_test) == 2

    assert features == ENERGY_REQUIRED_NUMERIC_FEATURES


def test_prepare_energy_data_scaling(sample_energy_data):
    X_train, X_test, y_train, y_test, preprocessor, features = (
        prepare_energy_data(sample_energy_data)
    )

    # Training data should have mean approximately zero
    assert np.allclose(X_train.mean(axis=0), 0, atol=1e-8)

    # Training data should have standard deviation approximately one
    assert np.allclose(X_train.std(axis=0), 1, atol=1e-8)

    # No missing values after preprocessing
    assert not np.isnan(X_train).any()
    assert not np.isnan(X_test).any()


def test_scaler_fitted_on_training_data_only(sample_energy_data):
    X_train, X_test, y_train, y_test, preprocessor, features = (
        prepare_energy_data(sample_energy_data)
    )

    scaler = preprocessor.named_steps["scaler"]
    imputer = preprocessor.named_steps["imputer"]

    df = pd.read_csv(sample_energy_data)
    df = extract_temporal_features(df)
    df = df.sort_values("date").reset_index(drop=True)
    df = df.drop(columns=["date", "lights"])

    raw_X_train = df[ENERGY_REQUIRED_NUMERIC_FEATURES].iloc[:8]

    imputed_train = imputer.transform(raw_X_train)

    assert np.allclose(
        scaler.mean_,
        imputed_train.mean(axis=0)
    )

    assert np.allclose(
        scaler.var_,
        imputed_train.var(axis=0)
    )


def test_prepare_energy_data_invalid_test_ratio(sample_energy_data):
    with pytest.raises(ValueError, match="test_ratio"):
        prepare_energy_data(sample_energy_data, test_ratio=1.5)


def test_prepare_energy_data_missing_target(tmp_path):
    filepath = tmp_path / "missing_target.csv"

    pd.DataFrame({
        "date": ["2024-01-01 10:00:00"],
    }).to_csv(filepath, index=False)

    with pytest.raises(ValueError, match="Target column"):
        prepare_energy_data(str(filepath))


def test_prepare_energy_data_missing_features(tmp_path):
    filepath = tmp_path / "missing_features.csv"

    df = pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=5, freq="h"),
        "Appliances": [10, 20, 30, 40, 50],
    })

    df.to_csv(filepath, index=False)

    with pytest.raises(ValueError, match="Missing required regression features"):
        prepare_energy_data(str(filepath))

def test_chronological_train_test_split(sample_energy_data):
    (
        X_train,
        X_test,
        y_train,
        y_test,
        preprocessor,
        features
    ) = prepare_energy_data(sample_energy_data)

    df = pd.read_csv(sample_energy_data)
    df = extract_temporal_features(df)
    df = df.sort_values("date").reset_index(drop=True)

    split_idx = int(len(df) * 0.8)

    train_last_date = df.iloc[split_idx - 1]["date"]
    test_first_date = df.iloc[split_idx]["date"]

    assert train_last_date < test_first_date