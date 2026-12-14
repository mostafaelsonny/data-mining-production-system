"""Compatibility entry point for new energy predictions."""

from src.regression.model import predict_energy


def predict_new_energy(input_dict: dict) -> dict:
    return {
        key: value for key, value in predict_energy(input_dict).items()
        if key in ("predicted_energy_Wh", "unit")
    }
