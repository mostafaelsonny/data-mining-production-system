"""
tests/test_integration.py
=========================
INT-01: End-to-End System Integration, Artifact Verification,
Anti-Leakage Audit & Edge-Case Testing across all 3 Data Mining tasks.
"""

import ast
import json
from pathlib import Path

import pandas as pd
import pytest

from src.association.recommendations import recommend_products
from src.classification.model import predict_churn
from src.classification.predict import predict_new_customer
from src.contracts import (
    validate_churn_output,
    validate_energy_output,
    validate_recommendation_output,
)
from src.regression.model import predict_energy
from src.regression.predict import predict_new_energy

ROOT = Path(__file__).resolve().parent.parent


def test_all_production_artifacts_and_visualizations_exist():
    """Verify every required rubric deliverable (models, metrics CSVs, and plots) exists."""
    required_files = [
        # Models
        "models/classification/churn_pipeline.pkl",
        "models/regression/energy_pipeline.pkl",
        "models/association/association_rules.csv",
        # Metrics & Comparisons
        "results/classification/classification_metrics.csv",
        "results/classification/model_comparison.csv",
        "results/regression/regression_metrics.csv",
        "results/regression/model_comparison.csv",
        "results/association/algorithm_comparison.csv",
        # Visualizations (Predicted vs Actual + Supporting)
        "results/classification/confusion_matrix.png",
        "results/classification/roc_curve.png",
        "results/classification/predicted_vs_actual.png",
        "results/classification/feature_importance.png",
        "results/classification/churn_distribution.png",
        "results/regression/actual_vs_predicted.png",
        "results/regression/residual_plot.png",
        "results/regression/correlation_heatmap.png",
        "results/regression/energy_time_series.png",
        "results/association/rules_scatter_plot.png",
        "results/association/algorithm_comparison.png",
        "results/association/top_10_products.png",
    ]
    missing = [rel for rel in required_files if not (ROOT / rel).exists()]
    assert not missing, f"Missing required deliverables: {missing}"


def test_all_six_notebooks_valid_and_executed():
    """Verify all 6 notebooks have valid Python syntax and saved execution outputs."""
    notebooks = [
        "notebooks/01_classification_eda.ipynb",
        "notebooks/02_classification_models.ipynb",
        "notebooks/03_regression_eda.ipynb",
        "notebooks/04_regression_models.ipynb",
        "notebooks/05_association_eda.ipynb",
        "notebooks/06_association_rules.ipynb",
    ]
    for rel in notebooks:
        nb_path = ROOT / rel
        assert nb_path.exists(), f"Missing notebook: {rel}"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        assert len(code_cells) > 0, f"Notebook has no code cells: {rel}"
        executed = [
            c for c in code_cells
            if c.get("execution_count") is not None or c.get("outputs")
        ]
        assert len(executed) == len(code_cells), (
            f"Notebook {rel} has unexecuted cells ({len(executed)}/{len(code_cells)})"
        )
        for idx, cell in enumerate(code_cells, 1):
            src_lines = [
                line for line in "".join(cell.get("source", [])).splitlines()
                if not line.strip().startswith(("%", "!"))
            ]
            ast.parse("\n".join(src_lines), filename=f"{rel}#cell{idx}")


def test_classification_end_to_end_live_inference():
    """End-to-end test of serialized Telco Churn pipeline and contract compliance."""
    sample = {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 5,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 95.5,
        "TotalCharges": 477.5,
    }
    res_primary = predict_churn(sample)
    assert validate_churn_output(res_primary) is True
    assert "Mock" not in res_primary["model_used"]
    assert 0.0 <= res_primary["churn_probability"] <= 1.0

    res_compat = predict_new_customer(sample)
    assert validate_churn_output(res_compat) is True


def test_regression_end_to_end_live_inference_and_non_negative_edge_case():
    """End-to-end test of serialized Energy pipeline and non-negative clamp."""
    sample = {
        "T1": 20.0, "RH_1": 40.0, "T2": 19.0, "RH_2": 39.0, "T3": 21.0, "RH_3": 40.0,
        "T4": 19.5, "RH_4": 38.0, "T5": 18.5, "RH_5": 42.0, "T6": 6.0, "RH_6": 75.0,
        "T7": 18.0, "RH_7": 34.0, "T8": 20.5, "RH_8": 41.0, "T9": 19.0, "RH_9": 37.0,
        "T_out": 6.5, "Press_mm_hg": 745.0, "RH_out": 80.0, "Windspeed": 3.5,
        "Visibility": 35.0, "Tdewpoint": 4.0, "rv1": 20.0, "rv2": 20.0,
        "hour": 18, "day_of_week": 2,
    }
    res_primary = predict_energy(sample)
    assert validate_energy_output(res_primary) is True
    assert "Mock" not in res_primary["model_used"]
    assert "not trained" not in res_primary["model_used"]
    assert res_primary["predicted_energy_Wh"] >= 0.0

    res_compat = predict_new_energy(sample)
    assert res_compat["predicted_energy_Wh"] >= 0.0
    assert res_compat["unit"] == "Watt-hour (Wh)"

    # Extreme low edge case must still clamp cleanly at >= 0.0 Wh
    extreme_low = dict(sample, T1=5.0, T2=5.0, T3=5.0, hour=3)
    res_low = predict_energy(extreme_low)
    assert res_low["predicted_energy_Wh"] >= 0.0


def test_association_end_to_end_rule_ranking_and_edge_cases():
    """End-to-end test of mined rules, lift sorting, cart exclusion, empty cart, and fallback."""
    rules_df = pd.read_csv(ROOT / "models/association/association_rules.csv")
    for col in ("support", "confidence", "lift", "antecedents_str", "consequents_str"):
        assert col in rules_df.columns
    assert len(rules_df) > 0

    # 1. Known item returns rule-based recommendations sorted by (lift, confidence)
    cart = ["WHITE HANGING HEART T-LIGHT HOLDER"]
    recs = recommend_products(cart, top_n=5)
    assert validate_recommendation_output(recs) is True
    assert len(recs) > 0
    assert all(r["recommended_item"] not in cart for r in recs)
    keys = [(r["lift"], r["confidence"]) for r in recs]
    assert keys == sorted(keys, reverse=True)

    # 2. Empty cart returns empty list cleanly
    assert recommend_products([], top_n=5) == []

    # 3. Unknown / rare item triggers popularity fallback without crashing
    fallback = recommend_products(["NONEXISTENT ULTRA RARE PRODUCT XYZ"], top_n=3)
    assert validate_recommendation_output(fallback) is True
    assert len(fallback) == 3
    assert fallback[0]["based_on_rule"] == "Top popularity fallback"
