from __future__ import annotations

import os
import joblib
import pandas as pd


MODEL_DIR = os.path.join("ml_data", "models")

FEATURE_COLUMNS = [
    "rpm",
    "plane1_amp",
    "plane1_phase",
    "plane2_amp",
    "plane2_phase",
    "trial_mass",
    "trial_angle",
    "trial_radius",
]


def load_models(model_type: str) -> dict:
    if model_type == "rf":
        models = {
            "balance_state": joblib.load(os.path.join(MODEL_DIR, "rf_balance_state_model.pkl")),
            "unbalance_type": joblib.load(os.path.join(MODEL_DIR, "rf_unbalance_type_model.pkl")),
        }
    elif model_type == "lr":
        models = {
            "balance_state": joblib.load(os.path.join(MODEL_DIR, "lr_balance_state_model.pkl")),
            "unbalance_type": joblib.load(os.path.join(MODEL_DIR, "lr_unbalance_type_model.pkl")),
        }
    elif model_type == "svm":
        models = {
            "balance_state": joblib.load(os.path.join(MODEL_DIR, "svm_balance_state_model.pkl")),
            "unbalance_type": joblib.load(os.path.join(MODEL_DIR, "svm_unbalance_type_model.pkl")),
        }
    elif model_type == "xgb":
        models = {
            "balance_state": joblib.load(os.path.join(MODEL_DIR, "xgb_balance_state_model.pkl")),
            "unbalance_type": joblib.load(os.path.join(MODEL_DIR, "xgb_unbalance_type_model.pkl")),
        }
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    return models


def predict_case(case_data: dict, model_type: str = "rf") -> dict:
    models = load_models(model_type)

    row_df = pd.DataFrame([case_data], columns=FEATURE_COLUMNS)

    balance_pred = models["balance_state"].predict(row_df)[0]
    unbalance_pred = models["unbalance_type"].predict(row_df)[0]

    # Decode XGBoost numeric predictions back to labels
    if model_type == "xgb":
        balance_map = {
            0: "balanced",
            1: "imbalanced"
        }

        unbalance_map = {
            0: "couple",
            1: "dynamic",
            2: "quasi_static",
            3: "static"
        }

        balance_pred = balance_map[int(balance_pred)]
        unbalance_pred = unbalance_map[int(unbalance_pred)]
    else:
        balance_pred = str(balance_pred)
        unbalance_pred = str(unbalance_pred)

    predictions = {
        "balance_state": balance_pred,
        "unbalance_type": unbalance_pred,
    }

    probabilities = {}
    for key, model in models.items():
        if hasattr(model, "predict_proba"):
            class_probs = model.predict_proba(row_df)[0]
            best_idx = int(class_probs.argmax())
            probabilities[f"{key}_confidence"] = float(round(float(class_probs[best_idx]), 4))

    predictions.update(probabilities)
    return predictions


def main() -> None:
    sample_case = {
        "rpm": 2961.8,
        "plane1_amp": 8.27,
        "plane1_phase": 113.93,
        "plane2_amp": 5.76,
        "plane2_phase": 236.82,
        "trial_mass": 7.6,
        "trial_angle": 45.0,
        "trial_radius": 2.25,
    }

    result = predict_case(sample_case)

    print("\nPrediction Results")
    print("-" * 40)
    for key, value in result.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()