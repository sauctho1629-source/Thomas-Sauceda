from __future__ import annotations

import os
import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt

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

DATA_PATH = os.path.join("ml_data", "synthetic_rotor_data.csv")
MODEL_PATH = os.path.join("ml_data", "models", "xgb_unbalance_type_model.pkl")
OUTPUT_PATH = os.path.join("static", "shap_beeswarm.png")


def main() -> None:
    # Load dataset and keep only the feature columns
    df = pd.read_csv(DATA_PATH)
    X = df[FEATURE_COLUMNS]

    # Load the best model (XGBoost for unbalance_type)
    model = joblib.load(MODEL_PATH)

    # Use a manageable sample so the plot generates faster
    X_sample = X.sample(n=min(500, len(X)), random_state=42)

    # Build SHAP explainer
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_sample)

    # For multiclass XGBoost, shap_values.values is usually:
    # (n_samples, n_features, n_classes)
    # We select one class for the beeswarm plot.
    #
    # Based on your label setup:
    # 0 = couple
    # 1 = dynamic
    # 2 = quasi_static
    # 3 = static
    #
    # We will use class 2: quasi_static
    class_index = 2

    plt.figure(figsize=(10, 6))
    shap.plots.beeswarm(shap_values[:, :, class_index], max_display=8, show=False)
    plt.title("SHAP Beeswarm Plot - XGBoost (Unbalance Type: quasi_static)")
    plt.tight_layout()
    plt.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved SHAP beeswarm plot to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()