from __future__ import annotations

import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

DATA_PATH = os.path.join("ml_data", "synthetic_rotor_data.csv")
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

TARGET_COLUMNS = [
    "balance_state",
    "unbalance_type",
]


def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def train_models_for_target(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: list[str]
):
    X = df[feature_cols]
    y = df[target_col]

    # Shared fair split for all models
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # -----------------------------
    # Random Forest
    # -----------------------------
    rf_model = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        random_state=42,
        n_jobs=-1
    )
    rf_model.fit(X_train, y_train)
    rf_pred = rf_model.predict(X_test)
    rf_acc = accuracy_score(y_test, rf_pred)
    if target_col == "balance_state":
        save_confusion_matrix(y_test, rf_pred, rf_model.classes_, "confusion_balance.png")

    print("\n--- Random Forest Results ---")
    print("Split: 80/20")
    print(f"Accuracy: {rf_acc:.4f}")
    print(classification_report(y_test, rf_pred))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, rf_pred))

    # -----------------------------
    # Logistic Regression
    # -----------------------------
    lr_model = LogisticRegression(max_iter=1000)
    lr_model.fit(X_train, y_train)
    lr_pred = lr_model.predict(X_test)
    lr_acc = accuracy_score(y_test, lr_pred)

    print("\n--- Logistic Regression Results ---")
    print("Split: 80/20")
    print(f"Accuracy: {lr_acc:.4f}")
    print(classification_report(y_test, lr_pred))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, lr_pred))

    # -----------------------------
    # SVM
    # -----------------------------
    svm_model = SVC(kernel="rbf", probability=True, random_state=42)
    svm_model.fit(X_train, y_train)
    svm_pred = svm_model.predict(X_test)
    svm_acc = accuracy_score(y_test, svm_pred)

    print("\n--- SVM Results ---")
    print("Split: 80/20")
    print(f"Accuracy: {svm_acc:.4f}")
    print(classification_report(y_test, svm_pred))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, svm_pred))

    # -----------------------------
    # XGBoost
    # -----------------------------
    label_encoder = LabelEncoder()
    y_train_xgb = label_encoder.fit_transform(y_train)
    y_test_xgb = label_encoder.transform(y_test)

    xgb_model = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.1,
        subsample=1.0,
        colsample_bytree=1.0,
        objective="multi:softprob" if len(label_encoder.classes_) > 2 else "binary:logistic",
        eval_metric="mlogloss" if len(label_encoder.classes_) > 2 else "logloss",
        random_state=42
    )

    xgb_model.fit(X_train, y_train_xgb)
    xgb_pred_encoded = xgb_model.predict(X_test)
    xgb_pred = label_encoder.inverse_transform(xgb_pred_encoded.astype(int))
    xgb_acc = accuracy_score(y_test, xgb_pred)
    if target_col == "unbalance_type":
        save_confusion_matrix(y_test, xgb_pred, sorted(y.unique()), "confusion_unbalance.png")

    print("\n--- XGBoost Results ---")
    print("Split: 80/20")
    print(f"Accuracy: {xgb_acc:.4f}")
    print(classification_report(y_test, xgb_pred))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, xgb_pred))

    return (
        rf_model, rf_acc,
        lr_model, lr_acc,
        svm_model, svm_acc,
        xgb_model, xgb_acc
    )

def print_feature_importance(
    model: RandomForestClassifier,
    feature_cols: list[str],
    top_n: int = 8
) -> None:
    importance_pairs = list(zip(feature_cols, model.feature_importances_))
    importance_pairs.sort(key=lambda x: x[1], reverse=True)

    print("\nTop Feature Importances:")
    for name, score in importance_pairs[:top_n]:
        print(f"{name:<18} {score:.4f}")


def save_model(model, output_path: str) -> None:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    joblib.dump(model, output_path)


def main() -> None:
    df = load_data(DATA_PATH)

    print(f"Loaded dataset with shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")

    for target in TARGET_COLUMNS:
        rf_model, rf_acc, lr_model, lr_acc, svm_model, svm_acc, xgb_model, xgb_acc = train_models_for_target(df, target, FEATURE_COLUMNS)

        print(f"\nSummary for {target}:")
        print(f"Random Forest Accuracy (80/20): {rf_acc:.4f}")
        print(f"Logistic Regression Accuracy (80/20): {lr_acc:.4f}")
        print(f"SVM Accuracy (80/20): {svm_acc:.4f}")
        print(f"XGBoost Accuracy (80/20): {xgb_acc:.4f}")

        print_feature_importance(rf_model, FEATURE_COLUMNS, top_n=8)

        rf_output_path = os.path.join(MODEL_DIR, f"rf_{target}_model.pkl")
        save_model(rf_model, rf_output_path)
        print(f"\nSaved Random Forest model to: {rf_output_path}")

        lr_output_path = os.path.join(MODEL_DIR, f"lr_{target}_model.pkl")
        save_model(lr_model, lr_output_path)
        print(f"Saved Logistic Regression model to: {lr_output_path}")

        svm_output_path = os.path.join(MODEL_DIR, f"svm_{target}_model.pkl")
        save_model(svm_model, svm_output_path)
        print(f"Saved SVM model to: {svm_output_path}")

        xgb_output_path = os.path.join(MODEL_DIR, f"xgb_{target}_model.pkl")
        save_model(xgb_model, xgb_output_path)
        print(f"Saved XGBoost model to: {xgb_output_path}")

def save_confusion_matrix(y_test, y_pred, labels, filename):
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(f"static/{filename}")
    plt.close()

if __name__ == "__main__":
    main()