"""
train_model.py
---------------
Loads data/isl_dataset.csv, trains and compares four classifiers
(Random Forest, SVM, KNN, MLP), evaluates them, and saves the best
model + label encoder to models/.

Usage:
    python train_model.py
"""

import os
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

DATA_PATH = "data/isl_dataset.csv"
MODELS_DIR = "models"
RANDOM_STATE = 42


def load_data():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"{DATA_PATH} not found. Run data_collection.py first."
        )
    df = pd.read_csv(DATA_PATH)
    feature_cols = [c for c in df.columns if c not in ("label", "participant")]
    X = df[feature_cols].values
    y = df["label"].values
    return X, y, feature_cols


def build_candidates():
    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=200, max_depth=None, random_state=RANDOM_STATE
        ),
        "SVM": SVC(kernel="rbf", C=10, gamma="scale",
                    probability=True, random_state=RANDOM_STATE),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "MLP": MLPClassifier(
            hidden_layer_sizes=(128, 64), max_iter=500,
            random_state=RANDOM_STATE
        ),
    }


def evaluate(name, model, X_test, y_test, label_encoder, out_dir):
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    print(f"\n--- {name} ---")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(classification_report(
        y_test, y_pred, target_names=label_encoder.classes_, zero_division=0
    ))

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=label_encoder.classes_,
                yticklabels=label_encoder.classes_)
    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"confusion_matrix_{name}.png"))
    plt.close()

    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)

    X, y_raw, feature_cols = load_data()
    print(f"Loaded {len(X)} samples across {len(set(y_raw))} classes.")

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.1, stratify=y_train,
        random_state=RANDOM_STATE
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    candidates = build_candidates()
    results = {}
    trained_models = {}

    for name, model in candidates.items():
        model.fit(X_train_s, y_train)
        val_acc = accuracy_score(y_val, model.predict(X_val_s))
        print(f"{name} validation accuracy: {val_acc:.4f}")
        results[name] = evaluate(name, model, X_test_s, y_test,
                                  label_encoder, MODELS_DIR)
        trained_models[name] = model

    best_name = max(results, key=lambda n: results[n]["f1"])
    best_model = trained_models[best_name]
    print(f"\nBest model: {best_name} (F1={results[best_name]['f1']:.4f})")

    joblib.dump(best_model, os.path.join(MODELS_DIR, "best_model.joblib"))
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.joblib"))
    joblib.dump(label_encoder, os.path.join(MODELS_DIR, "label_encoder.joblib"))

    with open(os.path.join(MODELS_DIR, "metrics.json"), "w") as f:
        json.dump({
            "best_model": best_name,
            "results": results,
            "feature_columns": feature_cols,
        }, f, indent=2)

    print(f"\nSaved best_model.joblib, scaler.joblib, label_encoder.joblib "
          f"and metrics.json to {MODELS_DIR}/")


if __name__ == "__main__":
    main()
