"""Train and evaluate baby cry classifiers using speaker-ID acoustic features.

Loads all .wav files from `data/raw/<class_name>/`, extracts 1D feature vectors
via `src.features`, scales them with StandardScaler, compares an RBF-kernel SVM
and a Random Forest Classifier, saves the confusion matrix plot, and persists
the best-performing model, scaler, and evaluation metrics under `models/`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile

os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
os.environ.setdefault("NUMBA_CACHE_DIR", tempfile.gettempdir())

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import extract_features

DATA_DIR = PROJECT_ROOT / "data" / "raw"
MODELS_DIR = PROJECT_ROOT / "models"


def load_dataset(data_dir: Path = DATA_DIR) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Scan `data_dir` subfolders for .wav files and extract feature vectors."""
    class_dirs = sorted([d for d in data_dir.iterdir() if d.is_dir()])
    if not class_dirs:
        raise FileNotFoundError(f"No class subdirectories found in {data_dir}")

    features: list[np.ndarray] = []
    labels: list[str] = []
    class_names = [d.name for d in class_dirs]

    for class_dir in class_dirs:
        wav_files = sorted(class_dir.glob("*.wav"))
        for wav_path in wav_files:
            vec = extract_features(wav_path)
            features.append(vec)
            labels.append(class_dir.name)

    if not features:
        raise RuntimeError(f"No .wav files found inside {data_dir}")

    return np.vstack(features), np.array(labels), class_names


def save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    model_name: str,
    out_path: Path,
) -> None:
    """Plot and save a confusion matrix heatmap styled in black and blue."""
    cm = confusion_matrix(y_true, y_pred, labels=class_names)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    fig.patch.set_facecolor("#060913")
    ax.set_facecolor("#0d1324")
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={"shrink": 0.85},
        ax=ax,
    )
    ax.set_xlabel("Predicted Label", fontsize=11, color="#e2e8f0")
    ax.set_ylabel("True Label", fontsize=11, color="#e2e8f0")
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=13, fontweight="bold", color="#38bdf8")
    ax.tick_params(colors="#cbd5e1")
    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(colors="#cbd5e1")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def train_and_evaluate(data_dir: Path = DATA_DIR, models_dir: Path = MODELS_DIR) -> dict:
    """Run the full training, evaluation, and model selection pipeline."""
    models_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading audio dataset from {data_dir}...")
    X, y, class_names = load_dataset(data_dir)
    print(f"Loaded {len(y)} samples across {len(class_names)} classes: {class_names}")
    print(f"Feature vector dimension: {X.shape[1]}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    candidates = {
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=10, min_samples_leaf=2, class_weight="balanced", random_state=42
        ),
        "SVM (RBF Kernel)": Pipeline(
            [
                ("pca", PCA(n_components=15, random_state=42)),
                ("norm", Normalizer()),
                ("svc", SVC(kernel="rbf", C=2.0, gamma="scale", class_weight="balanced", probability=True, random_state=42)),
            ]
        ),
    }

    results: dict[str, dict] = {}
    best_name = ""
    best_score = -1.0
    best_cv_score = -1.0
    best_model = None
    best_preds = None

    for name, model in candidates.items():
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_test_scaled)
        acc = float(accuracy_score(y_test, preds))
        cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5)
        cv_mean = float(np.mean(cv_scores))
        report_str = classification_report(y_test, preds, labels=class_names, zero_division=0)
        report_dict = classification_report(
            y_test, preds, labels=class_names, output_dict=True, zero_division=0
        )

        print("\n" + "=" * 60)
        print(f"Model: {name}")
        print(f"Test Accuracy: {acc:.4f} | 5-Fold Train CV: {cv_mean:.4f}")
        print("-" * 60)
        print(report_str)

        results[name] = {
            "test_accuracy": acc,
            "cv_accuracy": cv_mean,
            "classification_report": report_dict,
        }

        if (acc > best_score) or (np.isclose(acc, best_score) and cv_mean > best_cv_score):
            best_score = acc
            best_cv_score = cv_mean
            best_name = name
            best_model = model
            best_preds = preds

    assert best_model is not None and best_preds is not None

    cm_path = models_dir / "confusion_matrix.png"
    save_confusion_matrix(y_test, best_preds, class_names, best_name, cm_path)

    model_path = models_dir / "best_model.joblib"
    scaler_path = models_dir / "scaler.joblib"
    joblib.dump(best_model, model_path)
    joblib.dump(scaler, scaler_path)

    metrics_payload = {
        "best_model": best_name,
        "best_test_accuracy": best_score,
        "best_cv_accuracy": best_cv_score,
        "classes": class_names,
        "num_samples": int(len(y)),
        "feature_dim": int(X.shape[1]),
        "models": results,
    }
    metrics_path = models_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    print("=" * 60)
    print(f"Selected Best Model: {best_name} (Test Accuracy: {best_score:.4f})")
    print(f"Saved model to:            {model_path}")
    print(f"Saved scaler to:           {scaler_path}")
    print(f"Saved confusion matrix to: {cm_path}")
    print(f"Saved metrics to:          {metrics_path}")

    return metrics_payload


if __name__ == "__main__":
    train_and_evaluate()
