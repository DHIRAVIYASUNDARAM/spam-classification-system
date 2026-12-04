"""Train, compare and save SMS spam classifiers.

This script trains three linear / probabilistic classifiers on the UCI SMS
Spam Collection dataset and compares them on a held-out test set:

    1. Multinomial Naive Bayes       - classic text-classification baseline.
    2. Logistic Regression           - strong, interpretable linear model.
    3. Linear Support Vector Machine - best raw accuracy on this dataset.

For each model we print accuracy, precision, recall and F1 (spam-weighted),
plus a confusion matrix. We then save the **Linear SVM** model to
``models/svm_spam_model.joblib`` - it is the project's default production
model - and write a JSON summary of all metrics to ``results/metrics.json``
so the Streamlit app can display the comparison.

Usage:
    python -m src.train
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .data_loader import load_data
from .preprocessing import build_preprocessing_pipeline

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = _PROJECT_ROOT / "models"
RESULTS_DIR = _PROJECT_ROOT / "results"
METRICS_PATH = RESULTS_DIR / "metrics.json"
BEST_MODEL_PATH = MODELS_DIR / "svm_spam_model.joblib"

# Fixed random state so results are reproducible run-to-run.
RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# Model definitions
# ---------------------------------------------------------------------------
def build_model_candidates() -> dict[str, Pipeline]:
    """Return a dict mapping model name -> scikit-learn Pipeline.

    Each pipeline is ``preprocessing -> classifier`` so that the TF-IDF
    vectorizer is fit only on the training fold inside cross-validation /
    train-test split, preventing data leakage.
    """
    candidates: dict[str, Pipeline] = {}

    # 1. Multinomial Naive Bayes - works directly on the non-negative
    #    TF-IDF weights and is the textbook spam-filtering baseline.
    candidates["Naive Bayes"] = Pipeline(
        steps=[
            *build_preprocessing_pipeline().steps,
            ("clf", MultinomialNB()),
        ]
    )

    # 2. Logistic Regression - L2 regularised, liblinear solver is well
    #    suited to small / wide text data.
    candidates["Logistic Regression"] = Pipeline(
        steps=[
            *build_preprocessing_pipeline().steps,
            (
                "clf",
                LogisticRegression(
                    solver="liblinear",
                    C=1.0,
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    # 3. Linear SVM - ``LinearSVC`` with ``dual=False`` is fast on datasets
    #    where n_samples > n_features. ``class_weight='balanced'`` keeps the
    #    model honest given the ~13% spam prior.
    candidates["Linear SVM"] = Pipeline(
        steps=[
            *build_preprocessing_pipeline().steps,
            (
                "clf",
                LinearSVC(
                    C=1.0,
                    class_weight="balanced",
                    dual=False,
                    max_iter=1000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    return candidates


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------
def _compute_metrics(y_true, y_pred) -> dict[str, float]:
    """Return the spam-class metrics we care about for the comparison table."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        # pos_label="spam" -> metrics focus on detecting spam.
        "precision": float(precision_score(y_true, y_pred, pos_label="spam")),
        "recall": float(recall_score(y_true, y_pred, pos_label="spam")),
        "f1": float(f1_score(y_true, y_pred, pos_label="spam")),
    }


def _print_report(name: str, y_true, y_pred) -> None:
    """Pretty-print a single model's results to the console."""
    print(f"\n{'=' * 60}")
    print(f"  {name}")
    print(f"{'=' * 60}")
    print(classification_report(y_true, y_pred, digits=4))
    cm = confusion_matrix(y_true, y_pred, labels=["ham", "spam"])
    print("Confusion matrix  (rows = true, cols = pred, labels: ham, spam):")
    print(cm)


# ---------------------------------------------------------------------------
# Main training routine
# ---------------------------------------------------------------------------
def train_and_evaluate() -> dict[str, dict[str, float]]:
    """Run the full train / evaluate / save flow.

    Returns
    -------
    dict
        ``{model_name: {"accuracy":..., "precision":..., "recall":..., "f1":...}}``
        - also written to ``results/metrics.json``.
    """
    # 1. Load and split the data.
    df = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        df["message"],
        df["label"],
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=df["label"],
    )
    print(
        f"Dataset: {len(df)} messages "
        f"({(df['label'] == 'spam').sum()} spam, {(df['label'] == 'ham').sum()} ham)"
    )
    print(
        f"Train: {len(X_train)} messages | Test: {len(X_test)} messages "
        f"(test spam prior: {(y_test == 'spam').mean():.2%})"
    )

    # 2. Train, evaluate and collect metrics for each candidate.
    metrics_summary: dict[str, dict[str, float]] = {}
    best_pipeline: Pipeline | None = None
    best_name = "Linear SVM"  # we explicitly select SVM as the production model

    for name, pipeline in build_model_candidates().items():
        print(f"\nTraining {name} ...")
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        _print_report(name, y_test, y_pred)
        metrics_summary[name] = _compute_metrics(y_test, y_pred)

        if name == best_name:
            best_pipeline = pipeline

    # 3. Print a side-by-side comparison table.
    print(f"\n{'=' * 60}")
    print("  Model comparison (spam-class metrics)")
    print(f"{'=' * 60}")
    comparison = pd.DataFrame(metrics_summary).T
    print(comparison.round(4).to_string())

    # 4. Persist the best model (Linear SVM) and the metrics summary.
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if best_pipeline is None:
        raise RuntimeError("Linear SVM pipeline was not trained - check model names.")
    joblib.dump(best_pipeline, BEST_MODEL_PATH)
    print(f"\nSaved best model ({best_name}) -> {BEST_MODEL_PATH}")

    with open(METRICS_PATH, "w", encoding="utf-8") as fp:
        json.dump(metrics_summary, fp, indent=2)
    print(f"Saved metrics summary -> {METRICS_PATH}")

    return metrics_summary


if __name__ == "__main__":
    train_and_evaluate()
