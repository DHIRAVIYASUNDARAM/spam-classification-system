"""Inference helpers shared by the Streamlit app and any external caller.

The saved artifact is a full scikit-learn ``Pipeline`` (TF-IDF + classifier),
so prediction is a single ``predict`` / ``predict_proba`` call on raw text.

``LinearSVC`` does not expose ``predict_proba`` natively, so for a
"confidence score" we use ``LinearSVC.decision_function`` and squash it
through a sigmoid into the [0, 1] range. The score is then interpreted as
the model's confidence that the message is spam.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = _PROJECT_ROOT / "models" / "svm_spam_model.joblib"


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid."""
    x = np.asarray(x, dtype=float)
    pos = x >= 0
    out = np.empty_like(x, dtype=float)
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    exp_x = np.exp(x[~pos])
    out[~pos] = exp_x / (1.0 + exp_x)
    return out


def load_model(model_path: str | Path = DEFAULT_MODEL_PATH):
    """Load the saved spam-classification pipeline from disk."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Model not found at {path}.\n"
            "Run `python -m src.train` first to train and save the model."
        )
    return joblib.load(path)


def _score_messages(model, messages: list[str]) -> tuple[list[str], np.ndarray]:
    """Return ``(predicted_labels, spam_confidence_scores)`` for a list of SMS."""
    messages = list(messages)
    labels = model.predict(messages)

    # Prefer predict_proba when the underlying estimator supports it
    # (e.g. Logistic Regression / Naive Bayes). Fall back to decision_function
    # for LinearSVC, squashed through a sigmoid.
    if hasattr(model, "predict_proba"):
        classes = list(model.classes_)
        spam_index = classes.index("spam")
        scores = model.predict_proba(messages)[:, spam_index]
    elif hasattr(model, "decision_function"):
        scores = _sigmoid(model.decision_function(messages))
    else:
        # No confidence signal available - default to 0/1 hard score.
        scores = (labels == "spam").astype(float)

    return list(labels), scores


def predict_single(message: str, model=None) -> dict[str, float | str]:
    """Predict the label and confidence for a single SMS.

    Parameters
    ----------
    message:
        Raw SMS text.
    model:
        Optional pre-loaded model. If ``None`` the default saved model is
        loaded from disk.

    Returns
    -------
    dict
        ``{"label": "spam"|"ham", "spam_score": float, "confidence": float}``
        where ``confidence`` is the score associated with the predicted label.
    """
    if model is None:
        model = load_model()

    labels, scores = _score_messages(model, [message])
    label = labels[0]
    spam_score = float(scores[0])
    confidence = spam_score if label == "spam" else 1.0 - spam_score
    return {
        "label": label,
        "spam_score": round(spam_score, 4),
        "confidence": round(float(confidence), 4),
    }


def predict_batch(messages: list[str], model=None) -> pd.DataFrame:
    """Predict labels and confidence for a list of SMS messages.

    Returns a DataFrame with columns:
        ``message``, ``label``, ``spam_score``, ``confidence``
    """
    if model is None:
        model = load_model()

    labels, scores = _score_messages(model, messages)
    confidence = np.where(np.array(labels) == "spam", scores, 1.0 - scores)

    return pd.DataFrame(
        {
            "message": messages,
            "label": labels,
            "spam_score": np.round(scores, 4),
            "confidence": np.round(confidence, 4),
        }
    )


if __name__ == "__main__":
    # Quick smoke test: python -m src.predict
    demo_messages = [
        "Congratulations! You've won a $1,000 Walmart gift card. Go to http://bit.ly/xyz to claim now.",
        "Hey are we still on for dinner tonight?",
        "URGENT: Your account has been suspended. Reply with your PIN to reactivate.",
        "See you at the game on Sunday, bring snacks.",
    ]
    results = predict_batch(demo_messages)
    print(results.to_string())
