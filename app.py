"""Streamlit app for the SMS Spam Classifier.

Run with:
    streamlit run app/app.py

The app has three tabs:
    1. Single message  - type an SMS, see spam/ham label + confidence.
    2. Batch CSV        - upload a CSV of messages, run predictions and
                          download the results.
    3. Model comparison - show how Naive Bayes, Logistic Regression and
                          Linear SVM performed on the held-out test set.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Make the ``src`` package importable when the app is launched from the
# ``app/`` directory (``streamlit run app/app.py``).
_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.predict import load_model, predict_batch, predict_single  # noqa: E402

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
METRICS_PATH = _PROJECT_ROOT / "results" / "metrics.json"
MODEL_PATH = _PROJECT_ROOT / "models" / "svm_spam_model.joblib"


# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="SMS Spam Classifier",
    page_icon=":mailbox:",
    layout="wide",
)

st.title("SMS Spam Classifier")
st.caption(
    "TF-IDF + Linear SVM trained on the UCI SMS Spam Collection dataset."
)


# Load the model once and cache it across interactions.
@st.cache_resource
def get_model():
    if not MODEL_PATH.exists():
        return None
    return load_model(MODEL_PATH)


@st.cache_data
def get_metrics() -> dict[str, dict[str, float]] | None:
    if not METRICS_PATH.exists():
        return None
    with open(METRICS_PATH, "r", encoding="utf-8") as fp:
        return json.load(fp)


model = get_model()

# ---------------------------------------------------------------------------
# Tab layout
# ---------------------------------------------------------------------------
tab_single, tab_batch, tab_compare = st.tabs(
    ["Single Message", "Batch CSV", "Model Comparison"]
)


# --- Tab 1: Single message --------------------------------------------------
with tab_single:
    st.subheader("Classify a single SMS")

    if model is None:
        st.warning(
            "Trained model not found. Run `python -m src.train` first to "
            "train and save the Linear SVM model."
        )
    else:
        default_msg = (
            "Congratulations! You've been selected for a $1,000 gift card. "
            "Reply WIN to claim now."
        )
        message = st.text_area(
            "Enter an SMS message:",
            value=default_msg,
            height=120,
            key="single_message_input",
        )

        if st.button("Classify", type="primary"):
            if not message.strip():
                st.error("Please enter a message first.")
            else:
                result = predict_single(message, model=model)
                label = result["label"]
                spam_score = result["spam_score"]
                confidence = result["confidence"]

                if label == "spam":
                    st.error(f"Prediction: SPAM  (confidence {confidence:.1%})")
                else:
                    st.success(f"Prediction: HAM  (confidence {confidence:.1%})")

                # Show the raw spam score on a progress bar for transparency.
                st.write(f"**Spam score:** {spam_score:.4f}")
                st.progress(min(max(spam_score, 0.0), 1.0))


# --- Tab 2: Batch CSV -------------------------------------------------------
with tab_batch:
    st.subheader("Batch classify messages from a CSV file")

    st.markdown(
        "Upload a CSV that contains a column with SMS text. By default the "
        "app looks for a column named **message**; if your file uses a "
        "different name, pick it from the dropdown below."
    )

    if model is None:
        st.warning(
            "Trained model not found. Run `python -m src.train` first."
        )
    else:
        uploaded = st.file_uploader(
            "Upload CSV file",
            type=["csv"],
            key="batch_csv_uploader",
        )

        if uploaded is not None:
            try:
                df = pd.read_csv(uploaded)
            except Exception as exc:  # noqa: BLE001 - we want to show any parse error
                st.error(f"Could not read CSV: {exc}")
                df = None

            if df is not None:
                if df.empty:
                    st.warning("The uploaded CSV has no rows.")
                else:
                    st.write(f"Loaded **{len(df)}** rows. Preview of raw data:")
                    st.dataframe(df.head(5), use_container_width=True)

                    # Pick the column that holds the SMS text.
                    text_col = st.selectbox(
                        "Select the column containing SMS text:",
                        options=list(df.columns),
                        index=0
                        if "message" not in df.columns
                        else list(df.columns).index("message"),
                    )

                    if st.button("Run predictions", type="primary"):
                        messages = df[text_col].fillna("").astype(str).tolist()
                        results = predict_batch(messages, model=model)

                        # Merge the original DataFrame with predictions so the
                        # downloaded CSV retains the user's other columns.
                        output = pd.concat(
                            [df.reset_index(drop=True), results.drop(columns=["message"])],
                            axis=1,
                        )

                        st.success(
                            f"Predicted {len(output)} messages: "
                            f"**{(output['label'] == 'spam').sum()}** spam, "
                            f"**{(output['label'] == 'ham').sum()}** ham."
                        )

                        st.dataframe(output.head(20), use_container_width=True)
                        if len(output) > 20:
                            st.caption(f"Showing first 20 of {len(output)} rows.")

                        # Offer the full result set as a CSV download.
                        st.download_button(
                            label="Download results as CSV",
                            data=output.to_csv(index=False).encode("utf-8"),
                            file_name="spam_predictions.csv",
                            mime="text/csv",
                        )


# --- Tab 3: Model comparison ------------------------------------------------
with tab_compare:
    st.subheader("How the three models compared")

    metrics = get_metrics()
    if metrics is None:
        st.warning(
            "Metrics not found. Run `python -m src.train` to train the "
            "models and generate `results/metrics.json`."
        )
    else:
        st.markdown(
            "Each model was trained on the same TF-IDF features and "
            "evaluated on a stratified 20% held-out test set. Metrics are "
            "computed for the **spam** class (the class we care most about "
            "catching)."
        )

        df_metrics = pd.DataFrame(metrics).T
        df_metrics = df_metrics[
            ["accuracy", "precision", "recall", "f1"]
        ].round(4)

        # Highlight the chosen production model.
        st.dataframe(
            df_metrics.style.highlight_max(axis=0),
            use_container_width=True,
        )

        # Bar chart for an at-a-glance comparison.
        st.bar_chart(df_metrics, use_container_width=True)

        st.markdown("**Notes**")
        st.markdown(
            "- The **Linear SVM** is saved as the project's default model "
            "(`models/svm_spam_model.joblib`) because it offers the best "
            "balance of precision, recall and F1 on this dataset.\n"
            "- Logistic Regression is a very close second and is a good "
            "drop-in replacement if calibrated probabilities are required.\n"
            "- Naive Bayes is the fastest baseline but tends to trade "
            "precision for recall on SMS data."
        )
