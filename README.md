# spam-classification-system

SMS spam classifier benchmarking Naive Bayes, Logistic Regression, and Linear SVM on the UCI SMS Spam dataset, with Python text preprocessing pipelines and a multi-tab Streamlit app for single-message and batch CSV predictions.

## Overview

Unwanted promotional and phishing SMS messages degrade user experience and create real security risks. This project builds an end-to-end machine learning workflow for SMS spam detection (`SPAM` vs. `HAM`), comparing classical text classification models and exposing them through an interactive Streamlit interface.

In experiments on the UCI SMS Spam Collection dataset, **Linear SVM** achieved the strongest overall performance and serves as the primary model in the application.

## Key Features

* **Model Benchmarking:** Trains and evaluates **Naive Bayes**, **Logistic Regression**, and **Linear SVM** on the UCI SMS Spam dataset, comparing their performance in a dedicated **Model Comparison** view.
* **Text Preprocessing Pipelines:** Modular Python preprocessing and feature extraction pipelines for cleaning raw SMS text and transforming messages for vectorization and classification.
* **Multi-Tab Streamlit Web App:**
  * **Single Message:** Enter any SMS text to get a `SPAM` / `HAM` prediction, confidence percentage, numeric spam score, and visual probability bar.
  * **Batch CSV:** Upload a CSV file of messages to run bulk spam classification and inspect/export results.
  * **Model Comparison:** Compare evaluation metrics across Naive Bayes, Logistic Regression, and Linear SVM.

## App Preview

The Streamlit interface provides real-time scoring for individual messages alongside batch CSV processing and model benchmarking:

* **Single Message Tab:** Displays the classification label, confidence score (e.g., `Prediction: SPAM (confidence 74.6%)`), and continuous spam score (`0.7464`) with a progress bar.
* **Batch CSV Tab:** Supports multi-row CSV classification for bulk screening.
* **Model Comparison Tab:** Summarizes comparative results across the benchmarked classifiers.

## Project Structure

Adjust the paths below to match your repository layout:

```text
spam-classification-system/
├── app.py                  # Multi-tab Streamlit application
├── preprocessing.py        # Text cleaning and feature pipeline utilities
├── train.py                # Model training and evaluation scripts
├── models/                 # Saved vectorizers and trained classifiers
├── data/                   # UCI SMS Spam dataset and sample CSVs
├── requirements.txt        # Python dependencies
└── README.md
```

## Getting Started

### 1. Clone the repository

```bash
git clone [https://github.com/DHIRAVIYASUNDARAM/spam-classification-system.git](https://github.com/DHIRAVIYASUNDARAM/spam-classification-system.git)
cd spam-classification-system
```

### 2. Create and activate a virtual environment

Using `venv`:

```bash
python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit app

```bash
streamlit run app.py
```

## Usage

1. **Single Message:** Open the **Single Message** tab, paste or type an SMS message (such as a promotional or prize-claim alert), and click **Classify** to view the prediction, confidence score, and spam score.
2. **Batch CSV:** Switch to the **Batch CSV** tab and upload a `.csv` file containing SMS messages to classify rows in batch.
3. **Model Comparison:** Open the **Model Comparison** tab to review how Naive Bayes, Logistic Regression, and Linear SVM compare on the dataset.

## Dataset & Models

* **Dataset:** [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)
* **Models Compared:** Naive Bayes, Logistic Regression, and Linear SVM (with Linear SVM selected as the top-performing classifier)

## Future Improvements

* Add confusion matrices, precision/recall/F1 charts, and ROC curves inside the **Model Comparison** tab.
* Include downloadable batch prediction CSV output with probability/spam scores per row.
* Add unit tests for the text preprocessing pipeline and batch CSV parser.
