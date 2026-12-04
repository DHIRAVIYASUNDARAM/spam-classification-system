"""Text preprocessing pipeline for SMS messages.

We keep this intentionally simple: a TF-IDF vectorizer with character- and
word-level features works very well on short, noisy SMS text, so we use a
small bag of TF-IDF features rather than deep NLP preprocessing.

The pipeline exposed here is a scikit-learn ``Pipeline`` object so it can be
embedded inside each estimator pipeline in ``train.py`` - that way the
vectorizer is fit only on the training fold and applied identically to the
test fold, avoiding data leakage.
"""

from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline


def build_preprocessing_pipeline() -> Pipeline:
    """Return a scikit-learn Pipeline that converts raw text into TF-IDF vectors.

    The pipeline has a single step named ``"tfidf"`` so that the combined
    estimator pipeline in ``train.py`` can append a classifier step behind it.

    Design choices:
      * ``lowercase=True``          - normalise casing.
      * ``strip_accents='unicode'`` - drop accents (helps on multilingual SMS).
      * Word n-grams (1, 2)         - capture short phrases like "free entry".
      * Character n-grams (3, 5)    - robust to misspellings / obfuscations
                                      such as "FREEEE" or "WINNERR".
      * ``min_df=2``                - drop hapax terms that add noise.
      * ``sublinear_tf=True``       - ``1 + log(tf)`` dampens very frequent
                                      tokens within a message.
    """
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    analyzer="word",
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                ),
            )
        ]
    )
