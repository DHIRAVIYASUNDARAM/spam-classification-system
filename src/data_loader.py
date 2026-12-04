"""Data loader for the UCI SMS Spam Collection dataset.

The dataset is a single tab-separated file where each line is:

    <label>\t<message>

with <label> being either "ham" (legitimate) or "spam".

It is distributed as a zip archive from the UCI Machine Learning Repository:
    https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip

This module is responsible ONLY for fetching the raw archive and turning it
into a clean ``pandas.DataFrame`` with two columns: ``label`` and ``message``.
Text cleaning happens later, in ``preprocessing.py``.
"""

from __future__ import annotations

import os
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

# Public URL for the zipped dataset.
DATASET_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "00228/smsspamcollection.zip"
)

# File name inside the zip archive (the zip contains a single file).
ARCHIVE_MEMBER = "SMSSpamCollection"

# Default location for the extracted dataset. Resolve relative to the project
# root so it works no matter where the script is run from.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = _PROJECT_ROOT / "data"
DEFAULT_DATA_FILE = DEFAULT_DATA_DIR / ARCHIVE_MEMBER


def download_data(data_dir: str | os.PathLike = DEFAULT_DATA_DIR) -> Path:
    """Download and extract the SMS Spam Collection dataset.

    Parameters
    ----------
    data_dir:
        Directory where the dataset should be stored. Created if missing.

    Returns
    -------
    Path
        Path to the extracted ``SMSSpamCollection`` text file.
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    target_file = data_dir / ARCHIVE_MEMBER
    if target_file.exists():
        # Already downloaded - avoid re-fetching on every run.
        return target_file

    zip_path = data_dir / "smsspamcollection.zip"
    print(f"Downloading dataset from {DATASET_URL} ...")
    urllib.request.urlretrieve(DATASET_URL, zip_path)

    print(f"Extracting archive to {data_dir} ...")
    with zipfile.ZipFile(zip_path, "r") as archive:
        archive.extract(ARCHIVE_MEMBER, path=data_dir)

    # The zip is no longer needed once extracted.
    zip_path.unlink(missing_ok=True)
    return target_file


def load_data(data_path: str | os.PathLike | None = None) -> pd.DataFrame:
    """Load the SMS Spam dataset into a DataFrame.

    Parameters
    ----------
    data_path:
        Optional explicit path to the ``SMSSpamCollection`` file. If ``None``
        the dataset is downloaded into ``data/`` automatically.

    Returns
    -------
    pandas.DataFrame
        Columns:
            - ``label``    : "ham" or "spam"
            - ``message``  : the raw SMS text
    """
    if data_path is None:
        data_path = download_data()
    else:
        data_path = Path(data_path)

    # The file is tab-separated with no header. ``on_bad_lines='skip'`` guards
    # against the occasional malformed line in older copies of the dataset.
    df = pd.read_csv(
        data_path,
        sep="\t",
        header=None,
        names=["label", "message"],
        encoding="utf-8",
        on_bad_lines="skip",
    )

    # Drop any rows that lost their label/message during parsing.
    df = df.dropna(subset=["label", "message"]).reset_index(drop=True)

    # Normalise labels to lower case just in case.
    df["label"] = df["label"].str.lower().str.strip()
    return df


if __name__ == "__main__":
    # Quick smoke test: python -m src.data_loader
    df = load_data()
    print(f"Loaded {len(df)} messages")
    print(df["label"].value_counts())
    print("\nFirst 3 rows:")
    print(df.head(3).to_string())
