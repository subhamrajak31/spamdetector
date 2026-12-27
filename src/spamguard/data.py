"""Dataset loading, schema normalization, cleaning, and splitting."""
from __future__ import annotations

from pathlib import Path
from typing import Union

import pandas as pd
from sklearn.model_selection import train_test_split

PathLike = Union[str, Path]


def _read_source(path: PathLike) -> pd.DataFrame:
    """Read the common Kaggle CSV format or original UCI TSV format."""
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(
            f"Dataset not found: {source}. Put the downloaded file in data/raw/ "
            "and update the path passed to load_dataset()."
        )

    # Kaggle's popular copy is a UTF-8/Latin-1 CSV with v1/v2 columns.
    try:
        frame = pd.read_csv(source, encoding="utf-8-sig")
    except UnicodeDecodeError:
        frame = pd.read_csv(source, encoding="latin-1")

    # The original UCI file is tab-separated and has no header. A default CSV
    # read may see it as one column, so detect and read it explicitly.
    normalized_columns = {str(c).strip().lower() for c in frame.columns}
    has_known_schema = bool(
        {"v1", "v2"}.issubset(normalized_columns)
        or {"label", "message"}.issubset(normalized_columns)
        or {"category", "message"}.issubset(normalized_columns)
    )
    if not has_known_schema and frame.shape[1] == 1:
        try:
            tsv = pd.read_csv(
                source,
                sep="\t",
                header=None,
                names=["label", "message"],
                encoding="utf-8",
            )
            if tsv.shape[1] == 2:
                return tsv
        except (UnicodeDecodeError, pd.errors.ParserError):
            tsv = pd.read_csv(
                source,
                sep="\t",
                header=None,
                names=["label", "message"],
                encoding="latin-1",
            )
            return tsv

    return frame


def load_dataset(path: PathLike) -> pd.DataFrame:
    """Load data and return exactly two columns: label and message.

    Accepted schemas:
      * Kaggle: v1 (label), v2 (message)
      * Generic CSV: label/message or category/message
      * Original UCI: tab-separated, no header

    Missing rows and duplicates are intentionally preserved here for EDA.
    Use clean_dataset() after inspecting data quality.
    """
    frame = _read_source(path)
    lookup = {str(c).strip().lower(): c for c in frame.columns}

    if "v1" in lookup and "v2" in lookup:
        label_col, message_col = lookup["v1"], lookup["v2"]
    elif "label" in lookup and "message" in lookup:
        label_col, message_col = lookup["label"], lookup["message"]
    elif "category" in lookup and "message" in lookup:
        label_col, message_col = lookup["category"], lookup["message"]
    else:
        # A two-column, no-header UCI TSV may have been read with inferred
        # headers in unusual pandas versions. Re-read it without a header.
        source = Path(path)
        frame = pd.read_csv(
            source, sep="\t", header=None, names=["label", "message"],
            encoding="latin-1"
        )
        label_col, message_col = "label", "message"

    result = frame[[label_col, message_col]].copy()
    result.columns = ["label", "message"]
    result["label"] = result["label"].astype("string").str.strip().str.lower()
    result["message"] = result["message"].astype("string")

    # Normalize common label spellings, while rejecting unknown classes.
    result["label"] = result["label"].replace(
        {"not spam": "ham", "legitimate": "ham", "1": "spam", "0": "ham"}
    )
    result = result[result["label"].isin(["ham", "spam"])].copy()
    return result.reset_index(drop=True)


def clean_dataset(frame: pd.DataFrame) -> pd.DataFrame:
    """Remove missing/empty messages and exact duplicate label-message rows."""
    required = {"label", "message"}
    if not required.issubset(frame.columns):
        raise ValueError("Input must contain 'label' and 'message' columns.")

    cleaned = frame[["label", "message"]].copy()
    cleaned = cleaned.dropna(subset=["label", "message"])
    cleaned["label"] = cleaned["label"].astype(str).str.strip().str.lower()
    cleaned["message"] = cleaned["message"].astype(str).str.strip()
    cleaned = cleaned[cleaned["label"].isin(["ham", "spam"])]
    cleaned = cleaned[cleaned["message"].ne("")]
    cleaned = cleaned.drop_duplicates(subset=["label", "message"])
    return cleaned.reset_index(drop=True)


def stratified_split(
    frame: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = 42,
):
    """Split messages and labels while preserving the class ratio."""
    cleaned = clean_dataset(frame)
    if cleaned["label"].nunique() != 2:
        raise ValueError("The dataset must contain both ham and spam classes.")
    return train_test_split(
        cleaned["message"],
        cleaned["label"],
        test_size=test_size,
        random_state=random_state,
        stratify=cleaned["label"],
    )
