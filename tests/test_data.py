from pathlib import Path

import pandas as pd
import pytest

from spamguard.data import clean_dataset, load_dataset, stratified_split


def test_load_kaggle_schema(tmp_path: Path):
    path = tmp_path / "spam.csv"
    pd.DataFrame({"v1": ["ham", "spam"], "v2": ["hello", "claim prize"]}).to_csv(path, index=False)
    loaded = load_dataset(path)
    assert list(loaded.columns) == ["label", "message"]
    assert loaded["label"].tolist() == ["ham", "spam"]


def test_load_uci_tsv(tmp_path: Path):
    path = tmp_path / "SMSSpamCollection"
    path.write_text("ham\thello there\nspam\twin cash now\n", encoding="utf-8")
    loaded = load_dataset(path)
    assert loaded["label"].tolist() == ["ham", "spam"]
    assert loaded["message"].tolist() == ["hello there", "win cash now"]


def test_clean_removes_missing_empty_and_duplicates():
    frame = pd.DataFrame({
        "label": ["ham", "ham", "spam", "spam", None, "ham"],
        "message": ["hello", "hello", "offer", "", "missing", None],
    })
    cleaned = clean_dataset(frame)
    assert len(cleaned) == 2
    assert cleaned["label"].tolist() == ["ham", "spam"]


def test_stratified_split_preserves_both_classes():
    frame = pd.DataFrame({
        "label": ["ham"] * 20 + ["spam"] * 10,
        "message": [f"message {i}" for i in range(30)],
    })
    x_train, x_test, y_train, y_test = stratified_split(frame)
    assert len(x_train) + len(x_test) == 30
    assert set(y_train) == {"ham", "spam"}
    assert set(y_test) == {"ham", "spam"}


def test_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        load_dataset("this_file_does_not_exist.csv")
