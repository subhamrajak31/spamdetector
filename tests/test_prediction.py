
from pathlib import Path

import pytest

from spamguard.prediction import load_predictor


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "spamdetector_model.joblib"
)


@pytest.fixture(scope="module")
def predictor():
    assert MODEL_PATH.exists(), "Saved model artifact is missing."
    return load_predictor(MODEL_PATH)


def test_model_loads(predictor):
    assert predictor.pipeline is not None
    assert predictor.positive_label == "spam"
    assert predictor.negative_label == "ham"


def test_saved_threshold_is_valid(predictor):
    assert isinstance(predictor.threshold, float)


def test_single_message_prediction(predictor):
    result = predictor.predict(
        "Congratulations! You have won a free prize."
    )

    assert result.label in {"spam", "ham"}
    assert isinstance(result.decision_score, float)


def test_prediction_uses_saved_threshold(predictor):
    result = predictor.predict(
        "Hey, are you coming to college tomorrow?"
    )

    expected = (
        "spam"
        if result.decision_score >= predictor.threshold
        else "ham"
    )

    assert result.label == expected


def test_batch_prediction(predictor):
    messages = [
        "Congratulations! Claim your free prize now.",
        "Hey, are you coming tomorrow?"
    ]

    results = predictor.predict_many(messages)

    assert len(results) == 2

    assert all(
        result.label in {"spam", "ham"}
        for result in results
    )


def test_empty_batch(predictor):
    assert predictor.predict_many([]) == []


@pytest.mark.parametrize(
    ("message", "error"),
    [
        ("", ValueError),
        ("   ", ValueError),
        (None, TypeError),
        (123, TypeError),
    ]
)
def test_invalid_message(predictor, message, error):
    with pytest.raises(error):
        predictor.predict(message)


def test_message_length_validation(predictor):
    long_message = "a" * 10001

    with pytest.raises(ValueError):
        predictor.predict(long_message)


def test_invalid_batch_input(predictor):
    with pytest.raises(TypeError):
        predictor.predict_many("This is not a list")


def test_missing_model_file():
    with pytest.raises(FileNotFoundError):
        load_predictor(PROJECT_ROOT / "models" / "missing.joblib")
