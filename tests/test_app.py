
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_ROOT / "app.py"


@pytest.fixture
def app():
    assert APP_PATH.exists(), "app.py not found"

    return AppTest.from_file(
        str(APP_PATH),
        default_timeout=30
    )


def test_streamlit_app_starts(app):
    result = app.run()

    assert not result.exception, [
        error.message for error in result.exception
    ]


def test_spam_detection_page(app):
    result = app.run()

    result.radio[0].set_value("Spam Detection").run()

    assert not result.exception
    assert len(result.text_area) == 1


def test_message_prediction(app):
    result = app.run()

    result.text_area[0].set_value(
        "Hey, are you coming to college tomorrow?"
    )

    result.button[0].click().run()

    assert not result.exception

    assert (
        len(result.success) > 0
        or len(result.error) > 0
    )


def test_model_dashboard(app):
    result = app.run()

    result.radio[0].set_value("Model Dashboard").run()

    assert not result.exception
    assert len(result.metric) >= 3


def test_about_page(app):
    result = app.run()

    result.radio[0].set_value("About Project").run()

    assert not result.exception


def test_empty_message_is_handled(app):
    result = app.run()

    result.text_area[0].set_value("")

    result.button[0].click().run()

    assert not result.exception
    assert len(result.warning) > 0
