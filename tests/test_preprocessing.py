from spamguard.preprocessing import normalize_text, normalize_messages
from spamguard.vectorization import make_text_pipeline


def test_normalization_replaces_urls_emails_numbers_and_lowercases():
    text = normalize_text("WIN at https://example.com! Mail A@b.com; code 123")
    assert "urltoken" in text
    assert "emailtoken" in text
    assert "numbertoken" in text
    assert "win" in text


def test_normalization_keeps_negation():
    assert "not" in normalize_text("This is NOT good")


def test_normalize_messages_accepts_series_like_iterable():
    assert normalize_messages(["HELLO", "World"]) == ["hello", "world"]


def test_vectorization_pipeline_fits_and_transforms():
    texts = ["free cash now", "hello friend", "free prize now", "hello there"]
    pipeline = make_text_pipeline("tfidf", (1, 2), normalize=True)
    matrix = pipeline.fit_transform(texts)
    assert matrix.shape[0] == 4
    assert matrix.shape[1] > 0
