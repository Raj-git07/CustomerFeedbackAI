
from src.preprocessing import clean_text


def test_lowercase():
    assert clean_text("GOOD PRODUCT") == "good product"


def test_whitespace():
    assert clean_text("  good   product  ") == (
        "good product"
    )


def test_html_removal():
    assert clean_text("<p>Good product</p>") == (
        "good product"
    )


def test_url_removal():
    assert clean_text(
        "Visit https://example.com now"
    ) == "visit now"


def test_punctuation_removal():
    assert clean_text("Good product!!!") == (
        "good product"
    )


def test_negation_preservation():
    assert clean_text("Not a good product") == (
        "not a good product"
    )


def test_empty_text():
    assert clean_text("") == ""


def test_numbers_preserved():
    assert clean_text("Order 123 arrived") == (
        "order 123 arrived"
    )


def test_idempotent_cleaning():
    text = "  GOOD product!!! "

    assert clean_text(clean_text(text)) == (
        clean_text(text)
    )
