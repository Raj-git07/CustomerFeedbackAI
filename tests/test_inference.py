
import pytest

from src.inference import get_analyzer


@pytest.fixture(scope="module")
def analyzer():
    return get_analyzer()


def test_model_loading(analyzer):
    assert analyzer.sentiment_model is not None
    assert analyzer.complaint_model is not None
    assert analyzer.priority_model is not None


def test_cached_analyzer():
    assert get_analyzer() is get_analyzer()


def test_single_prediction(analyzer):
    result = analyzer.analyze(
        "My product arrived damaged."
    )

    assert result["sentiment"]["label"] in {
        "Positive", "Negative", "Neutral"
    }

    assert result["priority"]["label"] in {
        "High", "Medium", "Low"
    }

    assert result["complaint_type"]["label"]
    assert result["latency_ms"] >= 0


def test_probability_scores(analyzer):
    result = analyzer.analyze(
        "Excellent customer service."
    )

    for task in [
        "sentiment",
        "complaint_type",
        "priority"
    ]:
        prediction = result[task]

        if prediction["confidence"] is not None:
            assert 0 <= prediction["confidence"] <= 1

            assert sum(
                prediction["probabilities"].values()
            ) == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize("text", [
    "",
    "   ",
    "!!!",
    None,
    123
])
def test_invalid_feedback(analyzer, text):
    with pytest.raises(ValueError):
        analyzer.analyze(text)


def test_long_feedback(analyzer):
    with pytest.raises(ValueError):
        analyzer.analyze("a" * 5001)


def test_batch_prediction(analyzer):
    results = analyzer.analyze_batch([
        "Excellent service.",
        "My order arrived late.",
        "I was charged twice."
    ])

    assert len(results) == 3
    assert all(
        item["error"] is None
        for item in results
    )


def test_batch_invalid_row(analyzer):
    results = analyzer.analyze_batch([
        "Excellent service.",
        ""
    ])

    assert results[0]["error"] is None
    assert results[1]["error"] is not None


def test_empty_batch(analyzer):
    with pytest.raises(ValueError):
        analyzer.analyze_batch([])


def test_large_batch(analyzer):
    with pytest.raises(ValueError):
        analyzer.analyze_batch(
            ["Feedback"] * 1001
        )


def test_text_ann(analyzer):
    result = analyzer.analyze(
        "The product stopped working.",
        include_ann=True
    )

    ann = result["ann_priority"]

    assert ann["label"] in {
        "High", "Medium", "Low"
    }

    assert 0 <= ann["confidence"] <= 1
    assert ann["model"] == "Text-only ANN"


def test_combined_ann(analyzer):
    result = analyzer.analyze(
        "My order arrived late.",
        include_ann=True,
        metadata={
            "channel": "Phone",
            "customer_type": "Loyal",
            "order_value": 250.0,
            "days_as_customer": 365
        }
    )

    assert result["ann_priority"]["model"] == (
        "Combined ANN"
    )


def test_invalid_metadata(analyzer):
    with pytest.raises(ValueError):
        analyzer.predict_ann(
            "My order arrived late.",
            metadata={"channel": "Phone"}
        )
