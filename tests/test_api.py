
import pytest

from fastapi.testclient import TestClient
from api import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_root(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["name"] == (
        "CustomerFeedbackAI"
    )


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["models_loaded"] is True


def test_models(client):
    response = client.get("/v1/models")

    assert response.status_code == 200

    data = response.json()

    assert "sentiment" in data
    assert "complaint_type" in data
    assert "priority" in data


def test_analyze(client):
    response = client.post(
        "/v1/analyze",
        json={
            "feedback": "My product arrived damaged."
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert "sentiment" in data
    assert "complaint_type" in data
    assert "priority" in data
    assert "latency_ms" in data


def test_analyze_ann(client):
    response = client.post(
        "/v1/analyze",
        json={
            "feedback": "The delivery was late.",
            "include_ann": True
        }
    )

    assert response.status_code == 200
    assert "ann_priority" in response.json()


@pytest.mark.parametrize("feedback", [
    "",
    "   ",
    "!!!",
    "a" * 5001
])
def test_invalid_feedback(client, feedback):
    response = client.post(
        "/v1/analyze",
        json={"feedback": feedback}
    )

    assert response.status_code == 422


def test_missing_feedback(client):
    response = client.post(
        "/v1/analyze",
        json={}
    )

    assert response.status_code == 422


def test_batch(client):
    response = client.post(
        "/v1/analyze/batch",
        json={
            "feedbacks": [
                "Excellent service.",
                "My order arrived late."
            ]
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total"] == 2
    assert data["successful"] == 2
    assert data["failed"] == 0


def test_partial_batch_failure(client):
    response = client.post(
        "/v1/analyze/batch",
        json={
            "feedbacks": [
                "Excellent service.",
                ""
            ]
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["successful"] == 1
    assert data["failed"] == 1


def test_empty_batch(client):
    response = client.post(
        "/v1/analyze/batch",
        json={"feedbacks": []}
    )

    assert response.status_code == 422


def test_invalid_metadata(client):
    response = client.post(
        "/v1/analyze",
        json={
            "feedback": "Late delivery.",
            "include_ann": True,
            "metadata": {
                "channel": "Phone",
                "customer_type": "Loyal",
                "order_value": -100,
                "days_as_customer": 30
            }
        }
    )

    assert response.status_code == 422
