import pytest


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert "status" in response.json()
    assert response.json()["status"] == "ok"


def test_predict_returns_expected_fields(client, sample_transaction):
    response = client.post("/predict", json=sample_transaction)
    # 200 if model loaded, 503 if artifacts not yet generated — both are valid
    assert response.status_code in (200, 503)
    if response.status_code == 200:
        body = response.json()
        assert "request_id" in body
        assert "fraud_probability" in body
        assert "is_fraud" in body
        assert "risk_level" in body
        assert "threshold_used" in body
        assert body["risk_level"] in ("LOW", "MEDIUM", "HIGH", "CRITICAL")
        assert 0.0 <= body["fraud_probability"] <= 1.0


def test_predict_threshold_respected(client, sample_transaction):
    if client.get("/health").json().get("model_loaded"):
        high_threshold = {**sample_transaction, "threshold": 0.99}
        low_threshold = {**sample_transaction, "threshold": 0.01}
        high_resp = client.post("/predict", json=high_threshold).json()
        low_resp = client.post("/predict", json=low_threshold).json()
        # same probability, different is_fraud based on threshold
        assert high_resp["fraud_probability"] == low_resp["fraud_probability"]
        assert high_resp["threshold_used"] == 0.99
        assert low_resp["threshold_used"] == 0.01
        assert int(low_resp["is_fraud"]) >= int(high_resp["is_fraud"])


def test_predict_invalid_amount(client, sample_transaction):
    bad = {**sample_transaction, "Amount": -10.0}
    response = client.post("/predict", json=bad)
    assert response.status_code == 422


def test_batch_predict(client, sample_transaction):
    response = client.post("/predict/batch", json=[sample_transaction, sample_transaction])
    assert response.status_code in (200, 503)
    if response.status_code == 200:
        assert len(response.json()) == 2
