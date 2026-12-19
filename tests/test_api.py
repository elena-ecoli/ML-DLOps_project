import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import app


@pytest.fixture
def valid_payload():
    return {
        "latitude": 51.51, "longitude": -0.13, "accommodates": 2,
        "bathrooms": 1.0, "bedrooms": 1.0, "beds": 1.0,
        "minimum_nights": 2.0, "neighbourhood_cleansed": "Camden",
        "property_type": "Entire rental unit", "room_type": "Entire home/apt",
    }


@pytest.fixture
def client(monkeypatch, model_path):
    # Lifespan загружает временный pkl, без Docker и настоящего артефакта.
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    with TestClient(app) as test_client:
        yield test_client


def test_predict(client, valid_payload, trained_pipeline):
    response = client.post("/predict", json=valid_payload)
    assert response.status_code == 200
    expected = round(float(trained_pipeline.predict(pd.DataFrame([valid_payload]))[0]), 2)
    assert response.json() == {"predicted_price": expected}


def test_predict_missing_optional_fields(client, valid_payload):
    for key in ["bathrooms", "bedrooms", "beds"]:
        valid_payload.pop(key)
    response = client.post("/predict", json=valid_payload)
    assert response.status_code == 200
    assert response.json()["predicted_price"] > 0


@pytest.mark.parametrize("field", ["latitude", "room_type", "accommodates"])
def test_predict_invalid_request(client, valid_payload, field):
    valid_payload.pop(field)
    response = client.post("/predict", json=valid_payload)
    assert response.status_code == 422
