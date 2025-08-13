import pytest
from fastapi.testclient import TestClient
from src.api.main import app
from unittest.mock import patch, MagicMock
import pandas as pd
import numpy as np

# Create a TestClient for your FastAPI app
client = TestClient(app)

# Fixture to mock the model and preprocessor loading
@pytest.fixture(scope="module", autouse=True)
def mock_model_and_preprocessor():
    with patch('src.api.inference.joblib.load') as mock_joblib_load:
        # Mock the preprocessor
        mock_preprocessor = MagicMock()
        mock_preprocessor.transform.return_value = np.array([[1.0, 2.0, 3.0]]) # Example transformed features

        # Mock the model
        mock_model = MagicMock()
        mock_model.predict.return_value = np.array([123456.78]) # Example predicted price

        # Configure joblib.load to return our mocks based on path
        def side_effect(path):
            if "model" in path:
                return mock_model
            elif "preprocessor" in path:
                return mock_preprocessor
            return None

        mock_joblib_load.side_effect = side_effect
        yield

# Test the health check endpoint
def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy", "model_loaded": True}

# Test the prediction endpoint
def test_predict_endpoint():
    request_payload = {
        "sqft": 2000.0,
        "bedrooms": 3,
        "bathrooms": 2.5,
        "location": "suburban",
        "year_built": 2000,
        "condition": "Good"
    }
    response = client.post("/predict", json=request_payload)
    assert response.status_code == 200
    response_data = response.json()
    assert "predicted_price" in response_data
    assert "confidence_interval" in response_data
    assert "features_importance" in response_data
    assert "prediction_time" in response_data
    assert response_data["predicted_price"] == 123456.78 # Based on mock
    assert response_data["confidence_interval"] == [111111.10, 135802.46] # Based on mock and 10% range

# Test the batch prediction endpoint
def test_batch_predict_endpoint():
    request_payload = [
        {
            "sqft": 2000.0,
            "bedrooms": 3,
            "bathrooms": 2.5,
            "location": "suburban",
            "year_built": 2000,
            "condition": "Good"
        },
        {
            "sqft": 1500.0,
            "bedrooms": 2,
            "bathrooms": 1.5,
            "location": "urban",
            "year_built": 1990,
            "condition": "Fair"
        }
    ]
    response = client.post("/batch-predict", json=request_payload)
    assert response.status_code == 200
    response_data = response.json()
    assert isinstance(response_data, list)
    assert len(response_data) == 2
    assert response_data[0] == 123456.78 # Based on mock
    assert response_data[1] == 123456.78 # Based on mock

# Test prediction with invalid input (e.g., negative sqft)
def test_predict_invalid_input():
    request_payload = {
        "sqft": -100.0, # Invalid
        "bedrooms": 3,
        "bathrooms": 2.5,
        "location": "suburban",
        "year_built": 2000,
        "condition": "Good"
    }
    response = client.post("/predict", json=request_payload)
    assert response.status_code == 422 # Unprocessable Entity due to Pydantic validation
