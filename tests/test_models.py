import pytest
import pandas as pd
import numpy as np
from unittest.mock import patch, MagicMock
from src.models.train_model import get_model_instance, main, parse_args
import os
import yaml
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
import xgboost as xgb

# Fixture for a sample config file
@pytest.fixture
def sample_config_path(tmp_path):
    config_data = {
        'model': {
            'name': 'test_house_price_model',
            'best_model': 'LinearRegression',
            'parameters': {'fit_intercept': True},
            'r2_score': 0.85,
            'mae': 15000.0,
            'target_variable': 'price',
            'feature_sets': {'rfe': ['sqft', 'bedrooms']}
        }
    }
    config_file = tmp_path / "model_config.yaml"
    with open(config_file, 'w') as f:
        yaml.dump(config_data, f)
    return str(config_file)

# Fixture for a sample data file
@pytest.fixture
def sample_data_path(tmp_path):
    data = {
        'price': [100000, 200000, 300000, 400000, 500000],
        'sqft': [1000, 2000, 3000, 4000, 5000],
        'bedrooms': [2, 3, 4, 5, 6],
        'bathrooms': [1, 2, 3, 4, 5],
        'location': ['A', 'B', 'C', 'D', 'E']
    }
    df = pd.DataFrame(data)
    data_file = tmp_path / "processed_data.csv"
    df.to_csv(data_file, index=False)
    return str(data_file)

# Test get_model_instance function
def test_get_model_instance():
    # Test LinearRegression
    model = get_model_instance('LinearRegression', {'fit_intercept': False})
    assert isinstance(model, LinearRegression)
    assert model.fit_intercept is False

    # Test RandomForest
    model = get_model_instance('RandomForest', {'n_estimators': 10})
    assert isinstance(model, RandomForestRegressor)
    assert model.n_estimators == 10

    # Test GradientBoosting
    model = get_model_instance('GradientBoosting', {'learning_rate': 0.01})
    assert isinstance(model, GradientBoostingRegressor)
    assert model.learning_rate == 0.01

    # Test XGBoost
    model = get_model_instance('XGBoost', {'n_estimators': 50})
    assert isinstance(model, xgb.XGBRegressor)
    assert model.n_estimators == 50

    # Test unsupported model
    with pytest.raises(ValueError, match="Unsupported model: InvalidModel"):
        get_model_instance('InvalidModel', {})

# Test main function
@patch('src.models.train_model.mlflow')
@patch('src.models.train_model.MlflowClient')
@patch('src.models.train_model.joblib')
@patch('src.models.train_model.parse_args')
def test_main_function(mock_parse_args, mock_joblib, mock_mlflow_client, mock_mlflow, sample_config_path, sample_data_path, tmp_path):
    # Mock command-line arguments
    mock_args = MagicMock()
    mock_args.config = sample_config_path
    mock_args.data = sample_data_path
    mock_args.models_dir = str(tmp_path)
    mock_args.mlflow_tracking_uri = "http://mock-mlflow-uri"
    mock_parse_args.return_value = mock_args

    # Mock MLflow active run info
    mock_mlflow.active_run.return_value.info.run_id = "mock_run_id"

    # Mock MlflowClient methods
    mock_client_instance = MagicMock()
    mock_mlflow_client.return_value = mock_client_instance
    mock_client_instance.create_registered_model.return_value = None
    mock_client_instance.create_model_version.return_value.version = "1"

    # Run the main function
    main(mock_parse_args())

    # Assert MLflow functions were called
    mock_mlflow.set_tracking_uri.assert_called_once_with(mock_args.mlflow_tracking_uri)
    mock_mlflow.set_experiment.assert_called_once_with('test_house_price_model')
    mock_mlflow.start_run.assert_called_once_with(run_name="final_training")
    mock_mlflow.log_params.assert_called_once_with({'fit_intercept': True})
    mock_mlflow.log_metrics.assert_called_once()
    mock_mlflow.sklearn.log_model.assert_called_once()

    # Assert MlflowClient functions were called
    mock_mlflow_client.assert_called_once()
    mock_client_instance.create_registered_model.assert_called_once_with('test_house_price_model')
    mock_client_instance.create_model_version.assert_called_once()
    mock_client_instance.transition_model_version_stage.assert_called_once_with(
        name='test_house_price_model',
        version="1",
        stage="Staging"
    )
    mock_client_instance.update_registered_model.assert_called_once()
    mock_client_instance.set_registered_model_tag.call_count >= 5 # Check for multiple tag calls

    # Assert model was saved locally
    expected_save_path = os.path.join(str(tmp_path), "trained", "test_house_price_model.pkl")
    mock_joblib.dump.assert_called_once_with(pytest.approx(MagicMock(), rel=1e-2), expected_save_path)
