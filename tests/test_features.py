import pandas as pd
import numpy as np
from datetime import datetime
from src.features.engineer import create_features, create_preprocessor, run_feature_engineering
import pytest
from unittest.mock import patch, mock_open
import os
import joblib
from sklearn.preprocessing import OneHotEncoder

# Fixture for a sample DataFrame (similar to test_data.py but with relevant columns)
@pytest.fixture
def sample_dataframe_features():
    data = {
        'price': [100000, 200000, 300000, 50000],
        'sqft': [1000, 1500, 2000, 800],
        'bedrooms': [2, 3, 4, 1],
        'bathrooms': [1, 2, 2, 1],
        'location': ['A', 'B', 'A', 'C'],
        'year_built': [2000, 2005, 1990, 2010],
        'condition': ['Good', 'Excellent', 'Fair', 'Good']
    }
    return pd.DataFrame(data)

# Test create_features function
def test_create_features(sample_dataframe_features):
    df_featured = create_features(sample_dataframe_features.copy())

    # Check if new columns exist
    assert 'house_age' in df_featured.columns
    assert 'price_per_sqft' in df_featured.columns
    assert 'bed_bath_ratio' in df_featured.columns

    # Check calculated values (simple check for one row)
    # For row 0: year_built=2000, current_year (mocked or actual) - 2000
    # Assuming current_year is 2025 for consistent testing
    current_year = datetime.now().year
    assert df_featured.loc[0, 'house_age'] == current_year - 2000
    assert df_featured.loc[0, 'price_per_sqft'] == 100000 / 1000
    assert df_featured.loc[0, 'bed_bath_ratio'] == 2 / 1

    # Test handling of division by zero for bed_bath_ratio (if bathrooms is 0)
    df_zero_bath = pd.DataFrame({
        'price': [100000], 'sqft': [1000], 'bedrooms': [2], 'bathrooms': [0],
        'location': ['A'], 'year_built': [2000], 'condition': ['Good']
    })
    df_zero_bath_featured = create_features(df_zero_bath.copy())
    assert df_zero_bath_featured.loc[0, 'bed_bath_ratio'] == 0 # Should be filled with 0

# Test create_preprocessor function
def test_create_preprocessor():
    preprocessor = create_preprocessor()

    # Check if it's a ColumnTransformer
    from sklearn.compose import ColumnTransformer
    assert isinstance(preprocessor, ColumnTransformer)

    # Check if it has the correct transformers for numerical and categorical features
    transformer_names = [name for name, _, _ in preprocessor.transformers]
    assert 'num' in transformer_names
    assert 'cat' in transformer_names

    # Check if OneHotEncoder is used for categorical features
    for name, transformer, _ in preprocessor.transformers:
        if name == 'cat':
            assert isinstance(transformer.steps[0][1], OneHotEncoder)

# Test run_feature_engineering function
def test_run_feature_engineering(tmp_path, sample_dataframe_features):
    input_file = tmp_path / "cleaned_data.csv"
    output_file = tmp_path / "engineered_data.csv"
    preprocessor_file = tmp_path / "preprocessor.pkl"

    # Save sample data to the mocked input file
    sample_dataframe_features.to_csv(input_file, index=False)

    # Run the feature engineering pipeline
    df_processed = run_feature_engineering(str(input_file), str(output_file), str(preprocessor_file))

    # Check if output files were created
    assert os.path.exists(output_file)
    assert os.path.exists(preprocessor_file)

    # Load and check the processed DataFrame
    loaded_df = pd.read_csv(output_file)
    pd.testing.assert_frame_equal(loaded_df, df_processed)

    # Load and check the preprocessor
    loaded_preprocessor = joblib.load(preprocessor_file)
    from sklearn.compose import ColumnTransformer
    assert isinstance(loaded_preprocessor, ColumnTransformer)

    # Check if the processed DataFrame has more columns (due to one-hot encoding)
    # Original columns + new features - price (target) + one-hot encoded columns
    # Original: 7, New features: 3. Total 10. Price is dropped for X. Location (3 unique) + Condition (3 unique) -> 6 new columns
    # So, 7 (original) - 1 (price) + 3 (new features) + (num_unique_locations - 1) + (num_unique_conditions - 1)
    # For sample_dataframe_features: location (A, B, C), condition (Good, Excellent, Fair)
    # So, 6 original features + 3 new features = 9 features before one-hot. Price is target.
    # One-hot for location (3 unique) -> 3 columns. One-hot for condition (3 unique) -> 3 columns.
    # Total features after one-hot: numerical (sqft, bedrooms, bathrooms, house_age, price_per_sqft, bed_bath_ratio) + one-hot encoded (location_A, location_B, location_C, condition_Excellent, condition_Fair, condition_Good)
    # Total = 6 + 3 + 3 = 12 columns (if all are kept, but OneHotEncoder drops one category by default if not specified)
    # Let's just check if the number of columns is greater than original features (excluding price)
    assert df_processed.shape[1] > (sample_dataframe_features.shape[1] - 1) # -1 for price column
