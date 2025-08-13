import pandas as pd
import numpy as np
from src.data.run_processing import load_data, clean_data, process_data
import pytest
from unittest.mock import patch, mock_open
import os

# Fixture for a sample DataFrame
@pytest.fixture
def sample_dataframe():
    data = {
        'price': [100000, 200000, 300000, 1000000, 50000, np.nan],
        'sqft': [1000, 1500, 2000, 5000, 800, 1200],
        'bedrooms': [2, 3, 4, 5, 1, np.nan],
        'bathrooms': [1, 2, 2, 3, 1, 1],
        'location': ['A', 'B', 'A', 'C', 'B', 'C'],
        'year_built': [1990, 2000, 1985, 2010, 1995, 2005],
        'condition': ['Good', 'Excellent', 'Fair', 'Excellent', 'Good', 'Fair']
    }
    return pd.DataFrame(data)

# Test load_data function
def test_load_data(sample_dataframe):
    # Mock pandas.read_csv to return our sample_dataframe
    with patch('pandas.read_csv', return_value=sample_dataframe) as mock_read_csv:
        df = load_data('dummy_path.csv')
        mock_read_csv.assert_called_once_with('dummy_path.csv')
        pd.testing.assert_frame_equal(df, sample_dataframe)

# Test clean_data function
def test_clean_data(sample_dataframe):
    cleaned_df = clean_data(sample_dataframe.copy()) # Pass a copy to avoid modifying fixture

    # Check for missing values (should be filled)
    assert cleaned_df['bedrooms'].isnull().sum() == 0
    assert cleaned_df['price'].isnull().sum() == 0

    # Check if outliers are handled (1000000 should be removed based on IQR)
    # The IQR calculation for this small sample might remove 1,000,000 and 50,000
    # Let's check the shape and values after cleaning
    # For the given sample, Q1=100k, Q3=300k, IQR=200k.
    # lower_bound = 100k - 1.5*200k = -200k
    # upper_bound = 300k + 1.5*200k = 600k
    # So 1,000,000 should be removed. 50,000 should be kept.
    # The NaN price row will be filled with median (200k) and then checked for outlier.
    # After filling NaN, the prices are [100k, 200k, 300k, 1M, 50k, 200k]
    # Sorted: [50k, 100k, 200k, 200k, 300k, 1M]
    # Q1 = 100k, Q3 = 300k, IQR = 200k
    # lower_bound = -200k, upper_bound = 600k
    # So 1M should be removed.
    assert 1000000 not in cleaned_df['price'].values
    assert cleaned_df.shape[0] < sample_dataframe.shape[0] # At least one row (1M) should be removed

    # Check if numeric NaNs are filled with median
    assert cleaned_df.loc[5, 'bedrooms'] == sample_dataframe['bedrooms'].median()

    # Check if categorical NaNs are filled with mode (no categorical NaNs in sample, but good to have)
    # If 'location' had NaN, it would be filled with 'A' (mode)
    # assert cleaned_df.loc[idx_of_nan, 'location'] == 'A'

# Test process_data function
def test_process_data(tmp_path, sample_dataframe):
    input_file = tmp_path / "input.csv"
    output_file = tmp_path / "processed" / "output.csv"

    # Save sample data to the mocked input file
    sample_dataframe.to_csv(input_file, index=False)

    # Run the process_data function
    processed_df = process_data(str(input_file), str(output_file))

    # Check if the output file was created
    assert os.path.exists(output_file)

    # Load the output file and check its content
    loaded_df = pd.read_csv(output_file)
    pd.testing.assert_frame_equal(loaded_df, processed_df)

    # Ensure cleaning was applied (e.g., fewer rows due to outlier removal)
    assert loaded_df.shape[0] < sample_dataframe.shape[0]
