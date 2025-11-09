# test_api.py file assumes you are testing a running service for a full end-to-end check (or mocking it, which is optional)

import pytest
import pickle
import numpy as np
from sklearn.linear_model import LinearRegression  # Import for type checking

# --- 1. Test Model Artifact (model.pkl) ---

def test_model_file_exists():
    """Verify that the model file was created by train.py."""
    try:
        with open('model.pkl', 'rb') as f:
            # Successfully opened the file
            assert True
    except FileNotFoundError:
        # File not found, test fails
        assert False, "Model file 'model.pkl' not found. Training failed."


def test_model_is_linear_regression():
    """Verify the loaded object is the correct type of model."""
    try:
        with open('model.pkl', 'rb') as f:
            model = pickle.load(f)
            # Check if the loaded object is a Linear Regression model
            assert isinstance(model, LinearRegression), "Model is not a scikit-learn LinearRegression instance."
    except FileNotFoundError:
        # Fail silently if file doesn't exist, as it's checked in the first test
        pass


def test_model_predicts_reasonable_output():
    """Check if the model produces a reasonable prediction for a known input range."""
    # Load the model
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)

    # Test input: an area of 1000 sq ft
    sample_area = np.array([[1000]])
    prediction = model.predict(sample_area)[0]

    # Based on the train.py script (Price = 50 * Area + 10000),
    # the prediction should be roughly around 60000.
    expected_low = 30000   # Set a reasonable lower bound
    expected_high = 90000  # Set a reasonable upper bound

    assert expected_low < prediction < expected_high, \
        f"Prediction {prediction:.2f} is outside the expected range ({expected_low}-{expected_high})."


# --- 2. Test Application Code Sanity (Optional, good for unit testing) ---

# Since train.py is used in the CodeBuild, we can assume the model is the same.
# For simplicity, we skip mocking the FastAPI server. If you want to test the
# FastAPI logic without running the server, you would use ‘httpx’ and ‘pytest-asyncio’.

# def test_fastapi_imports():
#     """Ensure the app can start without critical errors."""
#     # You’d typically import app from app.py here and run basic checks.
#     pass
