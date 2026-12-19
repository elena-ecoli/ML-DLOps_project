import numpy as np
import pandas as pd
import pytest

from train import build_pipeline, prepare_data, save_pipeline


@pytest.fixture
def sample_data():
    # Небольшие искусственные данные только для unit-тестов.
    return pd.DataFrame({
        "listing_id": [1, 2, 3, 4, 5, 6],
        "snapshot_date": ["2026-03-21"] * 6,
        "latitude": [51.50, 51.51, 51.52, 51.49, 51.53, 51.54],
        "longitude": [-0.13, -0.10, -0.08, -0.11, -0.15, -0.14],
        "accommodates": [2, 4, 3, 1, 5, 2],
        "bathrooms": [1.0, 2.0, np.nan, 1.0, 2.0, 1.0],
        "bedrooms": [1.0, 2.0, 1.0, 1.0, 3.0, np.nan],
        "beds": [1.0, 3.0, 2.0, 1.0, 3.0, 2.0],
        "minimum_nights": [2.0, 3.0, 4.0, 1.0, 2.0, 2.0],
        "neighbourhood_cleansed": ["Camden", "Westminster", "Camden",
                                   "Southwark", "Westminster", "Camden"],
        "property_type": ["Entire rental unit", "Entire rental unit",
                          "Entire rental unit", "Private room in rental unit",
                          "Entire rental unit", "Private room in rental unit"],
        "room_type": ["Entire home/apt", "Entire home/apt", "Entire home/apt",
                      "Private room", "Entire home/apt", "Private room"],
        "price": [120.0, 200.0, 150.0, 65.0, 250.0, 90.0],
    })


@pytest.fixture
def trained_pipeline(sample_data):
    X, y = prepare_data(sample_data)
    # Несколько деревьев на шести строках — не полное обучение.
    model = build_pipeline(n_estimators=5, max_depth=3, random_state=42, n_jobs=1)
    return model.fit(X, y)


@pytest.fixture
def model_path(trained_pipeline, tmp_path):
    path = tmp_path / "models" / "model.pkl"
    save_pipeline(trained_pipeline, path)
    return path
