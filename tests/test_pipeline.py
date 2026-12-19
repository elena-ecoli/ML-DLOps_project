import pickle

import numpy as np

from train import prepare_data


def test_transformations_and_predictions(sample_data, trained_pipeline):
    X, _ = prepare_data(sample_data)
    new = X.iloc[:3].copy()
    new.loc[new.index[0], "bathrooms"] = np.nan
    new.loc[new.index[1], "room_type"] = "Unseen room type"

    transformed = trained_pipeline.named_steps["preprocessor"].transform(new)
    assert transformed.shape[0] == len(new)
    transformed_values = transformed.toarray() if hasattr(transformed, "toarray") else transformed
    assert np.isfinite(transformed_values).all()

    prediction = trained_pipeline.predict(new)
    assert prediction.shape == (len(new),)
    assert np.isfinite(prediction).all()
    assert (prediction > 0).all()


def test_imputer_learns_from_training_data(trained_pipeline):
    imputer = (trained_pipeline.named_steps["preprocessor"]
               .named_transformers_["num"].named_steps["imputer"])
    # В fixture медиана известных bathrooms равна 1.
    assert imputer.statistics_[3] == 1.0


def test_pickle_roundtrip(sample_data, trained_pipeline, model_path):
    X, _ = prepare_data(sample_data)
    with model_path.open("rb") as file:
        loaded = pickle.load(file)
    np.testing.assert_allclose(loaded.predict(X), trained_pipeline.predict(X))
