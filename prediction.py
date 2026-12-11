from pathlib import Path
from functools import lru_cache

import json
import joblib
import numpy as np


PROJECT_DIR = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_DIR / "models"


MODEL_FILES = {
    "Linear Regression": "linear_regression.joblib",
    "Random Forest": "random_forest.joblib",
    "SVR": "svr.joblib",
    "Bayesian Ridge": "bayesian_ridge.joblib"
}


@lru_cache(maxsize=1)
def load_metadata():

    with open(MODELS_DIR / "metadata.json") as file:
        return json.load(file)


@lru_cache(maxsize=4)
def load_model(model_name):

    return joblib.load(
        MODELS_DIR / MODEL_FILES[model_name]
    )



@lru_cache(maxsize=1)
def load_cnn_components():

    from tensorflow.keras.models import model_from_json

    with open(MODELS_DIR / "cnn_architecture.json") as file:
        cnn = model_from_json(file.read())

    with np.load(MODELS_DIR / "cnn_weights.npz") as weights:
        cnn.set_weights([
            weights[f"arr_{i}"]
            for i in range(len(weights.files))
        ])

    preprocessor = joblib.load(
        MODELS_DIR / "cnn_preprocessor.joblib"
    )

    target_transformer = joblib.load(
        MODELS_DIR / "cnn_target_transformer.joblib"
    )

    return cnn, preprocessor, target_transformer


def predict_house_price(features, model_name="SVR"):

    metadata = load_metadata()

    features = features[metadata["feature_names"]]

    result = {
        "model": model_name,
        "predicted_price": None,
        "lower_bound": None,
        "upper_bound": None
    }

    # CNN prediction
    if model_name == "1D-CNN":

        cnn, preprocessor, target_transformer = (
            load_cnn_components()
        )

        transformed = preprocessor.transform(features)

        transformed = transformed.reshape(
            len(features), -1, 1
        ).astype(np.float32)

        prediction_scaled = cnn.predict(
            transformed,
            verbose=0
        )

        predicted_price = (
            target_transformer.inverse_transform(
                prediction_scaled
            ).ravel()[0]
        )

    # Classical machine learning predictions
    else:

        model = load_model(model_name)

        if model_name == "Linear Regression":

            features = features[
                metadata["linear_features"]
            ]

        predicted_price = model.predict(features)[0]

        # Bayesian prediction interval
        if model_name == "Bayesian Ridge":

            pipeline = model.regressor_

            preprocessor = pipeline.named_steps[
                "preprocessor"
            ]

            estimator = pipeline.named_steps["model"]

            transformed = preprocessor.transform(features)

            mean, std = estimator.predict(
                transformed,
                return_std=True
            )

            lower = mean - 1.96 * std
            upper = mean + 1.96 * std

            lower = model.transformer_.inverse_transform(
                lower.reshape(-1, 1)
            ).ravel()[0]

            upper = model.transformer_.inverse_transform(
                upper.reshape(-1, 1)
            ).ravel()[0]

            if not np.isfinite([lower, upper]).all():
                raise ValueError(
                    "Invalid prediction interval."
                )

            result["lower_bound"] = float(lower)
            result["upper_bound"] = float(upper)

    if not np.isfinite(predicted_price):
        raise ValueError(
            "Invalid model prediction."
        )

    result["predicted_price"] = float(predicted_price)

    return result