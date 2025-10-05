"""Utilities for loading and running the Indian currency classification model."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable, List

import numpy as np
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.preprocessing import image


DEFAULT_CLASS_LABELS: List[str] = [
    "10",
    "20",
    "50",
    "100",
    "200",
    "500",
    "2000",
    "Background",
]
MODEL_IMAGE_SIZE = (256, 256)
DEFAULT_MODEL_RELATIVE_PATH = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "models"
    / "indian_currency_classifier_early_stopping.h5"
)


@lru_cache(maxsize=1)
def _load_keras_model(model_path: Path) -> Model:
    """Load the TensorFlow/Keras model once and cache the result."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Currency classifier model is missing at '{model_path}'. "
            "Update DEFAULT_MODEL_RELATIVE_PATH or provide a custom path."
        )
    return load_model(model_path)


@dataclass
class CurrencyPredictor:
    """Wrapper around the trained classifier to simplify predictions."""

    model_path: Path = DEFAULT_MODEL_RELATIVE_PATH
    class_labels: Iterable[str] = tuple(DEFAULT_CLASS_LABELS)

    def __post_init__(self) -> None:
        self.model_path = Path(self.model_path)
        self.class_labels = list(self.class_labels)
        if not self.class_labels:
            raise ValueError("class_labels must contain at least one class name.")

    @property
    def model(self) -> Model:
        """Return the cached Keras model instance."""
        return _load_keras_model(self.model_path)

    def predict_denomination(self, image_source) -> int:
        """Predict the denomination for a given image source.

        The source can be a file path, a pathlib.Path instance, or a file-like
        object returned by Streamlit's uploader.
        """

        img = image.load_img(image_source, target_size=MODEL_IMAGE_SIZE)
        image_array = image.img_to_array(img)
        batch = np.expand_dims(image_array, axis=0)
        predictions = self.model.predict(batch)
        most_likely_index = int(np.argmax(predictions[0]))
        class_label = self.class_labels[most_likely_index]
        return int(class_label) if class_label.isdigit() else 0


def load_default_predictor() -> CurrencyPredictor:
    """Convenience helper used by client applications."""

    return CurrencyPredictor()
