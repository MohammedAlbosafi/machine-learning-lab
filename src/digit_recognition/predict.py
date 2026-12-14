"""Validate digit inputs and perform inference with a fitted classifier."""
import numpy as np


def validate_pixels(pixels):
    """Return a single row of 64 finite grayscale intensities."""
    raw = np.asarray(pixels, dtype=object)
    if raw.shape != (64,):
        raise ValueError("Expected exactly 64 pixel values.")
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(
        v, (int, float, np.integer, np.floating)
    ) for v in raw):
        raise ValueError("Pixel values must be numerical.")
    if any(not 0 <= v <= 16 for v in raw):
        raise ValueError("Pixel values must be finite and between 0 and 16.")
    return np.asarray(raw, dtype=float).reshape(1, 64)


def predict_digit(model, pixels):
    """Return the predicted digit without retraining the classifier."""
    return int(model.predict(validate_pixels(pixels))[0])
