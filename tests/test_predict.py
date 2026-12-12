import joblib
import numpy as np
import pytest

from digit_recognition.predict import predict_digit, validate_pixels
from digit_recognition.serialize import save_model
from digit_recognition.split import load_digit_split


@pytest.mark.parametrize("pixels", [[0]*64, [16]*64, [0.5]*64])
def test_valid_pixels(pixels):
    np.testing.assert_array_equal(
        validate_pixels(pixels), np.asarray(pixels).reshape(1, 64)
    )


@pytest.mark.parametrize("pixels", [
    [0]*63, [0]*65, [[0]*8]*8, [-1]+[0]*63, [17]+[0]*63,
    [float("nan")]*64, [float("inf")]*64, ["1"]*64, [True]*64,
    [True]+[0]*63, [10**400]+[0]*63, [1j]*64,
])
def test_invalid_pixels(pixels):
    with pytest.raises(ValueError):
        validate_pixels(pixels)


def test_saved_pipeline(tmp_path):
    model = save_model(tmp_path)
    samples = load_digit_split().X_train[:10]
    restored = joblib.load(tmp_path / "model.joblib")
    expected = model.predict(samples)
    actual = [predict_digit(restored, row) for row in samples]
    np.testing.assert_array_equal(actual, expected)
