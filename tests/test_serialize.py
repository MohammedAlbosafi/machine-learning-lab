import json

import joblib
import numpy as np
import sklearn

from digit_recognition.model import model_params
from digit_recognition.serialize import save_model
from digit_recognition.split import load_digit_split


def test_serialization_round_trip(tmp_path):
    model = save_model(tmp_path)
    restored = joblib.load(tmp_path / "model.joblib")
    samples = load_digit_split().X_train[:20]
    np.testing.assert_array_equal(model.predict(samples), restored.predict(samples))


def test_metadata(tmp_path):
    save_model(tmp_path)
    metadata = json.loads((tmp_path / "metadata.json").read_text())
    assert metadata["artifact_version"] == 1
    assert metadata["params"] == model_params()
    assert metadata["training_samples"] == 1437
    assert metadata["random_state"] == 42
    assert metadata["scikit_learn_version"] == sklearn.__version__
