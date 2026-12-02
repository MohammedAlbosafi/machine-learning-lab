import numpy as np
from digit_recognition.evaluate import evaluate_model


def test_held_out_report():
    report = evaluate_model()
    matrix = np.asarray(report["confusion_matrix"])
    assert report["training_samples"] == 1437
    assert report["test_samples"] == 360
    assert matrix.shape == (10, 10)
    assert matrix.sum() == 360
    assert report["error_count"] == 360 - matrix.trace()
    assert np.isclose(report["metrics"]["accuracy"], matrix.trace() / 360)


def test_evaluation_is_reproducible():
    assert evaluate_model() == evaluate_model()
