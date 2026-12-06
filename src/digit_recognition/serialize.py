"""Train and persist the selected digit classifier."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import sklearn

from digit_recognition.model import build_model, model_params
from digit_recognition.split import load_digit_split


def save_model(output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    split = load_digit_split(random_state=42)
    model = build_model()
    model.fit(split.X_train, split.y_train)
    joblib.dump(model, output_dir / "model.joblib")
    metadata = {
        "artifact_version": 1,
        "dataset": "sklearn_digits",
        "model": "svm",
        "params": model_params(),
        "random_state": 42,
        "training_samples": len(split.y_train),
        "scikit_learn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "joblib_version": joblib.__version__,
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    save_model(parser.parse_args().output)


if __name__ == "__main__":
    main()
