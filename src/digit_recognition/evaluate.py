"""Evaluate the selected SVM on the reserved test partition."""
import argparse
import json
from pathlib import Path

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from digit_recognition.split import load_digit_split
from digit_recognition.error_analysis import summarize_errors


def evaluate_model():
    split = load_digit_split(random_state=42)
    params = {"C": 1, "gamma": "scale", "kernel": "rbf"}
    model = make_pipeline(StandardScaler(), SVC(**params))
    model.fit(split.X_train, split.y_train)
    predictions = model.predict(split.X_test)
    return {
        "model": "svm",
        "params": params,
        "random_state": 42,
        "training_samples": len(split.y_train),
        "test_samples": len(split.y_test),
        **summarize_errors(split.y_test, predictions),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(evaluate_model(), indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
