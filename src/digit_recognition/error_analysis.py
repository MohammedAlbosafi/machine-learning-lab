"""Inspect out-of-fold errors for a fixed SVM configuration."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from digit_recognition.split import load_digit_split


def summarize_errors(actual, predicted):
    labels = list(range(10))
    matrix = confusion_matrix(actual, predicted, labels=labels)
    confusions = [
        {"actual": i, "predicted": j, "count": int(matrix[i, j])}
        for i in labels for j in labels if i != j and matrix[i, j]
    ]
    confusions.sort(key=lambda item: (-item["count"], item["actual"], item["predicted"]))
    return {
        "labels": labels,
        "confusion_matrix": matrix.tolist(),
        "metrics": classification_report(actual, predicted, labels=labels,
                                         output_dict=True, zero_division=0),
        "common_confusions": confusions,
        "error_count": int(matrix.sum() - np.trace(matrix)),
    }


def analyze_errors():
    split = load_digit_split(random_state=42)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    model = make_pipeline(StandardScaler(), SVC(C=1, gamma="scale", kernel="rbf"))
    predictions = cross_val_predict(model, split.X_train, split.y_train, cv=cv)
    return {
        "model": "svm",
        "params": {"C": 1, "gamma": "scale", "kernel": "rbf"},
        "folds": 5,
        "random_state": 42,
        "sample_count": len(predictions),
        **summarize_errors(split.y_train, predictions),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(analyze_errors(), indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
