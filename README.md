# Handwritten Digit Recognition

This project develops a reproducible multiclass classifier for handwritten digits 0–9, using the scikit-learn Digits dataset. The goal is to establish a baseline, compare candidate models, and evaluate the selected model on a held-out test set.

## Dataset

The [Digits dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) contains 1,797 grayscale images of size 8 × 8, with pixel values from 0 to 16. Each image is represented by 64 features and paired with its digit label. The dataset ships with scikit-learn and loads locally through `sklearn.datasets.load_digits`.

## Development setup

Use Python 3.11 or newer. From the repository root, create a virtual environment and install the package and test dependencies.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest
```

In PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`.

## Dataset exploration

Generate the dataset summary and plots locally:

```sh
python -m digit_recognition.explore --output-dir reports/digits
```

The command writes `summary.json`, `sample_digits.png` and `class_distribution.png`. The dataset contains 174–183 samples per class, with pixel values ranging from 0 to 16. The classes are roughly balanced.

## Majority-class baseline

Run a reproducible five-fold stratified cross-validation baseline on the training partition:

```sh
python -m digit_recognition.baseline --output reports/digits/baseline.json
```

The baseline always predicts the most frequent class in each training fold. It provides a reference point for future classifiers, not a useful recognition model. On the default split and seed, mean cross-validation accuracy is approximately 10.09% and balanced accuracy is 10.00%. The held-out test partition is not evaluated during this step.

## Candidate model comparison

Compare the majority-class baseline, logistic regression, RBF support vector machine and five-neighbor classifier using identical stratified validation folds:

```sh
python -m digit_recognition.compare --output reports/digits/comparison.json
```

The report includes mean accuracy, fold-level accuracy, standard deviation and mean balanced accuracy. Scaling is fitted within each training fold for the three candidate models. The held-out test partition is reserved for final evaluation.

## Hyperparameter search

Search 20 candidate configurations using five identical stratified validation folds:

```sh
python -m digit_recognition.tune --output reports/digits/tuning.json
```

The report records every configuration's mean and standard deviation of validation accuracy, the best settings per model, and the selected model. Scaling is fitted within each fold. The held-out test set is not scored, and the selected estimator is not refitted during the search.

## Validation error analysis

Inspect out-of-fold predictions for a fixed RBF SVM (C=1, gamma=scale):

```sh
python -m digit_recognition.error_analysis --output reports/digits/errors.json
```

The report includes a confusion matrix (actual labels as rows, predicted labels as columns), per-class precision, recall and F1, and ranked misclassifications. Each training sample is predicted by a pipeline fitted without that sample. These are exploratory validation results, not an independent estimate after hyperparameter selection. The held-out test partition is not scored.

## Held-out evaluation

Refit the fixed RBF SVM on the training partition and evaluate it on the reserved test partition:

```sh
python -m digit_recognition.evaluate --output reports/digits/evaluation.json
```

The report includes test accuracy, per-class metrics, confusion counts, model settings and partition sizes. Do not use these test results to select hyperparameters.

## Model persistence

Train the selected pipeline on the training partition and save it locally:

```sh
python -m digit_recognition.serialize --output artifacts/digits
```

The command writes `model.joblib` and `metadata.json`, replacing existing files with those names. The artifact includes preprocessing and the fitted classifier. Metadata records the configuration and dependency versions. Use matching dependency versions when loading the model, and never load joblib artifacts from untrusted sources. The test partition is not scored during serialization.

## Digit prediction

After generating the model artifact, run inference using a sample from the training partition:

```python
import joblib
from digit_recognition.predict import predict_digit
from digit_recognition.split import load_digit_split

model = joblib.load("artifacts/digits/model.joblib")
pixels = load_digit_split().X_train[0]
print(predict_digit(model, pixels))
```

The interface accepts a flat sequence of 64 real numerical intensities between 0 and 16 and returns an integer digit. It rejects invalid dimensions, non-finite values, strings and booleans. Arbitrary photographs require additional preprocessing. Load only trusted model artifacts.

## Reproduce the training and inference workflow

After completing the development setup, run these commands from the repository root:

```sh
python -m pytest
python -m digit_recognition.serialize --output artifacts/digits
python -m pytest tests/test_workflow.py -v
```

Use a fresh output directory if you need to preserve an existing model. The regression test trains in a temporary directory, checks the artifact metadata and compares predictions from the restored pipeline with the prediction interface. It does not measure generalization accuracy.

To reproduce the held-out evaluation, use the evaluation command above with the fixed model configuration. The default split is stratified, with 1,437 training samples and 360 test samples (random seed 42). Do not use the test partition for model selection. Record the Python version and installed dependency versions alongside results; the dependency ranges in this project do not guarantee identical environments.

## Model limitations

- The model is intended for educational classification of isolated digits in the bundled 8 × 8 grayscale format, not general-purpose optical character recognition.
- Images from cameras, different writing styles or other datasets may differ from the training distribution. Performance on those inputs has not been established.
- The prediction interface returns a class label, not a calibrated confidence score. Valid pixel values do not guarantee that an image contains a digit.
- Load only trusted joblib artifacts in a compatible environment. Version metadata supports reproduction but does not authenticate an artifact.

## Project layout

- `src/digit_recognition/` contains the Python package.
- `tests/` covers dataset loading, modeling, persistence, input validation and end-to-end inference.
- `pyproject.toml` defines package metadata, dependencies, and pytest discovery.
- `requirements.txt` installs the project in editable mode with its test dependencies.
- [ROADMAP.md](ROADMAP.md) outlines the planned experiments and features.
- [LICENSE](LICENSE) contains the MIT license.

