# Changelog

## 0.1.0 (unreleased)

- Add dataset exploration, stratified splitting, baseline evaluation, candidate comparison, hyperparameter search and validation error analysis for the scikit-learn Digits dataset.
- Evaluate a fixed RBF SVM with scaling on a reserved test partition.
- Save the fitted preprocessing and classifier pipeline with configuration and dependency metadata.
- Provide a prediction function for 64 grayscale intensities in the range 0–16.
- Cover input validation, persistence and the training-to-inference workflow with automated tests.
- Document installation, reproduction, supported inputs and trusted artifact loading.

The model supports isolated digits in the bundled dataset format, not arbitrary photographs or general-purpose OCR. Trained artifacts are generated locally.
