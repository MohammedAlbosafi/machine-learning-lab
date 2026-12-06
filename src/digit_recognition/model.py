"""Shared configuration for the selected digit classifier."""
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def model_params():
    return {"C": 1, "gamma": "scale", "kernel": "rbf"}


def build_model():
    return make_pipeline(StandardScaler(), SVC(**model_params()))
