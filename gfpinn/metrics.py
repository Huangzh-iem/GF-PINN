"""Small dependency-free evaluation metric collection."""

from __future__ import annotations

import numpy as np


def r2_score(reference: np.ndarray, prediction: np.ndarray) -> float:
    reference = np.asarray(reference, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    residual = float(np.sum((reference - prediction) ** 2))
    total = float(np.sum((reference - np.mean(reference)) ** 2)) + 1.0e-12
    return 1.0 - residual / total


def relative_l2(reference: np.ndarray, prediction: np.ndarray) -> float:
    reference = np.asarray(reference, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    return float(np.linalg.norm(reference - prediction) / (np.linalg.norm(reference) + 1.0e-12))


def mean_absolute_relative_error(reference: np.ndarray, prediction: np.ndarray) -> float:
    reference = np.asarray(reference, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    return float(np.mean(np.abs(reference - prediction) / (np.abs(reference) + 1.0e-12)))

