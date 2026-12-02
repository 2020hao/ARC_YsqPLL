"""Compute one OOF result per seed after checking every held-out row."""

import numpy as np
from scipy.special import expit

from cohort import load
from settings import NATIVE, ROOT
import sys

sys.path.insert(0, str(ROOT / "src"))
from arc_model.evaluation.cycle_metrics import cycle_metrics


def evaluate(dataset, model, seed, root, threshold, corrected=False):
    labels, groups, folds = load(dataset, model)
    probabilities, indices = [], []
    for fold, (_, expected) in enumerate(folds):
        if model in NATIVE:
            file = (
                root
                / dataset
                / model
                / f"s{seed}_f{fold}"
                / "calibration/folded_affine_predictions.npz"
            )
        else:
            stage = "corrected" if corrected else "outer"
            file = (
                root
                / dataset
                / "original"
                / model
                / f"s{seed}/f{fold}/{stage}/held_predictions.npz"
            )
        with np.load(file) as pred:
            ids = pred["indices"]
            np.testing.assert_array_equal(ids, expected)
            np.testing.assert_array_equal(pred["labels"], labels[ids])
            scores = (
                pred["probability"]
                if "probability" in pred
                else expit(pred["margin"].astype(np.float64))
            )
            if (
                scores.shape != ids.shape
                or not np.isfinite(scores).all()
                or np.any((scores < 0) | (scores > 1))
            ):
                raise ValueError(f"Invalid scores: {file}")
            probabilities.extend(scores)
            indices.extend(ids)
    return cycle_metrics(labels[indices], probabilities, groups[indices], threshold)
