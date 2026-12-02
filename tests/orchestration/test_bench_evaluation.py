"""Held-out margins must match the exact row identities before pooling."""

from pathlib import Path

import numpy as np
import pytest


def test_held_out_scores_and_row_order(tmp_path, monkeypatch):
    bench = Path(__file__).resolve().parents[2] / "scripts/bench"
    monkeypatch.syspath_prepend(str(bench))
    import evaluate as evaluator

    y = np.array([0, 1, 0, 1])
    folds = [(np.array([2, 3]), np.array([0, 1])), (np.array([0, 1]), np.array([2, 3]))]
    monkeypatch.setattr(evaluator, "load", lambda *_: (y, np.array(["a", "a", "b", "b"]), folds))
    for fold, (_, ids) in enumerate(folds):
        dest = tmp_path / f"public/original/hydra/s0/f{fold}/outer"
        dest.mkdir(parents=True)
        np.savez(dest / "held_predictions.npz", indices=ids, labels=y[ids], margin=[-2.0, 2.0])
    assert evaluator.evaluate("public", "hydra", 0, tmp_path, 0.5)["Accuracy"] == 1.0
    np.savez(dest / "held_predictions.npz", indices=ids[::-1], labels=y[ids], margin=[-2.0, 2.0])
    with pytest.raises(AssertionError):
        evaluator.evaluate("public", "hydra", 0, tmp_path, 0.5)
