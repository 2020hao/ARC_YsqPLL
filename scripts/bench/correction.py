"""Fit the whole-path correction using the two inner held-out margins."""

import tempfile

import numpy as np
from arc_bench.models.output_correction_current import fitting, heads, fusion


def correct(data, folder, fold, model, dataset):
    labels = np.load(data / "labels.npy")
    x = np.load(data / "dynamic.npy", mmap_mode="r")
    with np.load(data / f"roles_f{fold}.npz") as roles:
        train, test = roles["outer_train"], roles["outer_test"]
        inner = [roles[f"inner_{i}_val"] for i in range(2)]
    np.testing.assert_array_equal(np.sort(np.concatenate(inner)), np.sort(train))
    oof = np.full(len(labels), np.nan)
    for i, ids in enumerate(inner):
        with np.load(folder / f"inner_{i}/held_predictions.npz") as pred:
            np.testing.assert_array_equal(pred["indices"], ids)
            np.testing.assert_array_equal(pred["labels"], labels[ids])
            oof[ids] = pred["margin"]
    if not np.isfinite(oof[train]).all() or np.isfinite(oof[test]).any():
        raise ValueError("Invalid inner OOF coverage")
    cal = heads.calibration(oof[train], labels[train])
    base = np.zeros(len(labels))
    base[train] = cal["slope"] * oof[train] + cal["intercept"]
    head_seed = int(model == "arcnet" and dataset == "self")
    _, dist, state = fitting.fit(x, labels, base, train, np.arange(x.shape[1]), seed=head_seed)
    state.update(
        calibration_slope=cal["slope"],
        calibration_intercept=cal["intercept"],
        fusion="whole_path",
        strength=1.0,
        gate_threshold=max(np.quantile(dist[train[labels[train] == 0]], 0.95), 1e-6),
    )
    with np.load(folder / "outer/held_predictions.npz") as pred:
        np.testing.assert_array_equal(pred["indices"], test)
        np.testing.assert_array_equal(pred["labels"], labels[test])
        score = fusion.corrected_margin(state, pred["margin"].astype(float), x[test])
    dest = folder / "corrected"
    if dest.exists():
        with np.load(dest / "held_predictions.npz") as previous:
            np.testing.assert_array_equal(previous["indices"], test)
            np.testing.assert_allclose(previous["margin"], score)
        return
    with tempfile.TemporaryDirectory(dir=folder) as work:
        from pathlib import Path

        stage = Path(work) / "corrected"
        stage.mkdir()
        np.savez_compressed(stage / "head.npz", **state)
        np.savez_compressed(
            stage / "held_predictions.npz", indices=test, labels=labels[test], margin=score
        )
        stage.rename(dest)
