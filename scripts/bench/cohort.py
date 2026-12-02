"""Load the actual label, condition and fold identities for each training route."""

import numpy as np
import pandas as pd

from settings import PATHS, FOLDS, NATIVE


def load(dataset, model):
    if model in NATIVE:
        data = PATHS[f"{dataset}_native"]
        table = pd.read_csv(data / "cycles.csv")
        labels = table.label.to_numpy()
        groups = isolation = table.condition_key.to_numpy()
        records = table.record_id.to_numpy()
        if dataset == "self":
            keep = np.arange(len(labels))
            folds = [(keep[table.fold != f], keep[table.fold == f]) for f in range(FOLDS[dataset])]
        else:
            keep = np.load(data / "keep.npy")
            folds = read_roles(data, dataset, "test")
    else:
        data = PATHS["baseline_inputs"] / dataset / "original" / model
        labels, groups, isolation, records = [
            np.load(data / f"{key}.npy", allow_pickle=False)
            for key in ("labels", "groups", "isolation_groups", "records")
        ]
        keep = np.arange(len(labels))
        folds = read_roles(data, dataset, "outer_test")
    if len(set(keep)) != len(keep) or np.min(keep) < 0 or np.max(keep) >= len(labels):
        raise ValueError(f"Invalid retained sample indices in {data}")
    for tr, te in folds:
        np.testing.assert_array_equal(np.sort(np.r_[tr, te]), np.sort(keep))
        for identity in (isolation, records):
            if np.intersect1d(identity[tr], identity[te]).size:
                raise ValueError(f"Train/test leakage in {data}")
    np.testing.assert_array_equal(np.sort(np.concatenate([te for _, te in folds])), np.sort(keep))
    return labels, groups, folds


def read_roles(data, dataset, test_key):
    folds = []
    for fold in range(FOLDS[dataset]):
        with np.load(data / f"roles_f{fold}.npz") as roles:
            folds.append((roles["outer_train"], roles[test_key]))
    return folds
