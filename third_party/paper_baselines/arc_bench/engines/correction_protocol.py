"""Pure protocol/index checks; importing this module cannot start ML work."""
import hashlib
import numpy as np

MODELS = ('arcnet', 'arc1', 'rwham', 'wavelet', 'fenet', 'hydra', 'fusion')
ARMS = ('calibration_only', 'dual_rcr')
DATASETS = {'self': 4, 'public': 5}
BUDGETS = {
    'arcnet': dict(epochs=120, batch=100, lr=.001),
    'arc1': dict(epochs=30, batch=32, lr=.001),
    'rwham': dict(epochs=15, batch=16, lr=.008),
    'wavelet': dict(epochs=5, batch=8, lr=.001, train_variants=20),
    'fenet': dict(epochs=20, batch=128, lr=.001),
    'hydra': dict(lambda_l1=.001, transform_seed=1, warmstart_seed=1),
    'fusion': dict(epochs=70, batch=64, lr=.0001),
}


def indices(values, size):
    a = np.asarray(values)
    if a.ndim != 1 or a.dtype.kind not in 'iu' or not len(a):
        raise ValueError('Nonempty integer index vector required')
    if a.min() < 0 or a.max() >= size or len(np.unique(a)) != len(a):
        raise ValueError('Out-of-range or duplicated index')
    return a.astype(np.int64, copy=False)


def disjoint(left, right, groups, records):
    left, right = indices(left, len(groups)), indices(right, len(groups))
    if (np.intersect1d(left, right).size or set(groups[left]) & set(groups[right])
            or set(records[left]) & set(records[right])):
        raise ValueError('Recording or condition leakage')


def partition(train, test, groups, records):
    disjoint(train, test, groups, records)
    if not np.array_equal(np.sort(np.r_[train, test]), np.arange(len(groups))):
        raise ValueError('Outer split must partition every retained window')


def inner_splits(train, labels, groups, records, fold):
    from sklearn.model_selection import StratifiedGroupKFold
    train = indices(train, len(labels))
    # Keep the upstream splitter's fixed membership seed. Model/feature base seed is 1.
    splitter = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=20261030 + fold)
    result = []
    for a, b in splitter.split(np.zeros(len(train)), labels[train], groups[train]):
        fit, held = train[a], train[b]
        disjoint(fit, held, groups, records)
        if set(labels[fit]) != {0, 1} or set(labels[held]) != {0, 1}:
            raise ValueError('Inner split lost a class')
        result.append((fit, held))
    verify_oof(train, result, groups, records)
    return result


def verify_oof(train, splits, groups, records):
    train = indices(train, len(groups))
    if len(splits) != 2:
        raise ValueError('Exactly two inner fits required')
    cover = np.zeros(len(groups), dtype=int)
    for fit, held in splits:
        disjoint(fit, held, groups, records)
        if not np.array_equal(np.sort(np.r_[fit, held]), np.sort(train)):
            raise ValueError('Inner partition differs from outer training support')
        cover[held] += 1
    if not np.all(cover[train] == 1) or cover.sum() != len(train):
        raise ValueError('Inner OOF must cover exactly outer training once')


def selection_split(inner_zero, groups, records, fold):
    a, held = inner_zero
    names = sorted(set(groups[held]))
    if len(names) < 3:
        raise ValueError('At least three held-out groups needed for nested head selection')
    ordered = sorted(names, key=lambda key: hashlib.sha256(f'locked-dual|{fold}|{key}'.encode()).hexdigest())
    c = held[np.isin(groups[held], ordered[::3])]
    b = held[~np.isin(groups[held], ordered[::3])]
    for left, right in ((a, b), (a, c), (b, c)):
        disjoint(left, right, groups, records)
    return a, b, c


def plan(datasets=None):
    """The two arms share backbone fits; they are not trained twice."""
    selected = dict(DATASETS) if datasets is None else {k: DATASETS[k] for k in datasets}
    if not selected:raise ValueError('Select at least one dataset')
    units = len(MODELS)*sum(selected.values())
    return dict(schema=1, seed=1, datasets=selected, models=list(MODELS), arms=list(ARMS),
                experiment_results=len(selected)*len(MODELS)*len(ARMS), outer_fold_units=units, inner_backbone_fits=2*units,
                outer_backbone_fits=units, total_backbone_fits=3*units,
                additional_residual_fits=2*units, automatic_execution=False,
                checkpoint='fixed final epoch; no outer validation', budgets=BUDGETS,
                split_seed='upstream fixed 20261030 + outer_fold; not a feature/model seed',
                model_seed=1, feature_seed=1, residual_seed=1,
                public_parent_cohort=dict(records=13, windows=1357, normal=794, arc=563),
                self_arcnet_fold2_lr=.0001,
                wavelet_budget='Explicit existing paired experiment: 5 epochs, batch 8, no validation',
                score='raw two-class logit difference, or HYDRA SVM margin',
                dynamic_route='locked_routes legacy residual, not phase_dynamic_v2 whole_path',
                warning='Prepared subsets may differ by window support; report coverage; not blind testing')
