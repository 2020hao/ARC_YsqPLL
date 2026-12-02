"""HZY current_correction_20261109 protocol, with explicit project overrides."""
import numpy as np
from .correction_protocol import (MODELS, ARMS, DATASETS, BUDGETS as HISTORICAL_BUDGETS, indices,
                                  disjoint, partition, verify_oof)

BUDGETS = {m: dict(v) for m,v in HISTORICAL_BUDGETS.items()}
BUDGETS['hydra'].update(transform_seed=0, warmstart_seed=0)

def inner_splits(train, labels, groups, records, fold):
    from sklearn.model_selection import GroupKFold
    train=indices(train,len(labels));result=[]
    for a,b in GroupKFold(2).split(train,labels[train],groups[train]):
        fit,held=train[a],train[b];disjoint(fit,held,groups,records)
        if set(labels[fit])!={0,1}:raise ValueError('Inner training lost a class')
        result.append((fit,held))
    verify_oof(train,result,groups,records);return result

def plan(datasets=None):
    selected=dict(DATASETS) if datasets is None else {d:DATASETS[d] for d in datasets}
    units=len(MODELS)*sum(selected.values())
    return dict(schema='hzy_current_whole_path_seed0_v1',seed=0,datasets=selected,models=list(MODELS),arms=list(ARMS),
        experiment_results=len(selected)*len(MODELS)*2,outer_fold_units=units,inner_backbone_fits=2*units,
        outer_backbone_fits=units,total_backbone_fits=3*units,additional_residual_fits=units,budgets=BUDGETS,
        checkpoint='fixed final epoch, existing budgets; no outer validation',
        inner_split='GroupKFold(2), outer membership unchanged',
        calibration='mean sample BCE, no explicit L2; log slope [-5,5], intercept [-20,20]',
        dynamic_route='raw + sigmoid_gate * (calibrated - raw + residual)',
        head=dict(epochs=80,batch=256,lr=.002,weight_decay=.002,l1_mean_penalty=.0002,
                  strength=1.,normal_distance_quantile=.95,gate_softness=.15,pca_components_max=6),
        seed_policy='fixed base seed 0 for every fold, feature, augmentation and backbone; head base seed 0 with source +501/+601 internal offsets',
        head_device='verified server GPU; source historical CPU recipe is numerically checked on same GPU',
        public_parent_cohort=dict(records=13,windows=1357,normal=794,arc=563),self_channel_index=6,
        self_arcnet_fold2_lr=.0001,source='hzy outputs/current_correction_20261109',
        warning='User-authorized fixed base seed0 after diagnostic comparison; historical test exposure; no metric-based tuning; source internal RNG offsets retained')
