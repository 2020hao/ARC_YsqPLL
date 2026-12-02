"""Versioned current-source bindings; existing grouped membership is immutable."""
from pathlib import Path
import shutil
import numpy as np
from arc_bench.io import read,write,sha,rows,write_rows
from arc_bench.engines.seed0_correction_protocol import inner_splits,partition

def validate(data):
    from .corrected_seven import validate as original_validate
    return original_validate(data)

def seal(data,coverage,extra=None):
    files={str(p.relative_to(data)):sha(p) for p in data.iterdir() if p.is_file() and p.name!='READY.json'}
    write(data/'READY.json',dict(status='ready',coverage=coverage,files=files,**(extra or {})))

def bind_public_three(root,previous,hzy):
    from arc_bench.runtime import server_only
    import pandas as pd,yaml
    server_only();root,previous,hzy=Path(root),Path(previous),Path(hzy)
    source=read(hzy/'SOURCE_MANIFEST.json')
    for name,spec in source.items():
        if sha(hzy/name)!=spec['sha256']:raise ValueError('Source export changed: '+name)
    t=pd.read_csv(hzy/'data/cycles.csv');fixed=pd.read_csv(hzy/'data/fixed20_cycles.csv')
    keep=np.load(hzy/'data/reviewed.npy');origins=read(hzy/'data/RAW_ORIGINS.json')
    assert len(keep)==1357 and t.iloc[keep].label.value_counts().to_dict()=={0:794,1:563}
    assert t.sample_id.equals(fixed.sample_id) and t.label.equals(fixed.label)
    cfg=yaml.safe_load((hzy/'configs/models.yaml').read_text())
    names={'fenet':('ArcFENet','ArcFENet_Baseline'),'fusion':('Fusion-current','ArcFusionNet_Current_Baseline'),
           'hydra':('HYDRA','HYDRA_Baseline')}
    audits={}
    for model,(name,cfg_name) in names.items():
        old=previous/'data/public'/model;data=root/'data/public'/model;data.mkdir(parents=True,exist_ok=False)
        windows=rows(old/'windows.jsonl');y=np.load(old/'labels.npy')
        assert [w['parent_sample_id'] for w in windows]==t.iloc[keep].sample_id.tolist()
        np.testing.assert_array_equal(y,t.iloc[keep].label)
        records=np.load(old/'records.npy');groups=t.iloc[keep].condition_key.to_numpy(dtype=str)
        np.save(data/'labels.npy',y);np.save(data/'records.npy',records)
        np.save(data/'groups.npy',groups);np.save(data/'isolation_groups.npy',groups)
        np.save(data/'source_indices.npy',np.arange(len(y)))
        np.save(data/'dynamic.npy',np.load(hzy/'data/dynamic.npy')[keep])
        np.testing.assert_array_equal(np.load(data/'dynamic.npy'),np.load(old/'dynamic.npy'))
        shifted=0
        for w,source_index in zip(windows,keep):
            row=fixed.iloc[source_index];o=origins[str(int(row.record_id))]
            start=round((row.start_seconds-o['time_origin'])*o['fs'])
            stop=round((row.end_seconds-o['time_origin'])*o['fs'])
            assert stop-start==20000
            shifted+=int(start!=w['start_sample'])
            w.update(previous_start_sample=w['start_sample'],start_sample=start,duration_samples=20000,
                     backbone_end_sample=stop,hzy_row_index=int(source_index),
                     hzy_start_seconds=float(row.start_seconds),hzy_end_seconds=float(row.end_seconds),
                     window_source='hzy source fixed20 completed-window selection; decision anchor retained')
        write_rows(data/'windows.jsonl',windows)
        if (old/'record_manifest.jsonl').exists():shutil.copyfile(old/'record_manifest.jsonl',data/'record_manifest.jsonl')
        specs={}
        pairs={'fenet':{'hzy_rgb':'rgb.npy'},'hydra':{'hydra_50k':'rectified50k.npy'},
               'fusion':{'fusion_temporal':'temporal.npy','fusion_spectrum':'spectrum.npy'}}[model]
        for key,filename in pairs.items():
            array=np.load(hzy/'data'/filename,mmap_mode='r')[keep]
            p=data/(key+'.npy');np.save(p,array)
            specs[key]=dict(path=str(p),sha256=sha(p),shape=list(array.shape),dtype=str(array.dtype))
        write(data/'arrays.json',specs)
        write(data/'BACKBONE_CONFIG.json',cfg[cfg_name])
        roles_audit=[]
        for f in range(5):
            with np.load(old/f'roles_f{f}.npz') as z:tr,te=z['outer_train'],z['test']
            partition(tr,te,groups,records);inner=inner_splits(tr,y,groups,records,f)
            role=dict(outer_train=tr,test=te)
            for i,(fit,held) in enumerate(inner):
                role[f'inner{i}_train']=fit;role[f'inner{i}_held']=held
                ref=np.load(hzy/f'reference/runs/zenodo5501527/{name}/f{f}/inner{i}/indices.npz')
                np.testing.assert_array_equal(keep[fit],ref['train']);np.testing.assert_array_equal(keep[held],ref['test'])
            ref=np.load(hzy/f'reference/runs/zenodo5501527/{name}/f{f}/outer/indices.npz')
            np.testing.assert_array_equal(keep[tr],ref['train']);np.testing.assert_array_equal(keep[te],ref['test'])
            np.savez(data/f'roles_f{f}.npz',**role)
            roles_audit.append(dict(fold=f,train=len(tr),test=len(te),outer_membership_unchanged=True,inner_matches_hzy=True))
        audit=dict(source='hzy current_correction_20261109',samples=len(y),records=13,window_start_differences=shifted,
                   dynamic_bitwise_equal=True,roles=roles_audit,source_export_sha256=sha(hzy/'SOURCE_MANIFEST.json'))
        write(data/'HZY_PUBLIC.json',audit)
        coverage=read(old/'READY.json')['coverage'];seal(data,coverage,dict(schema='current_source_seed0_v1',hzy_reference=audit))
        audits[model]=audit
    write(root/'PUBLIC_THREE_INPUT_AUDIT.json',audits)

def bind_existing(root,previous,dataset,models,hzy=None):
    """Other backbones/self CH6 keep their existing inputs; only inner OOF changes."""
    from arc_bench.runtime import server_only
    server_only();root,previous=Path(root),Path(previous)
    for model in models:
        old=previous/'data'/dataset/model;data=root/'data'/dataset/model
        data.mkdir(parents=True,exist_ok=False)
        for p in old.iterdir():
            if p.is_file() and p.name!='READY.json' and not p.name.startswith('roles_f'):
                shutil.copyfile(p,data/p.name)
        y=np.load(data/'labels.npy');groups=np.load(data/'isolation_groups.npy');records=np.load(data/'records.npy')
        for p in sorted(old.glob('roles_f*.npz')):
            f=int(p.stem.removeprefix('roles_f'))
            with np.load(p) as z:tr,te=z['outer_train'],z['test']
            partition(tr,te,groups,records);role=dict(outer_train=tr,test=te)
            for i,(fit,held) in enumerate(inner_splits(tr,y,groups,records,f)):
                role[f'inner{i}_train']=fit;role[f'inner{i}_held']=held
            np.savez(data/p.name,**role)
        if model in ('fenet','fusion'):
            import yaml
            cfg=yaml.safe_load((Path(hzy)/'configs/models.yaml').read_text())
            key='ArcFENet_Baseline' if model=='fenet' else 'ArcFusionNet_Current_Baseline'
            write(data/'BACKBONE_CONFIG.json',cfg[key])
        seal(data,read(old/'READY.json')['coverage'],dict(schema='current_source_seed0_v1',source_binding_sha256=sha(old/'READY.json')))
