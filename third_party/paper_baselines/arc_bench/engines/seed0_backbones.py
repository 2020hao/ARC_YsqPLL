"""Current-source three baselines plus unchanged four local backbones.

Source copies live under models/hzy_current_baselines. Public HYDRA uses the
source primal LP; large self fits retain the previously certified equivalent LP.
"""
import importlib,time,os,platform
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from arc_bench.io import read,write,sha
from . import seed0_local_backbones as old
from .seed0_correction_protocol import BUDGETS

def package(model):return importlib.import_module('arc_bench.models.hzy_current_baselines.'+model+'.network')

def prepare(data,model):
    data=Path(data)
    if not (data/'HZY_PUBLIC.json').exists():return old.prepare(data,model)
    from arc_bench.runtime import torch_gpu
    if model=='fenet':x=old.array(data,'hzy_rgb')
    elif model=='hydra':
        torch_gpu()
        from arc_bench.models.hzy_current_baselines.hydra.features import paper_transform
        x=paper_transform(np.asarray(old.array(data,'hydra_50k')),device='cuda',seed=0)
    elif model=='fusion':x=None
    else:raise ValueError('Public hzy binding supports the three source baselines')
    out=data/'features';out.mkdir(exist_ok=False)
    if x is not None:np.save(out/'x.npy',x)
    write(out/'READY.json',dict(status='ready',model=model,seed=0,data_sha256=sha(data/'READY.json'),
          files={p.name:sha(p) for p in out.iterdir() if p.is_file()}))

def fit(data,model,ids,out,dataset,fold,*,seed=0):
    if model not in ('fenet','fusion') and not (model=='hydra' and dataset=='public'):
        return old.fit(data,model,ids,out,dataset,fold,seed=seed)
    from arc_bench.runtime import server_only,torch_gpu,gpu_base
    server_only();data,out=Path(data),Path(out);out.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter();y=np.load(data/'labels.npy');budget=dict(BUDGETS[model])
    if model=='hydra':
        import torch
        torch.set_num_threads(2)
        x=old.local_array(data,'features/x.npy');net=package(model).Model(transform_seed=0)
        diagnostic=net.fit(x,y,ids,lambda_l1=budget['lambda_l1'])
        np.savez(out/'preprocessing.npz',fit_indices=ids)
        np.savez(out/'model.npz',**net.state);write(out/'solver_diagnostic.json',diagnostic)
        checkpoint='model.npz';execution=dict(host=platform.node(),device='authorized_server_cpu',gpu_uuid=None,physical_gpu=None)
    else:
        torch=torch_gpu();torch.set_num_threads(3)
        cfg=read(data/'BACKBONE_CONFIG.json');tc=cfg['model_training_param']
        assert (tc['epochs'],tc['batch_size'],tc['lr'])==(budget['epochs'],budget['batch'],budget['lr'])
        torch.backends.cudnn.deterministic=cfg['precision']['cudnn_deterministic']
        prep=importlib.import_module('arc_bench.models.hzy_current_baselines.'+model+'.preprocessing')
        loader=SimpleNamespace(labels=y)
        if model=='fenet':loader.rgb=old.local_array(data,'features/x.npy')
        else:
            selected=old.source_ids(data,np.arange(len(y)))
            loader.temporal=old.array(data,'fusion_temporal')[selected]
            loader.spectrum=old.array(data,'fusion_spectrum')[selected]
        state=prep.fit_state(loader,ids,0);host,sp=prep.apply_state(loader,state)
        np.savez(out/'preprocessing.npz',**state)
        required=len(ids)*(host[0].nbytes+(0 if sp is None else sp[0].nbytes)+8)
        free,_=torch.cuda.mem_get_info();resident=required<free-8*1024**3
        if resident:
            x=torch.as_tensor(np.asarray(host[ids]),device='cuda')
            s=None if sp is None else torch.as_tensor(np.asarray(sp[ids]),device='cuda')
            target=torch.as_tensor(y[ids],device='cuda')
        torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        net=package(model).Model(**cfg['model_kwargs']).cuda()
        opt=(torch.optim.Adam if tc['optimizer']=='Adam' else torch.optim.AdamW)(net.parameters(),lr=tc['lr'],weight_decay=tc['wd'])
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,tc['epochs'],eta_min=tc['min_lr']) if tc['scheduler']=='cosine' else None
        generator=torch.Generator().manual_seed(10000+seed);history=[]
        for epoch in range(tc['epochs']):
            net.train();total=torch.zeros((),device='cuda')
            for positions in torch.randperm(len(ids),generator=generator).split(tc['batch_size']):
                if resident:
                    ix=positions.to('cuda');xx=x[ix];ss=None if s is None else s[ix];yy=target[ix]
                else:
                    ix=ids[positions.numpy()];xx=torch.as_tensor(np.asarray(host[ix]),device='cuda')
                    ss=None if sp is None else torch.as_tensor(np.asarray(sp[ix]),device='cuda');yy=torch.as_tensor(y[ix],device='cuda')
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16,enabled=cfg['precision']['autocast']=='bfloat16'):
                    z=net(xx,ss)
                loss=torch.nn.functional.cross_entropy(z.float(),yy);loss.backward();opt.step();total+=loss.detach()*len(positions)
            if scheduler:scheduler.step()
            value=float(total)/len(ids)
            if not np.isfinite(value):raise ValueError('Nonfinite epoch loss')
            history.append(dict(epoch=epoch+1,loss=value));write(out/'history.json',history)
        torch.save(net.state_dict(),out/'model.pt');checkpoint='model.pt'
        write(out/'CONFIG.json',cfg)
        write(out/'INPUT_PIPELINE.json',dict(train_only_gpu_cache=resident,required_bytes=required,seed=seed,shuffle_seed=10000+seed))
        execution=dict(host=platform.node(),device='cuda',gpu_uuid=gpu_base(),physical_gpu=int(os.environ['CUDA_VISIBLE_DEVICES']))
    write(out/'COMPLETE.json',dict(status='complete',model=model,seed=seed,budget=budget,execution=execution,
        training_seconds=time.perf_counter()-start,fit_indices=ids.tolist(),checkpoint=checkpoint,
        files={str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()},
        outer_test_accessed=False,data_sha256=sha(data/'READY.json')))

def predict(data,model,ids,run):
    if model not in ('fenet','fusion'):return old.predict(data,model,ids,run)
    from arc_bench.runtime import torch_gpu
    data,run=Path(data),Path(run);receipt=read(run/'COMPLETE.json')
    for name,digest in receipt['files'].items():
        if sha(run/name)!=digest:raise ValueError('Changed checkpoint/preprocessor')
    if receipt['data_sha256']!=sha(data/'READY.json'):raise ValueError('Different input')
    torch=torch_gpu();cfg=read(run/'CONFIG.json')
    torch.backends.cudnn.deterministic=cfg['precision']['cudnn_deterministic']
    net=package(model).Model(**cfg['model_kwargs']).cuda()
    net.load_state_dict(torch.load(run/'model.pt',map_location='cuda',weights_only=True));net.eval()
    with np.load(run/'preprocessing.npz') as z:state=dict(z)
    values=[]
    with torch.inference_mode():
        for chosen in old.chunks(ids,BUDGETS[model]['batch']):
            x,sp=old.batch_inputs(data,model,chosen,state)
            xx=torch.as_tensor(np.array(x,copy=True),device='cuda')
            ss=None if sp is None else torch.as_tensor(np.array(sp,copy=True),device='cuda')
            # hzy run.py predicts outside the training autocast context.
            z=net(xx,ss);values.append((z[:,1]-z[:,0]).cpu().numpy())
    result=np.concatenate(values)
    if not np.isfinite(result).all():raise ValueError('Nonfinite margin')
    return result
