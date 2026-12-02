"""Adapt the published RCR model to reviewed external outer folds."""
import argparse,hashlib,json,os,time
from pathlib import Path
import numpy as np
import torch
from arc_bench.models.core.arc_ysqpll.network import Model
from arc_bench.models.core.arc_ysqpll.preprocessing import training_statistics,condition_class_weights
from arc_bench.models.core.arc_ysqpll.augmentation import augment_standardized
from arc_bench.models.core.arc_ysqpll.calibration import fit_affine
from arc_bench.models.core.arc_ysqpll.fold import fold_to_readout
from arc_bench.models.core.arc_ysqpll.input_checks import history_mask

ROOT=DATA=None
from arc_bench.runtime import gpu_base, torch_gpu
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def save(path,obj):
 path.parent.mkdir(parents=True,exist_ok=True);p=path.with_suffix(path.suffix+'.tmp');p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8');os.replace(p,path)
def arrays():
 from .input_checks import validate
 validate(DATA)
 return (np.load(DATA/'inputs.npy',mmap_mode='r'),np.load(DATA/'labels.npy'),np.load(DATA/'groups.npy'),np.load(DATA/'summary.npy',mmap_mode='r'))
def stats(summary,tr):
 mean=np.zeros(36,np.float32);std=np.ones(36,np.float32)
 for lag in range(4):
  valid=tr[summary[tr,32+lag]>.5];cols=slice(8*lag,8*(lag+1))
  if len(valid):mean[cols]=summary[valid,cols].mean(0,dtype=np.float64);std[cols]=np.maximum(summary[valid,cols].std(0,dtype=np.float64),1e-6)
 return mean,std
def batched(ids,size=512):
 parts=list(ids.split(size))
 if len(parts)>1 and len(parts[-1])==1:parts[-2]=torch.cat(parts[-2:]);parts.pop()
 if not parts or len(parts[0])<2:raise ValueError('insufficient training data')
 return parts
def configure(gpu):
 if os.environ.get('CUDA_VISIBLE_DEVICES')!=str(gpu):raise RuntimeError('GPU selection mismatch')
 torch_gpu()
 torch.set_num_threads(2);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
def inner_roles(tr,groups,fold):
 keys=np.unique(groups[tr]);order=np.random.default_rng(205110+fold).permutation(keys);out=[]
 for i in range(2):
  hold=tr[np.isin(groups[tr],order[i::2])];fit=np.setdiff1d(tr,hold)
  if set(groups[fit])&set(groups[hold]) or not len(fit) or not len(hold):raise ValueError('invalid training-internal calibration split')
  out.append((fit,hold))
 if not np.array_equal(np.sort(np.concatenate([v for _,v in out])),np.sort(tr)):raise ValueError('calibration coverage')
 return out
def fit(x,y,groups,summary,tr,predict,run_seed,d):
 gpu_base()
 d.mkdir(parents=True,exist_ok=False);started=time.monotonic();mean,std=training_statistics(x,tr);sm,ss=stats(summary,tr)
 torch.manual_seed(run_seed);torch.cuda.manual_seed_all(run_seed)
 net=Model().cuda();net.set_statistics(mean,std,sm,ss)
 xp=torch.as_tensor((x-mean[None,None,:,None])/std[None,None,:,None],device='cuda');mask=torch.as_tensor(history_mask(DATA,len(y)),device='cuda');sp=torch.as_tensor(np.array(summary,copy=True),device='cuda')
 targets=torch.as_tensor(y,dtype=torch.float32,device='cuda');weights=torch.as_tensor(condition_class_weights(y,groups,tr),device='cuda');ids=torch.as_tensor(tr,device='cuda')
 opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,50,eta_min=1e-5)
 gen=torch.Generator(device='cuda').manual_seed(run_seed+90000);ag=torch.Generator(device='cuda').manual_seed(run_seed+191105);m=torch.as_tensor(mean,device='cuda');s=torch.as_tensor(std,device='cuda');losses=[]
 for epoch in range(50):
  net.train();total=torch.zeros((),device='cuda')
  for ix in batched(ids[torch.randperm(len(ids),device='cuda',generator=gen)]):
   opt.zero_grad(set_to_none=True);xx=augment_standardized(xp[ix],m,s,ag);logits,activity=net(xx,mask[ix],return_activity=True,summary=sp[ix])
   loss=(torch.nn.functional.binary_cross_entropy_with_logits(logits,targets[ix],reduction='none')*weights[ix]).mean()+.001*activity
   loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();total+=loss.detach()*len(ix)
  sched.step();value=float(total)/len(tr)
  if not np.isfinite(value):raise ValueError('nonfinite training loss')
  losses.append(value);save(d/'progress.json',{'epoch':epoch+1,'epochs':50,'loss':value,'seconds':time.monotonic()-started})
 net.eval();output=[]
 with torch.inference_mode():
  for ix in torch.as_tensor(predict,device='cuda').split(512):output.append(net(xp[ix],mask[ix],summary=sp[ix]).cpu().numpy())
 logits=np.concatenate(output);torch.save(net.state_dict(),d/'model.pt');np.savez(d/'preprocessing.npz',mean=mean,std=std,summary_mean=sm,summary_std=ss,fit_indices=tr);np.savez(d/'predictions.npz',indices=predict,logit=logits)
 save(d/'history.json',{'training_loss':losses});save(d/'COMPLETE.json',{'status':'complete','epochs':50,'train_count':len(tr),'seconds':time.monotonic()-started,'seed':run_seed,'hashes':{f:sha(d/f) for f in ('model.pt','preprocessing.npz','predictions.npz','history.json')}})
 del xp,mask,sp,targets,weights,opt,sched
 return net,logits
def train(fold,gpu):
 configure(gpu);x,y,g,summary=arrays();roles=np.load(DATA/f'roles_f{fold}.npz');tr=roles['outer_train'];te=roles['test'];d=ROOT/'runs'/f'fold_{fold+1}';d.mkdir(parents=True,exist_ok=False)
 if set(g[tr])&set(g[te]):raise ValueError('outer group leakage')
 oof=np.full(len(y),np.nan)
 for index,(inner,held) in enumerate(inner_roles(tr,g,fold)):
  net,logits=fit(x,y,g,summary,inner,held,100000+1000+10*fold+index,d/f'inner_{index}');oof[held]=logits;del net;torch.cuda.empty_cache()
 if not np.isfinite(oof[tr]).all() or np.isfinite(oof[te]).any():raise ValueError('calibration includes outer test')
 calibration=fit_affine(oof[tr],y[tr],g[tr])
 if not calibration['success'] or not calibration['certificate']['passed']:raise ValueError('calibration optimization failed')
 save(d/'calibration.json',calibration);np.savez(d/'inner_oof.npz',indices=tr,logit=oof[tr])
 net,raw=fit(x,y,g,summary,tr,tr[:min(1024,len(tr))],1000+fold,d/'outer');folded=fold_to_readout(net,calibration['scale'],calibration['bias']);folded.eval()
 zz=np.load(d/'outer/preprocessing.npz');probe=tr[:min(1024,len(tr))];xp=torch.as_tensor((x[probe]-zz['mean'][None,None,:,None])/zz['std'][None,None,:,None],device='cuda');sp=torch.as_tensor(np.array(summary[probe],copy=True),device='cuda');mask=torch.as_tensor(history_mask(DATA,len(y))[probe],device='cuda')
 with torch.inference_mode():calibrated=np.concatenate([folded(xp[i],mask[i],summary=sp[i]).cpu().numpy() for i in torch.arange(len(probe),device='cuda').split(512)])
 np.testing.assert_allclose(calibrated,calibration['scale']*raw+calibration['bias'],atol=5e-6,rtol=2e-6)
 torch.save(folded.state_dict(),d/'final_calibrated.pt');save(d/'TRAINING_COMPLETE.json',{'status':'complete','fold':fold+1,'physical_gpu':gpu,'parameters':sum(p.numel() for p in net.parameters()),'train_count':len(tr),'test_count':len(te),'hashes':{p:sha(d/p) for p in ('final_calibrated.pt','calibration.json','inner_oof.npz','outer/preprocessing.npz')}})
def test(fold,gpu):
 if (ROOT/'runs'/f'fold_{fold+1}'/'test_metrics.json').exists():raise FileExistsError('Preserve completed test')
 configure(gpu);x,y,g,summary=arrays();d=ROOT/'runs'/f'fold_{fold+1}';frozen=json.loads((ROOT/'FROZEN.json').read_text());rc=json.loads((d/'TRAINING_COMPLETE.json').read_text())
 if sha(d/'final_calibrated.pt')!=frozen['folds'][str(fold+1)] or sha(d/'final_calibrated.pt')!=rc['hashes']['final_calibrated.pt']:raise ValueError('checkpoint changed')
 te=np.load(DATA/f'roles_f{fold}.npz')['test'];z=np.load(d/'outer/preprocessing.npz');net=Model().cuda();net.load_state_dict(torch.load(d/'final_calibrated.pt',map_location='cpu',weights_only=True));net.eval();pred=[]
 with torch.inference_mode():
  for start in range(0,len(te),512):
    ix=te[start:start+512];xx=torch.as_tensor((x[ix]-z['mean'][None,None,:,None])/z['std'][None,None,:,None],device='cuda');sp=torch.as_tensor(np.array(summary[ix],copy=True),device='cuda');mask=torch.as_tensor(history_mask(DATA,len(y))[ix],device='cuda');pred.append(torch.sigmoid(net(xx,mask,summary=sp)).cpu().numpy())
 p=np.concatenate(pred);actual=y[te];dec=p>=.5;tp=int(((actual==1)&dec).sum());tn=int(((actual==0)&~dec).sum());fp=int(((actual==0)&dec).sum());fn=int(((actual==1)&~dec).sum())
 div=lambda a,b:a/b if b else None
 metrics={'n':len(te),'tp':tp,'tn':tn,'fp':fp,'fn':fn,'accuracy':div(tp+tn,len(te)),'precision':div(tp,tp+fp),'recall':div(tp,tp+fn),'f1':div(2*tp,2*tp+fp+fn),'false_positive_rate':div(fp,fp+tn),'false_negative_rate':div(fn,fn+tp)}
 np.savez(d/'test_predictions.npz',indices=te,labels=actual,probability=p);save(d/'test_metrics.json',metrics)
