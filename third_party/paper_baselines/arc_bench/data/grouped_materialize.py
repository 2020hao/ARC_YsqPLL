"""Produce model datasets from validated cache; no model training."""
from collections import Counter, defaultdict
import hashlib,json
from pathlib import Path
import numpy as np
from scipy.signal import butter,sosfiltfilt
from arc_bench.models.baselines.arc1dcnn.preprocessing import wiener
from arc_bench.io import sha as hash_file
from arc_bench.models.baselines.rwham.preprocessing import rpm
from arc_bench.models.baselines.wavelet_resnet50.preprocessing import indexed_image,variants
from arc_bench.models.baselines.wavelet_resnet50.preprocessing import from_decomposition

ROOT=None
SPLITS=('train','validation','test')

def write(path,obj): path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')
def main():
    rows=[json.loads(s) for s in (ROOT/'input_manifest.jsonl').read_text(encoding='utf8').splitlines()]
    manifest=json.loads((ROOT/'signals_manifest.json').read_text(encoding='utf8'))
    cache={r['record_id']:r for r in manifest}
    assert len(rows)==len(cache)==450
    owners=defaultdict(set)
    for r in rows:
        if r['channel_index']!=6 or r['sample_rate']!=2000000:raise ValueError('invalid input channel/rate')
        owners[('background',tuple(sorted(r['backgrounds'])))].add(r['split'])
        for source in r.get('source_record_original',[]):owners[('source',source['path'])].add(r['split'])
    if any(len(v)!=1 for v in owners.values()):raise ValueError('background or physical-source leakage')
    for field in ('record_id','folder','background_combo_id'):
        groups=defaultdict(set)
        for r in rows: groups[r[field]].add(r['split'])
        if any(len(v)!=1 for v in groups.values()):raise ValueError('split overlap: '+field)
    for r in rows:
        if r['target'] in ('微波炉','台灯','电视'):raise ValueError('excluded target')
        if hash_file(ROOT/'signals_v3'/f"{r['record_id']}.npz")!=cache[r['record_id']]['sha256']:raise ValueError('cache hash mismatch')
    # Only training normal windows contribute to the noise spectrum.
    counts=Counter();noise=defaultdict(lambda:np.zeros(1001,dtype=np.float64));sos=butter(5,1000,btype='highpass',fs=100000,output='sos')
    for r in rows:
        if r['split']!='train':continue
        with np.load(ROOT/'signals_v3'/f"{r['record_id']}.npz") as z:
            x=z['base100k_x'];y=z['base100k_y'];key=r['target']+'/'+r['background_combo_id']
            for start in range(0,len(y),512):
                normal=x[start:start+512][y[start:start+512]==0]
                if len(normal):
                    high=sosfiltfilt(sos,normal.astype(np.float64),axis=-1)
                    noise[key]+=(np.abs(np.fft.rfft(high,axis=-1))**2).sum(axis=0);counts[key]+=len(normal)
    keys=sorted(noise);bank=np.stack([noise[k]/counts[k] for k in keys]); fallback=np.average(bank,axis=0,weights=[counts[k] for k in keys]);bank=np.concatenate([bank,fallback[None,:]])
    index={k:i for i,k in enumerate(keys)}
    out=ROOT/'arc1_data';out.mkdir(exist_ok=False);np.save(out/'noise_train_only.npy',bank)
    write(out/'noise_summary.json',{'conditions':keys+['GLOBAL_TRAIN_NORMAL_FALLBACK'],'counts':dict(counts),'noise_sha256':hash_file(out/'noise_train_only.npy')})
    for part in SPLITS:
        selected=[r for r in rows if r['split']==part]
        for method in ('arcnet','arc1','rpm','wavelet'):
            directory=ROOT/(method+'_data');directory.mkdir(exist_ok=True)
            n=sum(cache[r['record_id']]['counts']['wavelet' if method=='wavelet' else 'base100k' if method in ('arc1','rpm') else 'arcnet'] for r in selected)
            mult=20 if method=='wavelet' and part=='train' else 1
            shape={'arcnet':(n,200),'arc1':(n,2000),'rpm':(n,100,100),'wavelet':(n*mult,100,100,3)}[method]
            dtype=np.uint8 if method in ('rpm','wavelet') else np.float32
            xp=directory/f'{part}_x.npy'; yp=directory/f'{part}_y.npy'
            xout=np.lib.format.open_memmap(xp,mode='w+',dtype=dtype,shape=shape);yout=np.lib.format.open_memmap(yp,mode='w+',dtype=np.int64,shape=(n*mult,))
            manifests=[];offset=0
            for r in selected:
                rid=r['record_id'];condition=r['target']+'/'+r['background_combo_id']
                with np.load(ROOT/'signals_v3'/f'{rid}.npz') as z:
                    kind='wavelet' if method=='wavelet' else 'base100k' if method in ('arc1','rpm') else 'arcnet'
                    xs,ys,starts=z[kind+'_x'],z[kind+'_y'],z[kind+'_start']
                if method=='arc1':xs=wiener(xs,bank[index.get(condition,len(keys))])
                elif method=='rpm':xs=np.stack([rpm(v) for v in xs])
                for i,(sig,label,start) in enumerate(zip(xs,ys,starts)):
                    if method=='wavelet':
                        orig,compressed,_=from_decomposition(sig)
                        if part=='train':
                            seed=int.from_bytes(hashlib.sha256(f'{rid}:{int(start)}:2026'.encode()).digest()[:8],'big')
                            batch=np.concatenate((variants(orig,seed),variants(compressed,seed)))
                        else:batch=indexed_image(orig)[None,:]
                    else:batch=sig[None,:]
                    xout[offset:offset+len(batch)]=batch;yout[offset:offset+len(batch)]=label
                    for variant in range(len(batch)):
                        manifests.append({'record_id':rid,'folder':r['folder'],'target':r['target'],
                            'background_combo_id':r['background_combo_id'],'split':part,'label':int(label),
                            'start_sample':int(start),'window_index':int(start)//(200000 if method=='wavelet' else 40000),
                            'variant':variant})
                    offset+=len(batch)
            if offset!=len(yout):raise ValueError('prepared count mismatch')
            xout.flush();yout.flush();del xout,yout
            mpath=directory/f'{part}.jsonl';mpath.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in manifests),encoding='utf8')
            labels=np.load(yp,mmap_mode='r');target_counts=Counter(r['target'] for r in selected)
            meta={'part':part,'records':len(selected),'record_count':len(selected),'windows':len(labels),
                  'class_counts':dict(Counter(str(int(v)) for v in labels)),'targets':dict(target_counts),
                  'x_sha256':hash_file(xp),'y_sha256':hash_file(yp),'manifest_sha256':hash_file(mpath),
                  'split':'original background-condition grouping; no boundary-crossing windows',
                  'excluded_targets':['微波炉','台灯','电视']}
            if method=='arc1':meta['noise_sha256']=hash_file(directory/'noise_train_only.npy')
            write(directory/f'{part}_summary.json',meta)
            print(part,method,'samples',len(labels),flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();ROOT=a.root;main()
