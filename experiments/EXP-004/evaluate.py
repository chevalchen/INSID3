"""Run the full recipes on fixed EXP-003 partitions. Only allow ablations after the 2 point gate."""
import csv, io, json, time, zipfile
from pathlib import Path
import torch
import torch.nn.functional as F
import numpy as np
from methods import scores,FULL

work=Path(__file__).resolve().parent
old=work.parent/'exp003_tree_01'
files={int(f.stem):f for f in old.glob('*/snap/*.npz')}
with zipfile.ZipFile(old/'export2500.zip') as z:
    ref={int(r['index']):r for r in csv.DictReader(io.TextIOWrapper(z.open('episodes.csv'))) if r['group']=='gain_5'}
assert len(files)==len(ref)==2500
torch.set_num_threads(2)
cache=work/'cache'
preds=work/'predictions'
preds.mkdir(exist_ok=True)
def aggregate(rows,name):
    x={}
    for r in rows:
        if r['group']==name:
            x.setdefault(r['part'],np.zeros(3,np.int64))[:]+=np.array([r['tp'],r['fp'],r['fn']])
    assert len(x)==31
    return np.mean([100*t[0]/max(1,t.sum()) for t in x.values()])

def evaluate(i,ablate=False):
    path=cache/f'{i:04}.npz'
    deadline=time.time()+3600
    while not path.exists():
        if time.time()>deadline:raise RuntimeError(('missing',i))
        time.sleep(2)
    with np.load(path) as src:
        d=dict(src)
    label=d['z']
    assert len(d['r'])==int(ref[i]['n_clusters']) and d['seed']==int(ref[i]['seed'])
    opts,continuous,fallback=scores(d,ablate)
    names=list(opts)
    if ablate: names=['E1','E2','E3','E4']
    selected=np.stack([opts[m] for m in names])
    grids=torch.from_numpy(selected[:,label])
    pred=F.interpolate(grids.float().unsqueeze(1),size=(1024,1024),mode='bilinear',align_corners=False)[:,0]>.5
    with np.load(files[i]) as f:
        gt=torch.from_numpy(np.unpackbits(f['gt']).reshape(1024,1024).astype(bool))
        if not ablate:
            assert np.array_equal(np.packbits(pred[0].numpy()),f['gain_5'])
    tp=(pred & gt).sum((1,2),dtype=torch.int32).numpy()
    fn=int(gt.sum())-tp
    fp=pred.sum((1,2),dtype=torch.int32).numpy()-tp
    rows=[]
    for j,g in enumerate(names):
        if g=='E0':
            assert [int(tp[j]),int(fp[j]),int(fn[j])]==[int(ref[i]['C_'+k]) for k in ('tp','fp','fn')],i
        rows.append(dict(index=i,part=ref[i]['part'],query=ref[i]['query'],support=ref[i]['support'],
                    group=g,tp=int(tp[j]),fp=int(fp[j]),fn=int(fn[j]),
                    selected=int(selected[j].sum()),fallback=int(fallback and g not in ('E0','E1')),
                    changed=int(not np.array_equal(opts[g],opts['E0'])),npos=int(d['npos']),nneg=int(d['nneg']),
                    candidates=int((d['r']>0).sum())))
    np.savez_compressed(preds/(f'{i:04}'+('_extra' if ablate else '')+'.npz'),
                        **{g:np.packbits(grids[j].numpy()) for j,g in enumerate(names)})
    return rows
def run(phase,ablate):
    rows=[]
    with (work/(phase+'.csv')).open('w',newline='') as f:
        for i in range(2500):
            batch=evaluate(i,ablate)
            if i==0:
                writer=csv.DictWriter(f,fieldnames=list(batch[0]),lineterminator='\n')
                writer.writeheader()
            writer.writerows(batch)
            rows.extend(batch)
            if i in (0,10) or (i+1)%100==0:
                print(phase,i+1,flush=True)
                f.flush()
    return rows

def package(rows,gate):
    groups=['E0',*FULL]+(['E1','E2','E3','E4'] if gate['ablate'] else [])
    table={(r['index'],r['group']):r for r in rows}
    assert len(table)==len(rows)==2500*len(groups)
    best=gate['best']
    def iou(i,g):
        t=table[i,g]
        return 100*t['tp']/max(1,t['tp']+t['fp']+t['fn'])
    delta=lambda i:iou(i,best)-iou(i,'E0')
    choices=[]
    for sign in (1,-1):
        ids=[i for i in range(2500) if sign*delta(i)>5 and
             .035<(table[i,best]['tp']+table[i,best]['fn'])/1024**2<.45]
        if not ids:continue
        target=np.median([delta(i) for i in ids])
        for i in sorted(ids,key=lambda j:abs(delta(j)-target)):
            with np.load(files[i]) as f:
                if min(*f['query'].shape[:2],*f['support'].shape[:2])>=100:
                    choices.append(i)
                    break
    gate['examples']=choices
    (work/'gate.json').write_text(json.dumps(gate,indent=2))
    print(gate)
    with zipfile.ZipFile(work/'export004.zip','w',compression=zipfile.ZIP_DEFLATED) as dst:
        for name in ['gate.json','main.csv']+(['ablation.csv'] if gate['ablate'] else []):
            dst.write(work/name,name)
        for i in choices:
            with np.load(files[i]) as f, np.load(preds/f'{i:04}.npz') as pr:
                snap={k:f[k] for k in ('query','gt','support','supmask','p','gain_5')}
                snap['new']=pr[best]
                with np.load(cache/f'{i:04}.npz') as d:
                    _,maps,fb=scores(d)
                    if not fb:snap['score']=maps[best][d['z']]
                b=io.BytesIO()
                np.savez(b,**snap)
                dst.writestr(f'viz/{i:04}.npz',b.getvalue())

if __name__=='__main__':
    rows=run('main',False)
    metrics={g:float(aggregate(rows,g)) for g in ('E0',*FULL)}
    assert abs(metrics['E0']-50.21695628797356)<1e-8
    best=max(FULL,key=metrics.get)
    gate=dict(scores=metrics,best=best,ablate=metrics[best]-metrics['E0']>=2.,threshold=metrics['E0']+2.)
    print('measured',gate,flush=True)
    if gate['ablate']:
        extra=run('ablation',True)
        rows+=extra
        metrics.update({g:float(aggregate(extra,g)) for g in ['E1','E2','E3','E4']})
    package(rows,gate)
    print('done')
