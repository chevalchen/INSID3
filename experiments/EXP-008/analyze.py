"""Collect atomic rows and compute matched four-fold statistics. Run without --collect on GitHub archives."""
from pathlib import Path
import csv,json,hashlib,sys
import numpy as np
from scipy.stats import rankdata
from groups import *
home=Path(__file__).resolve().parent
res=home/'results'
res.mkdir(exist_ok=True)
ix=NAMES.index
def write(name,rows):
    with (res/(name+'.csv')).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        for row in rows:w.writerow({k:round(float(v),7) if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
def iou(x):return 100.*x[...,0]/x.sum(-1).clip(1)
def collect(f,n,path):
    root=home.parent
    prev=root/'exp007c_f01_01'
    manifest=[root/'insid3_run01/full/manifest.jsonl',prev/'fold1_manifest.jsonl',home/'fold2_manifest.jsonl',home/'fold3_manifest.jsonl'][f]
    pairs=list(map(json.loads,manifest.read_text().splitlines()))
    assert len(pairs)==n
    data=[]
    for i,p in enumerate(pairs):
        with np.load(home/f'rows_fold{f}/{i:04}.npz') as r:
            assert p['seed']==0 and p['index']==i==int(r['index'])
            data.append([r[k] for k in ['counts','scores','params']])
    X,S,P=map(np.stack,zip(*data))
    meta={k:np.array([p[k] for p in pairs]) for k in ('index','query','part','support')}
    history=[]
    if f<2:
        with np.load(prev/path.name) as old:
            for k in meta:assert np.array_equal(meta[k],old[k])
            for j,k in enumerate([0,1,2,3,7]):
                for a,b in [(j,k),(len(PRE)+j,8+k)]:
                    history.append(int(np.all(X[:,a]==old['counts'][:,b],1).sum()))
    with path.open('wb') as file:
        np.savez_compressed(file,**meta,configs=NAMES,counts=X,scores=S,params=P,historical_matches=history)
def ci(y):return np.quantile(y,[.025,.975])
def summary(x,m,boot,fold):
    rows=[]
    for j,key in enumerate(NAMES):
        t,p,n=x[:,j].sum(0)
        lo,hi=ci(boot[:,j])
        rows.append(dict(fold=fold,config=key,n=len(x),C=m[j],low=lo,high=hi,pair_mean=iou(x[:,j]).mean(),
             precision=100*t/max(t+p,1),recall=100*t/max(t+n,1),empty=int((x[:,j,:2].sum(1)==0).sum())))
    return rows
def bootfold(x,p,q):
    w=shared[:,np.searchsorted(universe,q)]
    total=np.zeros((len(w),len(NAMES)))
    rows=[]
    for name in np.unique(p):
        mask=p==name
        assert (w[:,mask].sum(1)>0).all()
        y=iou((w[:,mask]@x[mask].reshape(mask.sum(),-1)).reshape(len(w),-1,3))
        total+=y
        for j,key in enumerate(NAMES):rows.append(dict(part=name,config=key,n=int(mask.sum()),C=y[0,j]))
    write(f'fold{fold}_classes',rows)
    return total/len(np.unique(p))
def diagnostics(S,x):
    for j,b in enumerate(LEVELS):
        values=iou(x[:,[ix(fixed(b,i)+'__pre') for i in range(9)]])
        def ranks(z):
            y=rankdata(z,axis=1)
            return y-y.mean(1,keepdims=True)
        a=ranks(values)
        for k,s in enumerate(SC):
            z=S[:,j,:9,k]
            r=ranks(z)
            den=np.linalg.norm(a,axis=1)*np.linalg.norm(r,axis=1)
            good=den>0
            rho=(a*r).sum(1)[good]/den[good]
            sel=z.argmax(1)
            assert np.array_equal(values[np.arange(len(x)),sel],iou(x[:,ix(b+'__cyc_'+s+'_9__pre')]))
            for i,count in enumerate(np.bincount(sel,minlength=9)):
                diag.append(dict(fold=fold,space=b,score=s,rho=rho.mean(),valid=len(rho),ties_excluded=int((~good).sum()),
                                 tau=TAU[i//3]/100,theta=LEVELS[b][i%3],selected=int(count),pct=100*count/len(x)))
        assert np.array_equal(values.max(1),iou(x[:,ix(b+'__pool9_oracle__pre')]))
diag=[]; allrows=[]; audits={}; boots=[]; matrices=[]
if '--collect' in sys.argv:
    for fold,n in enumerate(N):collect(fold,n,home/f'counts_fold{fold}.zip')
universe=np.unique(np.concatenate([np.load(home/f'counts_fold{f}.zip')['query'] for f in range(4)]))
shared=np.vstack([np.ones(len(universe)),np.random.default_rng(808).multinomial(len(universe),np.full(len(universe),1/len(universe)),size=1000)])
for fold,n in enumerate(N):
    path=home/f'counts_fold{fold}.zip'
    with np.load(path) as d:
        assert list(d['configs'])==NAMES and np.array_equal(d['index'],np.arange(n))
        x=d['counts'].astype(np.int64)
        p,q=d['part'],d['query']
        assert len(set(p))==[31,4,5,16][fold]
        assert x.shape==(n,len(NAMES),3) and x.min()>=0
        assert (x[:,:,0]+x[:,:,2]==(x[:,0,0]+x[:,0,2])[:,None]).all()
        diagnostics(d['scores'],x)
        audits[fold]=dict(n=n,classes=len(set(p)),queries=len(set(q)),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),matches=d['historical_matches'].tolist())
    b=bootfold(x,p,q)
    for j,pre,post in {0:[(0,45.10,45.83),(1,51.61,52.47),(4,52.55,53.49)],1:[(0,52.95,53.30),(2,61.54,61.91)]}.get(fold,[]):
        assert round(b[0,j],2)==pre and round(b[0,len(PRE)+j],2)==post,(fold,j,b[0,j],b[0,len(PRE)+j])
    allrows.extend(summary(x,b[0],b[1:],fold))
    boots.append(b); matrices.append(x)
    print(fold,audits[fold],flush=True)
write('cycle_diagnostics',diag)
write('summary_by_fold',allrows)
B=np.mean(boots,axis=0)
rows=summary(np.concatenate(matrices),B[0],B[1:],'mean')
contrast=[]
for j,row in enumerate(rows):
    key=NAMES[j]
    for f in range(4):row['fold'+str(f)]=boots[f][0,j]
    row.update(best_fixed='',capture_pct='')
    stage=key.split('__')[-1]
    refs=[ix(g+'__'+stage) for g in BASE]
    space=key.split('__')[0]
    if stage=='pre' and space in LEVELS:
        fixed_id=max((ix(fixed(space,i)+'__pre') for i in range(9)),key=lambda k:B[0,k])
        oracle=ix(space+'__pool9_oracle__pre')
        row.update(best_fixed=NAMES[fixed_id],capture_pct=100*(B[0,j]-B[0,fixed_id])/(B[0,oracle]-B[0,fixed_id]))
        refs.extend([fixed_id,ix(space+'__pool9_vote__pre'),ix(space+'__pool9_rand__pre')])
    for k in dict.fromkeys(refs):
        if j==k:continue
        delta=B[:,j]-B[:,k]
        lo,hi=ci(delta[1:])
        contrast.append(dict(method=key,reference=NAMES[k],delta=delta[0],low=lo,high=hi,
                         **{f'fold{f}':v[0,j]-v[0,k] for f,v in enumerate(boots)}))
write('summary_4fold',rows)
write('contrasts_4fold',contrast)
(res/'audit.json').write_text(json.dumps(dict(folds=audits,bootstrap=1000,seed=808,unique_images=len(universe),pre=len(PRE),post=len(CRF)),indent=2)+'\n')
