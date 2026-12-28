"""Audit, aggregate and compare prediction rules on identical episodes."""
from pathlib import Path
import csv, json, hashlib
from collections import defaultdict
import numpy as np

def write(name,rows):
    with (out/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def pct(a,b):
    return 100*a/np.maximum(b,1)

def summary(x,c):
    tab=np.zeros((c.max()+1,*x.shape[1:]),dtype=np.int64)
    np.add.at(tab,c,x)
    t,p,n=tab.transpose(2,0,1)
    return np.stack([pct(t,t+p+n).mean(0),pct(x[:,:,0],x.sum(2)).mean(0),
                     pct(t,t+p).mean(0),pct(t,t+n).mean(0)],1)

out=Path('results')
out.mkdir(exist_ok=True)
plan=json.loads(Path('plan.json').read_text())
assert len(plan)==26660 and len(list(Path('rows').glob('*.json')))==len(plan)-4
groups=defaultdict(list)
names=['original','cycle','main','upper','add2','halo','area_three']
keys=[n+'__'+stage for n in names for stage in ['pre','crf']]
digest=hashlib.sha256()
for i,row in enumerate(plan):
    if row[0]=='pin' and row[3]==2453:continue
    rec=json.loads(Path(f'rows/{i}.json').read_text())
    assert rec['index']==i and rec['q']!=rec['s']
    assert [rec['data'],rec['fold']]==row[:2]
    if row[0]!='paco':
        assert [rec['cls'],rec['q'],rec['s']]==[row[2],str(row[3]),str(row[4])]
    assert list(rec['counts'])==keys
    a=np.array(list(rec['counts'].values()))
    assert (a>=0).all() and (a.sum(1)<=1024**2).all()
    assert (a[:,0]+a[:,2]==rec['gt']).all()
    assert (a[6:8:2,:2]>=a[8:10:2,:2]).all() and (a[8,:2]>=a[2,:2]).all()
    assert (a[10,:2]>=a[8,:2]).all()
    if rec['area']>=205:
        j=6 if rec['area']>=820 else 8
        assert np.array_equal(a[-2:],a[j:j+2])
    digest.update(json.dumps(rec,sort_keys=True).encode())
    groups[tuple(row[:2])].append(rec)

stats=[];audit=[];folds=defaultdict(list);replicates=defaultdict(list)
rng=np.random.default_rng(9)
for (k,f),rows in sorted(groups.items()):
    cat,c=np.unique([r['cls'] for r in rows],return_inverse=True)
    queries,q=np.unique([r['q'] for r in rows],return_inverse=True)
    x=np.array([list(r['counts'].values()) for r in rows])
    assert len(cat)==dict(pin=40,fss=240,paco=[79,82,66,76][f])[k]
    assert len(rows)==dict(pin=14256,fss=2400,paco=2500)[k]
    audit.append(dict(data=k,fold=f,pairs=len(rows),classes=len(cat),queries=len(queries),
                      empty_gt=sum(r['gt']==0 for r in rows),degenerate_support=sum(r['area'] in (0,4096) for r in rows)))
    metrics=summary(x,c)
    folds[k].append(metrics)
    for key,vals in zip(keys,metrics):
        stats.append(dict(data=k,fold=f,method=key,miou=vals[0],pair_iou=vals[1],precision=vals[2],recall=vals[3]))
    # Resample whole classes within folds, keeping methods paired.
    byclass=np.zeros((len(cat),len(keys),3),dtype=np.int64)
    np.add.at(byclass,c,x)
    ciou=pct(byclass[:,:,0],byclass.sum(2))
    boot=rng.integers(len(cat),size=(5000,len(cat)))
    replicates[k].append(ciou[boot].mean(1))
rows=[]
for k,items in folds.items():
    avg=np.mean(items,0)
    sim=np.mean(replicates[k],0)
    for j,key in enumerate(keys):
        b=2+j%2
        low,high=np.percentile(sim[:,j]-sim[:,b],[2.5,97.5])
        rows.append(dict(data=k,method=key,miou=avg[j,0],pair_iou=avg[j,1],precision=avg[j,2],recall=avg[j,3],
                         vs_cycle=avg[j,0]-avg[b,0],lo=low,hi=high))
        if j%2:print(k,key,*np.round([avg[j,0],avg[j,0]-avg[b,0],low,high],3))
write('summary.csv',rows)
write('folds.csv',stats)
(out/'audit.json').write_text(json.dumps(dict(sha256=digest.hexdigest(),groups=audit),indent=2)+'\n')
