"""Verify packed data and compute matched-budget Fold 0 metrics without re-running DINOv3."""
from pathlib import Path
from collections import defaultdict
import csv, gzip, io, zipfile, sys
import numpy as np
from cuts import METHODS, BUDGETS

root=Path(__file__).resolve().parent
n=int(sys.argv[1])
out=root/('results' if n==2500 else f'pilot{n}')
out.mkdir(exist_ok=True)
source=root/f'export{n}.zip'
z=zipfile.ZipFile(source if source.exists() else root/f'counts{n}.zip')
def read(name):
    return csv.DictReader(io.TextIOWrapper(z.open(name),encoding='utf8',newline=''))
def write(name,rows):
    with (out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def iou(x):
    return 100*x[...,0]/x.sum(-1).clip(1)
def wdl(x):
    return int((x>1e-8).sum()),int((abs(x)<=1e-8).sum()),int((x< -1e-8).sum())
def bootstrap(x,p,q):
    u,idx=np.unique(q,return_inverse=True)
    ids=np.random.default_rng(2003).multinomial(len(u),np.full(len(u),1/len(u)),size=1000)
    total=np.zeros((len(ids),x.shape[1]))
    valid=np.ones(len(ids),bool)
    for label in np.unique(p):
        mask=p==label
        val=ids[:,idx[mask]].astype(float)
        valid&=val.sum(1)>0
        total+=iou((val@x[mask].reshape(mask.sum(),-1)).reshape(len(ids),-1,3))
    return total[valid]/len(np.unique(p))
names=['base']+[m+'_'+str(b) for b in BUDGETS for m in METHODS]+['tau70']
ix=names.index
X=np.empty((n,len(names),3,3),np.int64)
K=np.empty((n,len(names)),np.int64)
G=np.zeros_like(K,dtype=float)
picks=defaultdict(dict)
nodes=defaultdict(dict)
rows=defaultdict(dict)
for r in read('nodes.csv'):
    i,t=int(r['index']),int(r['node'])
    assert t not in nodes[i]
    a,b=int(r['nl']),int(r['nr'])
    assert abs(a*b/(a+b)*(float(r['pl'])-float(r['pr']))**2-float(r['gain']))<1e-8
    nodes[i][t]=r
for r in read('episodes.csv'):
    i,g=int(r['index']),r['group']
    assert g not in rows[i]
    rows[i][g]=r
    j=ix(g)
    K[i,j]=int(r['n_clusters'])
    X[i,j]=[[int(r[s+'_'+k]) for k in ('tp','fp','fn')] for s in 'ABC']
    ids=set(map(int,filter(None,r['parents'].split('|'))))
    assert int(r['options'])==len(nodes[i]) and len(ids)==int(r['added'])
    for parent,info in nodes[i].items():
        for c in ['left','right']:
            if int(info[c]) in ids: assert parent in ids
    picks[i][g]=ids
    G[i,j]=sum(float(nodes[i][t]['gain']) for t in ids)
assert len(rows)==n and all(set(rows[i])==set(names) for i in range(n))
assert np.all(iou(X[:,:,0])+1e-8>=iou(X[:,0:1,0]))
assert np.all((X[:,:,:,0]+X[:,:,:,2])==(X[:,0:1,0:1,0]+X[:,0:1,0:1,2]))
assert np.all(X>=0)
for b in BUDGETS:
    ind=[ix(m+'_'+str(b)) for m in METHODS]
    expected=np.minimum(K[:,-1],K[:,0]+b)
    assert (K[:,ind]==expected[:,None]).all()
    assert np.all(G[:,ind]<=G[:,ix('dp_'+str(b)),None]+1e-6)
meta=[rows[i]['base'] for i in range(n)]
p=np.array([r['part'] for r in meta])
q=np.array([r['query'] for r in meta])
hist=defaultdict(int)
prior=root.parent/'EXP-002/batch/episodes.csv'
with (prior.open() if prior.exists() else gzip.open(str(prior)+'.gz','rt')) as f:
    for r in csv.DictReader(f):
        i,g=int(r['index']),r['group']
        if i>=n or g not in ('base','tau70','tree_3','tree_5'):continue
        item=rows[i][g]
        assert all(r[k]==item[k] for k in ['part','query','support'])
        if r['added']==item['added']:
            assert all(r[s+'_'+k]==item[s+'_'+k] for s in 'ABC' for k in ['tp','fp','fn']),(i,g)
            hist[g]+=1
assert hist['base']==hist['tau70']==n
print(n,'pairs',len(np.unique(p)),'parts',len(np.unique(q)),'queries',dict(hist),'checks')
scores=iou(np.stack([X[p==c].sum(0) for c in np.unique(p)]))
macro=scores.mean(0)
actual=iou(X[:,:,2])
def row(j):
    g=names[j]
    tp,fp,fn=X[:,j,2].sum(0)
    w,t,l=wdl(actual[:,j]-actual[:,0])
    return dict(group=g,n=n,n_query=len(np.unique(q)),n_class=len(np.unique(p)),
                clusters=K[:,j].mean(),added=(K[:,j]-K[:,0]).mean(),
                A=macro[j,0],B=macro[j,1],C=macro[j,2],vs_base=macro[j,2]-macro[0,2],
                pair_mean=actual[:,j].mean(),precision=100*tp/(tp+fp),recall=100*tp/(tp+fn),
                empty=int((X[:,j,2,:2].sum(-1)==0).sum()),win=w,tie=t,loss=l,mean_gain=G[:,j].mean())
write('summary',[row(j) for j in range(len(names))])
write('classes',[dict(part=c,n=int((p==c).sum()),**dict(zip(names,scores[j,:,2]))) for j,c in enumerate(np.unique(p))])
for j,g in enumerate(names):
    print(f'{g:14s}',*('%5.2f'%v for v in [K[:,j].mean(),*macro[j],G[:,j].mean()]))

boot=bootstrap(X[:,:,2],p,q) if n==2500 else None
pairs=[(g,'base') for g in names[1:]]
for b in BUDGETS:
    g='gain_'+str(b)
    pairs.extend((g,m+'_'+str(b)) for m in METHODS if m!='gain')
    pairs.extend([(g,'tau70'),('dp_'+str(b),'tau70'),('dp_'+str(b),'tree_'+str(b))])
pairs.extend([('gain_10','gain_5'),('gain_5','gain_3'),('dp_10','dp_5')])
contrasts=[]
for g,h in pairs:
    j,k=ix(g),ix(h)
    diff=actual[:,j]-actual[:,k]
    w,t,l=wdl(diff)
    a,b,c=wdl(scores[:,j,2]-scores[:,k,2])
    lo,hi=np.quantile(boot[:,j]-boot[:,k],[.025,.975]) if boot is not None else ('','')
    contrasts.append(dict(method=g,reference=h,delta=macro[j,2]-macro[k,2],low=lo,high=hi,
        delta_A=macro[j,0]-macro[k,0],delta_B=macro[j,1]-macro[k,1],
        win=w,tie=t,loss=l,parts_won=a,parts_tied=b,parts_lost=c,
        different_cut=sum(picks[i][g]!=picks[i][h] for i in range(n))))
    if boot is not None and g.startswith(('gain','dp')) and h in ['tree_5','tau70','gap_5','candidate_5','shuffled_5','nn_5','dp_5','tree_10']:
        print(g,h, np.round([macro[j,2]-macro[k,2],lo,hi],3),w,t,l)
write('contrasts',contrasts)
diagnostics=[]
for g,h in [('gain_5','tree_5'),('gain_5','base'),('gain_5','tau70'),('gain_10','tree_10'),('dp_5','gain_5')]:
    j,k=ix(g),ix(h)
    d=iou(X[:,j])-iou(X[:,k])
    for threshold,mask in [('all',np.ones(n,dtype=bool)),('A > 5',d[:,0]>5),
                           ('A < -5',d[:,0]<-5),('A equal',abs(d[:,0])<1e-8)]:
        if not mask.any(): continue
        w,t,l=wdl(d[mask,2])
        diagnostics.append(dict(group=g,reference=h,delta_A_filter=threshold,n=int(mask.sum()),
            C_won=w,C_tied=t,C_lost=l,mean_delta_A=d[mask,0].mean(),mean_delta_C=d[mask,2].mean()))
write('diagnostics',diagnostics)
write('audit',[dict(n=n,node_count=sum(map(len,nodes.values())),rows=n*len(names),
                   usable_boot=len(boot) if boot is not None else 0,**hist)])
