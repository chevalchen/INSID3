"""Recheck matched counts, first-stage agreement, subgroup metrics and query-block intervals."""
import csv, gzip
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np

root=Path(__file__).parent
data=root/'batch'
budgets=['1','2','3','5','flip','agree']
methods=['tree','cut','sem','cov','rnd']
names=['base','tau70']+[f'{m}_{b}' for b in budgets for m in methods]+['sign_1','paired_cut_1']
ix=names.index
keys=[s+'_'+c for s in 'ABC' for c in ['tp','fp','fn']]


def records(path):
    stream = path.open(encoding='utf-8-sig',newline='') if path.exists() else gzip.open(str(path)+'.gz','rt',encoding='utf-8-sig',newline='')
    with stream as f:
        yield from csv.DictReader(f)


def save(name,rows):
    with (data/(name+'.csv')).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,rows[0].keys(),lineterminator=chr(10))
        w.writeheader()
        w.writerows(rows)


def iou(x):
    return 100*x[...,0]/np.maximum(1,x.sum(-1))


def wdl(x):
    return [int((x>1e-9).sum()),int((np.abs(x)<=1e-9).sum()),int((x< -1e-9).sum())]


def audit(n):
    X=np.zeros((n,len(names),3,3),np.int64)
    K=np.zeros((n,len(names)),int)
    change=np.zeros_like(K)
    parts,queries,options=[],[],[]
    parent=np.empty(K.shape,object)
    pool=defaultdict(dict)
    for c in records(data/'candidates.csv'):
        i=int(c['index'])
        assert int(c['parent']) not in pool[i]
        pool[i][int(c['parent'])]=c
    prev={(int(r['index']),['base','tau70','rnd_1','cut_1','sem_1','cov_1'][int(r['group'][1])]):r
          for r in records(root/'pilot/episodes.csv')}
    verified=0
    for t,r in enumerate(records(data/'episodes.csv')):
        i,j=divmod(t,len(names))
        assert int(r['index'])==i and r['group']==names[j]
        if not j:
            parts.append(r['part'])
            queries.append(r['query'])
            options.append(int(r['options']))
        assert r['part']==parts[i] and r['query']==queries[i] and int(r['options'])==options[i]==len(pool[i])
        X[i,j]=np.array([int(r[k]) for k in keys]).reshape(3,3)
        K[i,j]=int(r['n_clusters'])
        assert K[i,j]-K[i,0]==int(r['added'])
        change[i,j]=int(r['mask_changed'])
        parent[i,j]=tuple(map(int,r['parents'].split('|'))) if r['parents'] else ()
        if (i,names[j]) in prev:
            q=prev[i,names[j]]
            assert all(r[k]==q[k] for k in keys+['query','support','n_clusters','part','seed','mask_changed']), (i,names[j])
            verified+=1
    assert t+1==n*len(names) and verified==min(n,155)*6
    target=X[:,:,:,0]+X[:,:,:,2]
    assert np.all(target==target[:,0:1,0:1]) and X.min()>=0
    assert np.all(iou(X[:,:,0])+1e-8>=iou(X[:,0:1,0]))
    for i in range(n):
        p=pool[i]
        orders={'cut':sorted(p,key=lambda c:(float(p[c]['cut']),c)),
                'sem':sorted(p,key=lambda c:(-int(p[c]['flip']),-float(p[c]['gap']),c)),
                'cov':sorted(p,key=lambda c:(-float(p[c]['coverage']),c))}
        rest=sorted(p)
        rng=np.random.default_rng(20000+i)
        orders['rnd']=[rest.pop(int(rng.integers(len(rest)))) for _ in range(len(rest))]
        flip=[c for c in orders['sem'] if int(p[c]['flip'])][:5]
        agree=[c for c in flip if float(p[c]['coverage'])>=.5]
        for b in budgets:
            k={'flip':len(flip),'agree':len(agree)}.get(b)
            if k is None:
                k=min(int(b),len(p))
            for m in methods:
                j=ix(m+'_'+b)
                assert K[i,j]-K[i,0]==k
                if m!='tree':
                    want=agree if (m,b)==('sem','agree') else orders[m][:k]
                    assert tuple(want)==parent[i,j]
                if k==0:
                    assert np.array_equal(X[i,j],X[i,0])
        assert K[i,-1]==K[i,-2]
    print('checked',n,'pairs,',verified,'pilot rows,',sum(options),'proposals, no/one/multiple options:',
          sum(t==0 for t in options),sum(t==1 for t in options),sum(t>=2 for t in options))
    return X,K,change,np.array(parts),np.array(queries),parent


def bootstrap(x,classes,queries):
    # Paired bootstrap clusters all instances of a query image, across all its part classes.
    u,idx=np.unique(queries,return_inverse=True)
    rng=np.random.default_rng(2002)
    weights=rng.multinomial(len(u),np.full(len(u),1/len(u)),size=1000)
    total=np.zeros((len(weights),x.shape[1]))
    valid=np.ones(len(weights),bool)
    for c in np.unique(classes):
        keep=classes==c
        w=weights[:,idx[keep]].astype(float)
        valid&=w.sum(1)>0
        totals=(w@x[keep].reshape(keep.sum(),-1)).reshape(len(weights),-1,3)
        total+=iou(totals)
    return total[valid]/len(np.unique(classes))


def summarize(n):
    X,K,changes,parts,queries,parents=audit(n)
    assert len(np.unique(parts))==31
    ids=np.arange(n)
    scopes={'full':ids>=0,'pilot':ids<155,'rest':ids>=155,
            'new_query':~np.isin(queries,queries[:155])}
    pairs=[(g,'base') for g in names[1:]]
    for b in budgets:
        pairs.extend((m+'_'+b,'tree_'+b) for m in methods[1:])
        pairs.extend(('sem_'+b,m+'_'+b) for m in ['cut','rnd','cov'])
    pairs.extend([('cut_3','tau70'),('cut_3','cut_5'),('cut_3','rnd_3'),('cut_3','cov_3'),
                  ('cut_3','cut_2'),('cut_5','rnd_5'),('cut_3','sem_5'),
                  ('sign_1','paired_cut_1'),('sem_agree','sem_flip'),('sem_agree','sem_5'),
                  ('sem_flip','sem_5'),('sem_5','sem_1'),('cov_5','cov_1'),('tree_5','tree_1'),
                  ('sem_5','tau70'),('cov_5','tau70'),('tree_5','tau70')])
    summaries,contrasts,by_part,stopping=[],[],[],[]
    for scope,sub in scopes.items():
        if not sub.any():
            continue
        x=X[sub]
        k=K[sub]
        p=parts[sub]
        q=queries[sub]
        classes=sorted(set(p))
        scores=iou(np.stack([x[p==c].sum(0) for c in classes]))
        macro=scores.mean(0)
        actual=iou(x[:,:,2])
        boot=bootstrap(x[:,:,2],p,q) if scope!='pilot' and len(p)>600 else None
        print(scope,len(p),len(set(q)),len(classes))
        for j,g in enumerate(names):
            tp,fp,fn=map(int,x[:,j,2].sum(0))
            win,tie,loss=wdl(actual[:,j]-actual[:,0])
            summaries.append(dict(scope=scope,group=g,n=len(p),queries=len(set(q)),
                K=k[:,j].mean(),added=(k[:,j]-k[:,0]).mean(),no_split=int((k[:,j]==k[:,0]).sum()),
                A=macro[j,0],B=macro[j,1],C=macro[j,2],delta=macro[j,2]-macro[0,2],
                mean_iou=actual[:,j].mean(),precision=100*tp/(tp+fp),recall=100*tp/(tp+fn),
                empty=int((x[:,j,2,:2].sum(1)==0).sum()),win=win,tie=tie,loss=loss,changed=int(changes[sub,j].sum())))
        for c,part in enumerate(classes):
            by_part.append(dict(scope=scope,part=part,n=int((p==part).sum()),**dict(zip(names,scores[c,:,2]))))
        for g,h in pairs:
            j,t=ix(g),ix(h)
            d=macro[j,2]-macro[t,2]
            a,b,c=wdl(actual[:,j]-actual[:,t])
            up,equal,down=wdl(scores[:,j,2]-scores[:,t,2])
            lo,hi=np.quantile(boot[:,j]-boot[:,t],[.025,.975]) if boot is not None else ('','')
            different=sum(set(l)!=set(r) for l,r in zip(parents[sub,j],parents[sub,t])) if all(v.split('_')[0] in methods[1:] for v in [g,h]) else ''
            contrasts.append(dict(scope=scope,group=g,reference=h,delta_C=d,low=lo,high=hi,
                         delta_mean=(actual[:,j]-actual[:,t]).mean(),win=a,tie=b,loss=c,
                         classes_up=up,classes_equal=equal,classes_down=down,different_parents=different))
        for gate in ['flip','agree']:
            j=ix('sem_'+gate)
            for value in range(6):
                sel=(k[:,j]-k[:,0])==value
                if not sel.any():
                    continue
                def diff(g):
                    return (actual[sel,ix(g)]-actual[sel,0]).mean()
                stopping.append(dict(scope=scope,gate=gate,added=value,n=int(sel.sum()),gate_gain=diff('sem_'+gate),
                            always_1_gain=diff('sem_1'),always_5_gain=diff('sem_5'),cov_5_gain=diff('cov_5')))
    for name,rows in [('summary',summaries),('contrasts',contrasts),('classes',by_part),('stopping',stopping)]:
        save(name,rows)
    for r in summaries:
        if r['scope']=='full':
            print(r['group'],*[round(r[k],4) for k in ['added','A','B','C','delta','mean_iou','precision','recall','empty']])


if __name__=='__main__':
    summarize(int(sys.argv[1]) if len(sys.argv)>1 else 2500)
