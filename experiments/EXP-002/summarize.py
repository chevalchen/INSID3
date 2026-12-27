"""Summarize matched EXP-002 counts without the model or query images."""
import csv
import sys
from collections import Counter, defaultdict
from statistics import mean
from pathlib import Path
import numpy as np

ROOT = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name('pilot')
G = ['E0','E1','E2','E3','E4','E5']


def read(name):
    with (ROOT/name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (ROOT/name).open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,rows[0],lineterminator=chr(10))
        writer.writeheader()
        writer.writerows(rows)


def counts(r, stage='C'):
    return [int(r[stage+'_'+k]) for k in ('tp','fp','fn')]


def iou(v):
    return 100*v[...,0]/np.maximum(1,v.sum(-1))


def wl(a,b):
    d=a-b
    return [int((d>1e-9).sum()),int((abs(d)<=1e-9).sum()),int((d< -1e-9).sum())]


def stats():
    raw=read('episodes.csv')
    assert len(raw)%6==0
    n=len(raw)//6
    choices=defaultdict(dict)
    for r in read('candidates.csv'):
        choices[int(r['index'])][int(r['parent'])]=r
    rows={g:[r for r in raw if r['group']==g] for g in G}
    r0=rows['E0']
    assert all(len(rows[g])==n for g in G)
    for i,r in enumerate(r0):
        pool=choices[i]
        assert len(pool)==int(r['options'])
        for g in G:
            a=rows[g][i]
            assert int(a['index'])==i and all(a[k]==r[k] for k in ('part','query','support','options'))
            assert all(counts(a,k)[0]+counts(a,k)[2]==counts(r)[0]+counts(r)[2] for k in 'ABC')
            if g in G[2:]:
                c=int(a['parent'])
                assert int(a['n_clusters'])==int(r['n_clusters'])+bool(pool)
                if not pool:
                    assert c==-1 and counts(a)==counts(r)
                else:
                    assert c in pool
                    gain=iou(np.array(counts(a,'A')))-iou(np.array(counts(r,'A')))
                    assert abs(float(pool[c]['gain_A_pp'])-gain)<1e-8
        if pool:
            for j,g in enumerate(G[2:]):
                expect=[np.random.default_rng(20000+i).choice(sorted(pool)),
                        min(pool,key=lambda c:(float(pool[c]['cut']),c)),
                        min(pool,key=lambda c:(-int(pool[c]['flip']),-float(pool[c]['gap']),c)),
                        min(pool,key=lambda c:(-float(pool[c]['coverage']),c))][j]
                assert int(rows[g][i]['parent'])==expect
    parts=sorted(set(r['part'] for r in r0))
    print('tasks, classes, per-class range, distinct query images:',n,len(parts),
          sorted(set(Counter(r['part'] for r in r0).values())),len(set(r['query'] for r in r0)))
    classes=np.array([parts.index(r['part']) for r in r0])
    masks=np.eye(len(parts),dtype=np.int64)[classes].T
    X=np.array([[[counts(r,k) for r in rows[g]] for k in 'ABC'] for g in G],dtype=np.int64)
    cp=iou(masks@X)
    score=cp.mean(-1)
    actual=iou(X[:,2])
    gains=iou(X[:,0])-iou(X[0,0])
    print('options 0,1,2+ :',sum(not choices[i] for i in range(n)),sum(len(choices[i])==1 for i in range(n)),sum(len(choices[i])>1 for i in range(n)))
    best=np.array([max([0.]+[float(p['gain_A_pp']) for p in choices[i].values()]) for i in range(n)])
    print('any opposite signs, possible A gain >0, >5, mean best A gain:',
          sum(any(int(p['flip']) for p in choices[i].values()) for i in range(n)),sum(best>1e-9),sum(best>5),best.mean())
    summary=[]
    for j,g in enumerate(G):
        win,equal,loss=wl(actual[j],actual[0])
        t,p,f=X[j,2].sum(0)
        sel=[r for r in rows[g] if int(r['parent'])>=0]
        summary.append(dict(group=g,A=score[j,0],B=score[j,1],C=score[j,2],delta_C=score[j,2]-score[0,2],
            mean_IoU=actual[j].mean(),precision=100*t/(t+p),recall=100*t/(t+f),
            win=win,tie=equal,loss=loss,empty=int((X[j,2,:,:2].sum(1)==0).sum()),
            changed=sum(int(r['mask_changed']) for r in rows[g]),
            mean_K=mean(int(r['n_clusters']) for r in rows[g]),
            mean_gain_A=gains[j].mean(),improve_A=int((gains[j]>1e-9).sum()),
            seed_split=sum(r['parent']==r['orig_seed'] for r in sel),
            seed_switch_parent=sum(r['seed_parent']!=r['orig_seed'] for r in sel)))
    write('summary.csv',summary)
    write('classes.csv',[dict(part=p,n=int(masks[k].sum()),**{g:cp[j,2,k] for j,g in enumerate(G)})
                         for k,p in enumerate(parts)])
    contrasts=[]
    for a,b in [(4,3),(4,5),(4,0),(4,2),(4,1),(3,0),(1,0)]:
        diff=actual[a]-actual[b]
        pos,eq,neg=wl(actual[a],actual[b])
        up,same,down=wl(cp[a,2],cp[b,2])
        different=sum(u['parent']!=v['parent'] for u,v in zip(rows[G[a]],rows[G[b]])) if min(a,b)>=2 else ''
        # Leave out one query image at a time; omit any removal leaving an absent part.
        diffs=[]
        by_query=defaultdict(list)
        for i,r in enumerate(r0):
            by_query[r['query']].append(i)
        for ids in by_query.values():
            m=masks.copy()
            m[:,ids]=0
            if np.all(m.sum(1)>0):
                z=iou(m@X[[a,b],2]).mean(1)
                diffs.append(z[0]-z[1])
        contrasts.append(dict(pair=G[a]+'-'+G[b],different_parent=different,
                              delta_C=score[a,2]-score[b,2],mean_delta=diff.mean(),win=pos,tie=eq,loss=neg,
                              classes_up=up,classes_equal=same,classes_down=down,
                              drop_one_query_min=min(diffs,default=''),drop_one_query_max=max(diffs,default='')))
    write('contrasts.csv',contrasts)
    write('paired.csv',[dict(index=i,part=r['part'],query=r['query'],options=len(choices[i]),max_A_pp=best[i],
          **{g+'_C':actual[j,i] for j,g in enumerate(G)},
          **{g+'_parent':rows[g][i]['parent'] for g in G[2:]},
          E4_minus_E3=actual[4,i]-actual[3,i],E4_minus_E0=actual[4,i]-actual[0,i]) for i,r in enumerate(r0)])
    for name in ['summary.csv','contrasts.csv']:
        print((ROOT/name).read_text(encoding='utf-8'))


if __name__=='__main__':
    stats()
