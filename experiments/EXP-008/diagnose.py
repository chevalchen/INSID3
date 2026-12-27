"""Post-hoc comparisons from archives. Oracle columns use query labels only after ranking."""
from pathlib import Path
import csv
import numpy as np
from groups import NAMES, fixed
home=Path(__file__).resolve().parent
ix=NAMES.index
def iou(x):return 100.*x[...,0]/x.sum(-1).clip(1)
def write(name,rows):
    with (home/'results'/name).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
results=[];boot=[]
universe=np.unique(np.concatenate([np.load(home/f'counts_fold{f}.zip')['query'] for f in range(4)]))
shared=np.vstack([np.ones(len(universe)),np.random.default_rng(808).multinomial(len(universe),np.full(len(universe),1/len(universe)),size=1000)])
for fold in range(4):
    with np.load(home/f'counts_fold{fold}.zip') as d:
        X,p,q,s=d['counts'],d['part'],d['query'],d['scores'][:,1,:9]
    n=len(p);i=np.arange(n)
    cand=X[:,[ix(fixed('qbg05',j)+'__pre') for j in range(9)]]
    order=np.argsort(-s[:,:,2],axis=1,kind='stable')
    best=cand[i,order[:,0]]
    vote=X[:,ix('qbg05__pool9_vote__pre')]
    agree=s[:,:,0].argmax(1)==s[:,:,1].argmax(1)
    current=iou(best)
    for label,mask in [('all',i>=0),('agree',agree),('disagree',~agree)]:
        gain=iou(cand).max(1)-current
        row=dict(fold=fold,subset=label,n=int(mask.sum()),pair_mean=current[mask].mean(),
                 vote_diff=(iou(vote)-current)[mask].mean(),regret=gain[mask].mean(),
                 severe_pct=100*(gain[mask]>=10).mean(),ties_pct=100*((s[:,:,2]==s[:,:,2].max(1,keepdims=True)).sum(1)[mask]>1).mean())
        for k in (2,3,9):
            scores=np.take_along_axis(iou(cand),order[:,:k],1)
            row['top'+str(k)+'_oracle_delta']=(scores.max(1)-current)[mask].mean()
        results.append(row)
    names=['qbg05__cyc_both_9__crf','ident__cyc_both_9__crf','qbg05__cyc_both_9__pre',
           'qbg05__cyc_cand_9__pre','qbg05__cyc_both_mth3__pre','qbg05__cyc_both_tau3__pre',
           'ident__cyc_both_9__pre','qbg05__pool9_vote__pre','qbg05__fixed_80_5__pre']
    y=X[:,list(map(ix,names))]
    for k in (2,3):
        shortlist=order[:,:k]
        ids=shortlist[i,np.take_along_axis(iou(cand),shortlist,1).argmax(1)]
        y=np.concatenate((y,cand[i,ids,None]),1)
        names.append('top'+str(k)+'_oracle')
    y=np.concatenate((y,np.where(agree[:,None],best,vote)[:,None]),1)
    names.append('vote_if_disagree')
    weights=shared[:,np.searchsorted(universe,q)]
    boot.append(np.mean([iou((weights[:,p==l]@y[p==l].reshape((p==l).sum(),-1)).reshape(len(weights),-1,3)) for l in np.unique(p)],0))
out=[]
for j,k in [(0,1)]+[(2,h) for h in range(3,9)]+[(h,2) for h in range(9,12)]:
    diff=np.array([b[:,j]-b[:,k] for b in boot])
    v=diff.mean(0)
    low,high=np.quantile(v[1:],[.025,.975])
    out.append(dict(method=names[j],ref=names[k],delta=v[0],low=low,high=high,**{f'f{f}':a[0] for f,a in enumerate(diff)}))
write('ranking.csv',results)
write('extra_contrasts.csv',out)
