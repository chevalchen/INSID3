"""Offline attribution only. Nearest patch footprints, not bilinear evaluation metrics."""
from pathlib import Path
import csv
import numpy as np
home=Path(__file__).resolve().parent
rows=[]
for f,n in enumerate([2500,959,2500,2500]):
    allcounts=[]
    for i in range(n):
        with np.load(home/f'rows_fold{f}/{i:04}.npz') as z:
            assert z['index']==i
            gt=np.unpackbits(z['gt']).reshape(64,16,64,16).sum((1,3)).ravel().astype('int64')
            grids=np.unpackbits(z['grid'],axis=1).astype(bool)
            g=grids[np.argsort(-z['scores'][:,2],kind='stable')[:3]]
            gap=z['gap']
            m=np.unpackbits(z['sup'])
        top=g[0];u=g.any(0);core=g.all(0);union=grids.any(0)
        added=(u & ~top & ((gap>0).sum(0)>=2)) if m.any() and not m.all() else np.zeros_like(u)
        fg=lambda mask:gt[mask].sum()
        fp=lambda mask:(256-gt[mask]).sum()
        allcounts.append([gt.sum(),fg(~top),fg(~u),fg(~union),fp(top),fp(core),fg(added),fp(added),fg(u&~top),fp(u&~top)])
        if (i+1)%500==0:print(f,i+1,flush=True)
    a,b,c,d,e,h,t,r,v,w=np.sum(allcounts,axis=0)
    rows.append(dict(fold=f,n=n,fg=a,fn_top=b,fn_three=c,fn_nine=d,fp_top=e,fp_core=h,add_tp=t,add_fp=r,union_tp=v,union_fp=w,
                     missed_outside_three_pct=100*c/b,missed_outside_nine_pct=100*d/b,
                     unrecoverable_fp_pct=100*h/e,add_precision=100*t/(t+r),union_precision=100*v/(v+w)))
with (home/'results'/'coverage.csv').open('w',newline='',encoding='utf8') as file:
    writer=csv.DictWriter(file,list(rows[0]))
    writer.writeheader();writer.writerows(rows)
