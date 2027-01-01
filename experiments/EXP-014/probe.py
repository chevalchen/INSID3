"""Post hoc score diagnostics. No labels used by inference."""
from pathlib import Path
import csv
import numpy as np
def save(name,rows):
    with open('results/'+name+'.csv','w',newline='') as h:
        w=csv.DictWriter(h,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def iou(x):return 100*x[...,0]/x.sum(-1).clip(1)
rows=[];sweep=[];cal=[]
for f in range(4):
    with np.load(f'fold{f}p1.npz') as z:
        a=z['stats']
        scan=z['scan']
        grid=z['grid']
        area=z['area']/4096
    part=np.load(f'../exp013_em_01/fold{f}p1.npz')['part']
    for k in np.unique(part):
        v=iou(scan[part==k].sum(0))
        for t,c in enumerate(v):sweep.append(dict(fold=f,part=k,offset=(t-10)/10,C=c))
    for band,sel in [('all',area>=0),('small',area<.05),('medium',(area>=.05)&(area<.2)),('large',area>=.2)]:
        d,g,delta,n,j=a[sel,:5].T
        rows.append(dict(fold=f,band=band,n=len(g),d=d.mean(),g=g.mean(),delta=delta.mean(),
            zero=(delta==0).sum(),median=np.median(delta),above25=(delta>.25).sum(),
            predicted_cells=a[sel,8].mean(),added_cells=(grid[sel,9,:2]-grid[sel,0,:2]).sum(1).mean()))
    for b in range(10):
        sel=(np.minimum((a[:,4]*10).astype(int),9)==b)&(area>0)&(area<1)
        if sel.any():cal.append(dict(fold=f,bin=b,n=sel.sum(),estimated=100*a[sel,4].mean(),actual=iou(grid[sel,0]).mean()))
save('offsets',rows)
save('class_sweep',sweep)
save('soft_reliability',cal)
