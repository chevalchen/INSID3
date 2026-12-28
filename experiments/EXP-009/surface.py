"""Zero-forward controls: transfer only coarse/fine and strict/loose ranks across feature spaces."""
from pathlib import Path
import numpy as np
import csv
home=Path(__file__).resolve().parent
base=home.parent/('EXP-008' if (home.parent/'EXP-008').exists() else 'exp008_adapt_01')
def run():
    packs=[]
    for fold in range(4):
        with np.load(base/f'counts_fold{fold}.zip') as f:
            levels={'ident':(20,12,6),'qbg05':(16,10,5),'nocent':(36,26,18)}
            names=list(f['configs'])
            pos=[names.index(f'{b}__fixed_{t}_{m}__pre') for b in levels for t in (70,80,85) for m in levels[b]]
            s=f['scores'][:,:,:9,2]
            x=f['counts'][:,pos].reshape(-1,3,9,3)
            classes=f['part']; query=f['query']
        n=len(x); i=np.arange(n)
        results={}
        for j,b in enumerate(levels):
            def choose(k,v):
                results[b+'_'+k]=x[i,j,v.argmax(1)]
            own=s[:,j]
            choose('own',own)
            choose('pooled',s.mean(1))
            choose('others',(s.sum(1)-own)/2)
            choose('rank',(s[:,:,:,None]>s[:,:,None,:]).sum(3).mean(1))
            choose('minimum',s.min(1))
            z=own.reshape(n,3,3)
            choose('factorized',(z.mean(2,keepdims=True)+z.mean(1,keepdims=True)).reshape(n,-1))
            choose('smooth',own+(z.mean(2,keepdims=True)+z.mean(1,keepdims=True)).reshape(n,-1))
            for k,other in enumerate(levels):
                if j!=k:choose('via_'+other,s[:,k])
        flat=s.reshape(n,27)
        results['max27']=x.reshape(n,27,3)[i,flat.argmax(1)]
        results['space_mean']=x[i,s.mean(2).argmax(1),s.mean(1).argmax(1)]
        results['space_max']=x[i,s.max(2).argmax(1),s.mean(1).argmax(1)]
        packs.append((np.stack(list(results.values()),1),classes,query))
    return list(results),packs
if __name__=='__main__':
    names,packs=run()
    table=[]
    for x,p,q in packs:
        val=np.stack([x[p==k].sum(0) for k in np.unique(p)])
        table.append((100.*val[:,:,0]/val.sum(2).clip(1)).mean(0))
    means=np.mean(table,0)
    for j in np.argsort(-means)[:8]:print(names[j],round(float(means[j]),3),np.round(np.array(table)[:,j],2))
