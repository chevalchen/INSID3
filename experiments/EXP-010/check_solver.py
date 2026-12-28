"""Independent FP64 dual check on 40 predetermined pairs, no query labels used."""
from run_exp010 import *
import csv

@torch.no_grad()
def check():
    model,_=init()
    rows=[]
    for f in range(4):
        for i in range(10):
            s,q,mask,_=sample(model,f,i)
            _,_,a,b,m,*_=fields(model,embed(model,s,q),mask,False)
            assert m.any() and (~m).any()
            u=ridge(a,b,m,(.30,.20))
            x=a.double(); y=b.double()
            label=2*m.double()-1
            weights=torch.where(m,.5/m.double().sum(),.5/(~m).double().sum())
            # Independent unscaled system (K + 1 + lambda W^{-1}) alpha = y.
            h=torch.exp((x@x.T-1)/.30)+1
            h.diagonal().add_(.20/weights)
            dual=torch.linalg.solve(h,label)
            target=(torch.exp((y@x.T-1)/.30)+1)@dual
            rows.append(dict(fold=f,index=i,residual_inf=float((h@dual-label).abs().max()),
                mae=float((u-target).abs().mean()),max_abs=float((u-target).abs().max()),
                signs_changed=int(((u>0)!=(target>0)).sum()),max32=float(u.max()),max64=float(target.max()),
                mean64=float(target.mean()),std64=float(target.std())))
    with open('results/solver.csv','w',newline='') as file:
        w=csv.DictWriter(file,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('SOLVER_DONE')
if __name__=='__main__':check()
