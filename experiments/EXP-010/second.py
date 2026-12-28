"""Global selection only; held constant for all four folds."""
from run_exp010 import *
from ref10.model.data import upsample_mask as veto_up
BEST=Path('selected.txt').read_text().strip()
assert BEST in GRID

def harmonic(a,b,m):
    # Balanced support boundaries, row-normalized cross-kernel.
    # With fixed support labels only the query block needs updating.
    if not m.any() or m.all():return 2*m.float()-1
    weights=torch.where(m,.5/m.sum(),.5/(~m).sum())
    cross=(b@a.T).sub_(1).div_(.30).exp_().mul_(weights)
    return (cross@(2*m.float()-1))/cross.sum(1).clamp_min(1e-12)

def stage2(model,maps,s,q,mask):
    feat=fields(model,maps,mask)
    sr,qr,a,b,m,x,y,gate=feat
    u=score(BEST,feat)
    e=edges(qr)
    base=diffuse(u,e)
    # Re-evaluate the selected unary and default graph for stage consistency.
    yield 'selected_unary',up(u)>0,True
    yield 'selected_cond',up(base)>0,True
    for alpha in [.5,.7]:
        for beta in [0.,1.,2.5]:
            if (alpha,beta)==(.7,1.):continue
            name=('lposs' if not beta else 'cond'+str(int(10*beta)))+'_a'+str(int(10*alpha))
            yield name,up(diffuse(u,e,beta,alpha))>0,True
    yield 'joint',up(diffuse(u,e,joint=harmonic(a,b,m)))>0,True
    rgb=F.adaptive_avg_pool2d(denormalize(q[0]).clamp(0,1)[None],(64,64))[0].flatten(1).T
    if m.any() and (~m).any():
        bil=bilateral_propagate(u,qr,rgb,coords().long(),F.normalize(a[m].mean(0),dim=0),F.normalize(a[~m].mean(0),dim=0))
    else:bil=u
    yield 'bilateral',up(bil)>0,True
    z=up(base)
    veto=veto_up(gate.view(64,64),1024,1024)
    tau=Cut._decide_threshold(None,z,base.reshape(64,64)>0) if m.any() and (~m).any() else 0.
    yield 'zero_veto',(z>0)&veto,True
    yield 'valley',z>tau,True
    yield 'valley_veto',(z>tau)&veto,True
