"""Prediction only. All inputs come from RGB, frozen features or support labels."""
import sys,math
from pathlib import Path
from functools import cached_property
P=Path(__file__).resolve().parent.parent
E10=next(p for p in (P/'exp010_graph_01',P/'EXP-010') if p.exists())
sys.path.insert(0,str(E10))
from run_exp010 import (torch,F,np,downsample_mask,FROST,Cut,embed,init,sample,reference,up,
                        refine,upsample_mask,edges,coords,denormalize,bilateral_propagate,N)
from ref10.model.density import kde_log_posterior
from ref10.model.threshold import windowed_valley_tau
from ref10.model.data import upsample_mask as gate_up

MATS=['w05','w10','d10']
FIELDS=['kde','wtc','trans_d10','trans_w05']+[f'bidir_{t}_{v}' for t in ('d10','w05') for v in (5,10)]+['lr01','lr05']
CUTS=['zero','glas','cand']+[x+'_'+k for k in MATS for x in ['soft','hard']]
def choices(name):
    cuts=CUTS.copy()
    if name=='wtc':cuts+=['ll_'+k for k in MATS]+['symkde']
    if name.startswith('trans'):cuts+=['ratio','ratio_reg']
    return cuts

def logreg(x,q,m,lam):
    y=m.to(x.dtype)
    w=torch.where(m,.5/y.sum(),.5/(1-y).sum())
    z=F.pad(x,(0,1),value=1)
    theta=z.new_zeros(z.size(1))
    reg=torch.full_like(theta,lam);reg[-1]=0
    for _ in range(8):
        p=(z@theta).sigmoid()
        h=z.T@((w*p*(1-p))[:,None]*z)
        h.diagonal().add_(reg)
        g=z.T@(w*(p-y))+reg*theta
        theta-=torch.cholesky_solve(g[:,None],torch.linalg.cholesky(h)).flatten()
    return q@theta[:-1]+theta[-1]

def glas(u):
    # Same positive-score window, exact order statistics and 256 bin rule.
    z=up(u)
    hit=gate_up((u>0).view(64,64),1024,1024)
    if not hit.any():return 0.
    def sorted64(x):return x.flatten().sort().values.cpu().numpy().astype(np.float64)
    return windowed_valley_tau(sorted64(z[hit]),a=1.,m_full=sorted64(z))

def interp_mask(u,v,tau,binary=False):
    if binary:return upsample_mask(((u>tau)&v).view(64,64),1024,1024)
    return (up(u)>tau)&gate_up(v.view(64,64),1024,1024)

def best_tau(obj,ts,valid=None,zero=True):
    if valid is not None:obj=obj.masked_fill(~valid,-torch.inf)
    mx=obj.max()
    winners=obj==mx
    pos=(winners.long().cumsum(0)>((winners.sum()-1)//2)).long().argmax()
    return torch.where((mx==0)&zero,ts.new_zeros(()),ts.gather(0,pos[None])[0])
def order(u,v):
    idx=torch.where(v)[0]
    j=idx[torch.argsort(u[idx],descending=True,stable=True)]
    h=u[j]
    # Equal scores cannot be separated by a scalar threshold.
    end=torch.cat((h[1:]!=h[:-1],h.new_ones(1,dtype=torch.bool)))
    ts=torch.cat(((h[1:]+h[:-1])*.5,h[-1:]-1e-6))
    ts=torch.where(ts>=h,torch.nextafter(h,torch.full_like(h,-torch.inf)),ts)
    return j,ts,end
def soft_curve(j,a,b,n):
    return a[j].cumsum(0)/(n+b[j].cumsum(0))
def hiou(p,m):
    hit=(p&m[:,None]).sum(0)
    return hit/(p|m[:,None]).sum(0).clamp_min(1)

class Pair:
    def __init__(self,model,maps,mask,q):
        self.q=q
        self.mask=mask
        self.m=downsample_mask(mask[:,None],64,64).reshape(-1).bool()
        self.n=int(self.m.sum())
        norm=F.normalize(maps,dim=2)
        self.raw=F.normalize(norm[0,1].flatten(1).T.float(),dim=1)
        self.positional_basis=model.positional_basis[:,:250]
        self.d=Cut._debias_features(self,norm)
        self.sd,self.qd=[F.normalize(z.flatten(1).T.float(),dim=1) for z in self.d[0]]
        self.ws={};self.mass={};self.cache={}
    @cached_property
    def white(self):
        x,y=Cut._shrinkage_whiten(self,self.d[:,:1],self.d[:,1],self.mask[:,None],1,64,64)
        return x,y,F.normalize(x[0,0].flatten(1).T.float(),dim=1),F.normalize(y[0].flatten(1).T.float(),dim=1)
    @cached_property
    def votes(self):
        x,y,_,_=self.white
        mat=torch.einsum('bchw,bcxy->bhwxy',x[:,0],y)[0].reshape(4096,4096).T
        return self.m[mat.topk(3,dim=-1).indices].sum(1)
    def gate(self,k):
        if not k:return torch.ones_like(self.m)
        v=self.votes>=k
        return v if v.any() else torch.ones_like(v)
    @cached_property
    def fwd(self):
        return Cut._correspondence_fields(self,self.d[0,:1],self.d[0,1],self.mask[:,None],1,64,64,64,64).reshape(-1)
    @cached_property
    def sim(self):
        x,y=self.white[2:]
        return x@y.T
    def transport(self,key):
        if key not in self.ws:
            mat=self.sd@self.qd.T if key=='d10' else self.sim
            W=(mat/(.05 if key=='w05' else .10)).softmax(1)
            self.ws[key]=W
            self.mass[key]=(W[self.m].sum(0),W[~self.m].sum(0))
        return self.ws[key],*self.mass[key]
    def field(self,name):
        if name in self.cache:return self.cache[name]
        if self.n==0:return self.raw.new_full((4096,),-1)
        if self.n==4096:return self.fwd
        if name=='kde':
            x,y=self.white[2:]
            u=kde_log_posterior(y,x[self.m],x[~self.m],.05)
        elif name=='wtc':u=self.field('kde')+.5*self.fwd
        elif name.startswith('lr'):
            x,y=self.white[2:]
            with full_precision():
                u=logreg(x,y,self.m,int(name[-2:])/100)
        else:
            key=name.split('_')[1]
            W,a,b=self.transport(key)
            u=(a*(4096/self.n)+1e-6).log()-(b*(4096/(4096-self.n))+.10).log()
            if name.startswith('bidir'):u=self.field('kde')+int(name.split('_')[2])/10*u
        self.cache[name]=u
        return u
    def cuts(self,u,v,keys):
        if self.n in (0,4096):return {k:0. for k in keys}
        out={}
        if 'zero' in keys:out['zero']=0.
        if 'glas' in keys:out['glas']=glas(u)
        if len(out)==len(keys):return out
        j,t,end=order(u,v)
        for key in keys:
            if key.startswith('soft_'):
                _,a,b=self.transport(key[5:])
                out[key]=best_tau(soft_curve(j,a,b,self.n),t,end)
        if len(out)==len(keys):return out
        k=torch.linspace(0,math.log(len(j)),48,device=u.device,dtype=torch.float64).exp().round().long().unique().clamp(1,len(j))
        tau=t[k-1]
        masks=((u[:,None]>tau)&v[:,None])
        for key in MATS:
            if 'hard_'+key in keys or 'll_'+key in keys:
                W=self.transport(key)[0]
                p=(W@masks.float()).clamp(0,1)
                if 'hard_'+key in keys:out['hard_'+key]=best_tau(hiou(p>.5,self.m),tau)
                if 'll_'+key in keys:
                    ll=torch.where(self.m[:,None],(p+1e-4).log(),(1-p+1e-4).log()).sum(0)
                    out['ll_'+key]=best_tau(ll,tau)
        if 'cand' in keys:
            x,y=self.white[2:]
            proto=F.normalize(y.T@masks.float(),dim=0)
            p=(x@proto>0)&masks[self.sim.argmax(1)]
            out['cand']=best_tau(hiou(p,self.m),tau)
        if 'symkde' in keys:
            # Positive sums and reverse suffix sums on ordered valid columns.
            vals=((self.sim-1)/.05).exp()
            vj=vals[:,j]
            fg=vj.cumsum(1)[:,k-1]
            bg=F.pad(vj.flip(1).cumsum(1).flip(1),(0,1))[:,k]+vals[:,~v].sum(1,keepdim=True)
            ell=(fg/k).log()-(bg/(4096-k).clamp_min(1)).clamp_min(1e-35).log()
            out['symkde']=best_tau(hiou(ell>tau,self.m),tau,k<4096)
        assert set(out)==set(keys)
        return out

from contextlib import contextmanager
@contextmanager
def full_precision():
    old=torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32=False
    try:yield
    finally:torch.backends.cuda.matmul.allow_tf32=old

def direct(pair,name,reg):
    if pair.n in (0,4096):return pair.field(name)
    _,a,b=pair.transport(name.split('_')[1])
    return a/(b+(.05*(1-pair.n/4096) if reg else 0)).clamp_min(1e-30)
