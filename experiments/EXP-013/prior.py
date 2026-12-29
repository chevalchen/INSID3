"""EXP-013. Prediction accepts no query annotation. Valley references live in controls.py."""
from pathlib import Path
import sys
from functools import cached_property,lru_cache
root=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(next(p for p in [root/'exp012_scope_01',root/'EXP-012'] if p.is_dir())))
from scope import Scope,torch,F,init,embed,up,gate_up,N
from cycle import sample,refine,downsample_mask

@lru_cache(None)
def edges(device):
    x=torch.arange(4096,device=device).reshape(64,64)
    return torch.cat([x[:-1].flatten(),x[:,:-1].flatten()]),torch.cat([x[1:].flatten(),x[:,1:].flatten()])

def components(mask):
    # Four-connectivity. Link higher labels to lower labels, compress the forest,
    # and stop only after all active edges have identical ends.
    a,b=edges(mask.device)
    on=mask[:,a]&mask[:,b]
    lab=torch.arange(4096,device=mask.device)[None].expand_as(mask).contiguous().clone()
    for _ in range(4096):
        u,v=lab[:,a],lab[:,b]
        if not ((u!=v)&on).any():return lab
        hi=torch.maximum(u,v)
        lab.scatter_reduce_(1,hi,torch.where(on,torch.minimum(u,v),hi),reduce='amin')
        for _ in range(3):lab=lab.gather(1,lab)
    raise RuntimeError('unresolved component')

def protect(mask,evidence,lab):
    hits=torch.zeros_like(lab,dtype=torch.int32).scatter_add_(1,lab,(mask&evidence).int())
    keep=hits.gather(1,lab)>0
    # If nothing is certified keep the original decision. Do not turn an
    # unverified component into a pixel veto at the edge of a retained one.
    return ~mask|keep|~(keep&mask).any(1,keepdim=True)

def decode(u,v,size=1024):
    def scale(a):return F.interpolate(a.float().reshape(-1,1,64,64),(size,size),mode='bilinear',align_corners=False)[:,0]
    return (scale(u)>0)&(scale(v)>.5)

def apply_component(u,v,rule):
    # Reflect rejected positive scores below zero before interpolation so
    # deleted islands leave no positive edge behind. Pixel veto stays standard.
    if rule in ('any','core'):return torch.where(v,u,-u.abs()),torch.ones_like(v)
    return u,v

# C = LOO-calibrated, U = unit slope. B = Bayes update,
# M = damped moment-matching offset. Last digit selects prior strength.
families=['CB5','CB9','CM5','CM9','UB5','UB9','UM5','UM9']
def key(f,t,g):return f+'_'+str(t)+'_'+g
def parse(k):
    f,t,g=k.split('_');return f,int(t),g

def logit(p):return torch.logit(p.clamp(1/4096,4095/4096))
class Prior(Scope):
    @cached_property
    def ps(self):return self.m.float().mean().clamp(1/4096,4095/4096)
    @cached_property
    def beta(self):
        # Stratified fixed 2x2 lattice, 1024 probes against every support patch.
        # Exact leave-one-out class means at the sampled positions.
        j=torch.arange(4096,device=self.m.device).view(64,64)[::2,::2].flatten()
        y=self.m.float()
        K=((self.sd[j]@self.sd.T-1)/.05).exp()
        K.scatter_(1,j[:,None],0.)
        w=torch.stack([y,1-y],1)
        den=w.sum(0)-w[j]
        fg,bg=((K@w)/den.clamp_min(1)).T
        x=((fg+1e-12).log()-(bg+1e-12).log()).clamp(-8,8)
        a=x.new_ones(())
        bias=logit(self.ps)
        for _ in range(4):
            r=(a*x+bias).sigmoid()
            g=((r-y[j])*x).mean()+.015*(a-1)
            h=(r*(1-r)*x.square()).mean()+.015
            a=(a-g/h).clamp(.5,3)
        return torch.where((den.min()>0)&(y[j].max()!=y[j].min()),a,a.new_ones(()))
    @cached_property
    def kernel(self):
        # Exclude the query patch itself to avoid reinforcing singleton errors.
        return ((self.mat('deb')-1)/.05).exp().fill_diagonal_(0.)
    def ratio(self,r):
        w=torch.stack([r,1-r],1)
        d=self.kernel@w
        fg,bg=(d/(w.sum(0)-w).clamp_min(1e-4)).T
        return ((fg+1e-12).log()-(bg+1e-12).log()).clamp(-6,6)
    def step(self,x,p,f):
        weight=.5 if f[2]=='5' else .9
        z=x*(self.beta if f[0]=='C' else 1)
        off=weight*logit(p)
        if f[1]=='M':
            # Convex intercept update with quadratic penalty toward the Bayes prior.
            b=off
            for _ in range(3):
                q=(z+b).sigmoid()
                b=b-((q.mean()-p+.04*(b-off))/((q*(1-q)).mean()+.04)).clamp(-2,2)
            off=b
        return z+off
    def trace(self,f,last=4,fixed=None):
        p=self.ps
        if self.n in (0,4096):
            u=self.fwd if self.n else self.raw.new_full((4096,),-1.)
            return [(u,p)]*(last+1)
        r=(self.signal+.5*logit(p)).sigmoid()
        out=[]
        for t in range(last+1):
            x=self.signal+.5*self.ratio(r) if fixed is None else fixed
            u=self.step(x,p,f)
            out.append((u,p))
            r=u.sigmoid()
            p=.5*self.ps+.5*r.mean()
        return out
    def filters(self,u,rules):
        out={}
        if 'free' in rules:out['free']=torch.ones_like(u,dtype=torch.bool)
        if 'pix' in rules:out['pix']=self.gate(1)[None].expand_as(u)
        if set(rules)&{'any','core'}:
            pos=u>0;lab=components(pos)
            for rule,evidence in [('any',self.votes>=1),('core',(self.votes>=2)&(self.signal>0))]:
                if rule in rules:out[rule]=protect(pos,evidence[None],lab)
        return out
    def single(self,k):
        f,t,g=parse(k)
        u=self.trace(f,t)[-1][0]
        return apply_component(u,self.filters(u[None],[g])[g][0],g)
    def predict13(self,k):return decode(*self.single(k))[0]
