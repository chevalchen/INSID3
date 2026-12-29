"""GPU-only prediction. No query annotation, metadata or precomputed decision enters this file."""
from pathlib import Path
import sys,math
from functools import cached_property
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(next(p for p in (ROOT/'exp011_cycle_01',ROOT/'EXP-011') if p.exists())))
from cycle import Pair,torch,F,up,gate_up,coords,embed,init,N

def dilate(m,r):
    return F.max_pool2d(m.float().view(1,1,64,64),2*r+1,1,r).flatten().bool()
def center(u):
    # Otsu on the positive window, shrunk by estimated foreground proportion.
    z=u.clamp_min(0)
    w=(z>0).float()
    scale=z.max().clamp_min(1e-5)/128
    j=(z/scale).long().clamp_max(127)
    h=z.new_zeros(128).scatter_add_(0,j,w)
    c=(torch.arange(128,device=u.device)+.5)*scale
    p=h/h.sum().clamp_min(1)
    a=p.cumsum(0); b=(p*c).cumsum(0)
    var=(b[-1]*a-b).square()/(a*(1-a)).clamp_min(1e-6)
    k=var[:-1].argmax().view(1)
    return (c.gather(0,k)/(2-a.gather(0,k)))[0]

def arch():
    # solver, embedding, admission of uncertain pixels, fusion strength
    for role in ['bg','ring','thin','wide','placebo']:
        for soft in [0,1]:
            if soft and role not in ('bg','ring'):continue
            for space in ['raw','deb']:
                for method in ['rw','kde']:
                    for mode in ['pure','blend','weak','free','strong']:
                        if role not in ('bg','ring') and mode!='blend':continue
                        if soft and mode not in ('blend','pure'):continue
                        yield f'{role}-{soft}-{space}-{method}-{mode}'
TAGS=['x_kde','x_wtc','x_split']+list(arch())

class Scope(Pair):
    @cached_property
    def signal(self):
        return self.field('kde')
    @cached_property
    def z(self):
        return self.signal-center(self.signal)
    @cached_property
    def sim_r(self):
        return self.sim.T/.05
    @cached_property
    def ring_width(self):
        return max(1,min(5,round(math.sqrt(self.n)/10)))
    def contrast(self,role):
        key='contrast'+role
        if key not in self.cache:
            r={'thin':1,'wide':6}.get(role,self.ring_width)
            near=dilate(self.m,r)&~self.m
            if role=='placebo':
                ids=torch.where(~self.m)[0]
                gen=torch.Generator(device=ids.device).manual_seed(12)
                idx=ids[torch.randperm(len(ids),generator=gen,device=ids.device)[:int(near.sum())]]
                near=torch.zeros_like(near);near[idx]=True
            far=~(self.m|near)
            def lse(flag):
                x=self.sim_r[:,flag]
                return torch.logsumexp(x,1)-math.log(max(1,x.shape[1]))
            a,b=lse(self.m),lse(near)
            c=lse(far) if far.any() else b
            self.cache[key]=(a,b,c)
        return self.cache[key]
    def anchors(self,role,soft):
        label=f'anc{role}{soft}'
        if label in self.cache:return self.cache[label]
        z=self.z;v=self.votes
        pos=(z>.65)&(v>=2)
        if not pos.any():
            pos=z==z.max()
            if pos.all():pos=torch.arange(len(z),device=z.device)==0
        bg=((z< -1.5)|((v==0)&(z<0)))&~pos
        if not bg.any():bg=(z==z.min())&~pos
        neg=torch.zeros_like(z)
        if role!='bg':
            a,b,c=self.contrast(role)
            # Independent ring evidence on unclaimed points only.
            strength=torch.minimum(b-a,b-c+.25)
            neg=((strength>.25)&~pos&~bg).float()
            if soft:neg*=torch.sigmoid(2*(strength-.25))
        p=pos.float();g=bg.float()
        if soft:
            p*=torch.sigmoid(2*(z-.65)).clamp_min(.25)
            g*=torch.sigmoid(-2*z)
        self.cache[label]=(p,neg,g)
        return p,neg,g
    def mat(self,space):
        if space not in self.cache:
            q=self.raw if space=='raw' else self.qd
            self.cache[space]=(q@q.T).clamp(-1,1)
        return self.cache[space]
    def graph(self,space):
        key='graph'+space
        if key not in self.cache:
            points=coords()
            logw=(self.mat(space)-1)/.07-torch.cdist(points,points).square()/(2*8**2)
            logw.fill_diagonal_(-torch.inf)
            w,j=logw.topk(50,1)
            self.cache[key]=w.softmax(1),j
        return self.cache[key]
    def solve(self,role,soft,space,method):
        key=(role,soft,space,method)
        if key in self.cache:return self.cache[key]
        p,s,g=self.anchors(role,soft)
        if method=='rw':
            w,j=self.graph(space)
            y=p-s-g
            free=1-p-s-g
            out=y
            for _ in range(20):out=y+free*(w*out[j]).sum(1)
            out=out*2
        else:
            slug='kernel'+space
            if slug not in self.cache:
                self.cache[slug]=((self.mat(space)-1)/.05).exp()
            kernel=self.cache[slug]
            weights=torch.stack([p,s,g],1)
            densities=kernel@(weights/weights.sum(0).clamp_min(1))
            fg,sib,bg=densities.T
            neg=torch.where(s.sum()>0,.5*(sib+bg),bg)
            out=((fg+1e-12).log()-(neg+1e-12).log()).clamp(-6,6)
        self.cache[key]=out
        return out
    def scope(self,tag):
        full=torch.ones_like(self.m)
        if self.n in (0,4096):
            return (self.fwd if self.n else self.raw.new_full((4096,),-1)),full
        if tag.startswith('x_'):
            if tag=='x_split':
                a,b,c=self.contrast('ring')
                u=a-torch.logaddexp(b,c)+math.log(2)
            else:u=self.field(tag[2:])
            return u-center(u),self.gate(1)
        role,soft,space,method,mode=tag.split('-')
        h=self.solve(role,int(soft),space,method)
        if mode=='pure':return h,full
        # Keep the same scale across domains and across episodes.
        gain={'weak':.25,'strong':1.}.get(mode,.5)
        return self.z+gain*h,(full if mode=='free' else self.gate(1))
    def predict(self,tag):
        u,v=self.scope(tag)
        return (up(u)>0)&gate_up(v.view(64,64),1024,1024)
