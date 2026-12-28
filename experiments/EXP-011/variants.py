"""C is a full factorial on globally locked field/cut pairs."""
from cycle import *
import json
def smooth(pair,u,kind):
    if kind=='none' or pair.n in (0,4096):return u
    alpha=int(kind[-1])/10
    if kind.startswith('sp'):
        if not hasattr(pair,'edge'):pair.edge=edges(pair.raw)
        j,w=pair.edge
        inc=lambda z:torch.zeros_like(u).scatter_add_(0,j.flatten(),z.flatten())
        d=((w.sum(1)+inc(w))*.5).clamp_min(1e-12).rsqrt()
        v=.5*w*d[:,None]*d[j]
        y=u
        for _ in range(10):
            y=(1-alpha)*u+alpha*((v*y[j]).sum(1)+inc(v*y[:,None]))
        return y
    rgb=F.adaptive_avg_pool2d(denormalize(pair.q[0]).clamp(0,1)[None],(64,64))[0].flatten(1).T
    x=pair.white[2];m=pair.m
    return bilateral_propagate(u,pair.raw,rgb,coords().long(),F.normalize(x[m].mean(0),dim=0),F.normalize(x[~m].mean(0),dim=0),alpha=alpha)
def parts(tag):
    name,key=tag.split('__')
    return (*name.split(':'),key) if ':' in name else (name,'none','1','cont',key)
def field_cut(pair,name,key):
    if key.startswith('ratio'):
        return direct(pair,name,key=='ratio_reg'),'soft_'+name.split('_')[1]
    return pair.field(name),key
def gate(pair,k):return pair.gate(int(k)) if pair.n not in (0,4096) else pair.gate(0)
def stage_c(pair,extra=False):
    lock=json.loads(Path('lock.json').read_text())
    for tag in ([lock['all']['kde']] if extra else lock['c']):
        name,key=tag.split('__')
        z,actual=field_cut(pair,name,key)
        for kind in ['none','sp4','sp6','bil5','bil7']:
            u=smooth(pair,z,kind)
            for k in [0,1,2]:
                v=gate(pair,k)
                t=pair.cuts(u,v,[actual])[actual]
                for how in ['cont','bin']:
                    yield f'{name}:{kind}:{k}:{how}',u,v,{key:t},how=='bin'
def decode(pair,tag):
    name,kind,k,how,key=parts(tag)
    z,actual=field_cut(pair,name,key)
    v=gate(pair,k)
    u=smooth(pair,z,kind)
    t=pair.cuts(u,v,[actual])[actual]
    return u,v,t,actual,how=='bin'
def predict(pair,tag):
    u,v,t,_,binary=decode(pair,tag)
    return interp_mask(u,v,t,binary)
def shortlist(pair):
    for tag in json.loads(Path('short.json').read_text()):yield tag,predict(pair,tag)
