"""External comparisons. Never called by Prior.predict13()."""
from prior import *
from ref10.model.threshold import windowed_valley_tau
import numpy as np
def oldfield(pair):
    u,v=pair.scope('bg-0-deb-kde-free')
    if pair.n in (0,4096):return u,u
    return u,pair.signal+.5*pair.solve('bg',0,'deb','kde')
def valley(u):
    z=np.sort(u.detach().cpu().numpy().astype(np.float64))
    a=z[z>0]
    return u-(windowed_valley_tau(a,1.,z) if len(a) else 0.)
def controls(pair):
    old,raw=oldfield(pair)
    vals={'old':old,'valley':valley(raw),'valley_shift':valley(old)}
    for f in families:
        vals['fixed'+f]=pair.trace(f,4,raw)[-1][0]
    return vals
def single(pair,k):
    if '_' not in k or k=='valley_shift':
        v=controls(pair)[k]
        return v,torch.ones_like(v,dtype=torch.bool)
    return pair.single(k)
