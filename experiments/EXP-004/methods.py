"""EXP-004. Only inference inputs are used here. No ground truth."""
import numpy as np
FULL=('E5','E5_vote','E5_local','E5_dual')
def norm(x):
    return np.clip(x,0.,1.)
def anchored(x,anchors):
    hi,lo=anchors
    return norm((x-lo)/max(1.e-6,hi-lo))
def scores(d,ablate=False):
    # A single fallback for missing evidence, no seed boost in the new full models.
    cand=d['r']>0
    base=d['base']
    result={'E0':base}
    seed=int(d['seed'])
    e1=d['cross']*d['intra']*d['r']>.2 if ablate else None
    no_pair=(seed<0 or min(d['npos'],d['nneg'])==0)
    if no_pair:
        result.update({g:base for g in FULL})
        if ablate:result.update(E1=e1,E2=base,E3=base,E4=base)
        return result,{},True
    # Project a unit cluster prototype onto the axis of two unit class prototypes.
    # Endpoints of the axis map to 0 and 1. Cosine ties map to 0.5.
    def axis(f,b,c):
        return norm(.5+.5*(f-b)/max(1.e-6,1.-float(c)))
    selfscore=axis(d['rawf'],d['rawb'],d['rawcos'])
    anchor=d['rawcrossanchors']
    p=d['p']
    cross=anchored(d['cross'],anchor) if anchor[0]>anchor[1]+1.e-6 else p
    support=axis(d['sf'],d['sb'],d['scos']) if 'sf' in d else cross
    # Local context. Exclude the region being classified from both sets.
    sim=d['rawpair'].copy()
    np.fill_diagonal(sim,-2.)
    pos=np.where(p>.8,sim,-2.).max(1)
    neg=np.where(p<.2,sim,-2.).max(1)
    local=np.where((pos> -1)&(neg> -1),1/(1+np.exp(np.clip((neg-pos)/.07,-60,60))),selfscore)
    continuous={'E5':.5*(cross+selfscore),
                'E5_vote':.5*(p+selfscore),
                'E5_local':.5*p+.25*(selfscore+local),
                'E5_dual':.25*(support+p+axis(d['debf'],d['debb'],d['debcos'])+selfscore)}
    result.update({g:cand&(v>.5) for g,v in continuous.items()})
    if ablate:
        # E2/E3 keep original seed privilege and product. E4 keeps seed,
        # but fuses calibrated cross, intra evidence and coverage by averaging.
        w=d['r'].copy()
        w[seed]=1.
        result['E1']=e1
        result['E2']=cand&(d['cross']*d['rawf']*w>.2)
        result['E3']=cand&(d['cross']*selfscore*w>.2)
        result['E4']=cand&((cross+norm(d['intra'])+w)/3>.5)
    return result,continuous,False
