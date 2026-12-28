"""Mask-level decisions. Inputs are restricted to predictions, support and correspondence evidence."""
import numpy as np

POST=['cycle','vote9','vote3','main','static_hamming','global_static','d2_local','raw_local',
      'balanced','cycle_precision','bridge','consensus_edit','edit9','rank_stable','support_coverage']
def decisions(grid,s,mask,back,gap,rev,nn,seed):
    # Always resolve equal re-ranking scores in original cycle order.
    order=np.argsort(-s[:,2],kind='stable')
    ids=order[:3]; g=grid[ids]; top=g[0]
    core=g.all(0); union=g.any(0); d=union&~core
    vote=g.sum(0)>=2
    rng=np.random.default_rng(seed)
    out={'cycle':top,'vote9':grid.sum(0)>=5,'vote3':vote,'small':g[g.sum(1).argmin()],
         'large':g[g.sum(1).argmax()],'random3':g[rng.integers(3)],'middle':grid[4],
         'cand_only':grid[s[:,0].argmax()],'e0_only':grid[s[:,1].argmax()]}
    def iou(x,y):
        return (x&y).sum(-1)/(x|y).sum(-1).clip(1)
    def pick(score):return g[score.argmax()]
    def pool(name,v):
        out[name]=grid[order[v[order].argmax()]]
    def harmon(a,b):return 2*a*b/(a+b).clip(1e-10)
    valid=mask.any() and not mask.all()
    same=np.zeros(len(g),dtype=bool)
    for j,space in enumerate(['static','d2','raw']):
        y=gap[j]>0
        local=core|(y&d)
        a=iou(g,local)
        out['main' if not j else space+'_local']=pick(a)
        out[space+'_hamming']=pick(-((g^y)&d).sum(1))
        out['global_'+space]=pick(iou(g,y))
        out[space+'_mix']=pick(a+s[ids,2])
        out[space+'_direct']=local
        out[space+'_nn5']=y
        # Two directed coverage tests: every selected query patch contributes to precision.
        precision=(grid&mask[nn[j]]).sum(1)/grid.sum(1).clip(1)
        recall=(grid[:,rev[j]]&mask).sum(1)/max(mask.sum(),1)
        symmetric=harmon(precision,recall)
        pool(space+'_symmetric',symmetric)
        pool(space+'_symmix',symmetric+s[:,2])
        # Counterfactual cost: retaining a false positive vs deleting a true positive.
        # Direct top-5 sign, and support foreground/background transported via reverse NN.
        pos=np.bincount(rev[j,mask],minlength=4096)
        neg=np.bincount(rev[j,~mask],minlength=4096)
        ratio=(pos-neg)/(pos+neg).clip(1)
        local_margin=2*y.astype(float)-1+ratio
        out[space+'_delta']=pick((g[:,d]*local_margin[d]).sum(1))
        if j==0:
            out['balanced']=pick(symmetric[ids])
            out['cycle_precision']=pick(harmon(precision[ids],s[ids,2]))
            pool('precision9',harmon(precision,s[:,2]))
            out['support_coverage']=pick(symmetric[ids]+s[ids,2])
        b=back[j]
        sc=iou(b,mask)
        pool(space+'_back',sc)
        pool(space+'_cross',sc+s[:,2])
        if j==1:
            # Keep forward seeds fixed. Weight support pixels in the reverse test only.
            degree=np.bincount(rev[j],minlength=4096)[rev[j]]
            for key,w in [('sqrt',degree**(-.5)),('inv',1./degree),('shuffle',rng.permutation(1./degree))]:
                wb=((b&mask)*w).sum(1)/((b|mask)*w).sum(1).clip(1e-9)
                pool('hub_'+key,wb+s[:,1])
                pool('hub_cand_'+key,wb)
    # Patch decisions restricted to proposal disagreement.
    pos=(gap>0).sum(0)
    def edit(zone,k):
        return (top & ~(zone & (pos<=3-k))) | (zone & (pos>=k))
    out['consensus_edit']=edit(d,3)
    out['majority_edit']=edit(d,2)
    out['edit9']=edit(grid.any(0)&~grid.all(0),3)
    out['majority9']=edit(grid.any(0)&~grid.all(0),2)
    out['bridge']=pick(iou(g,out['consensus_edit'])+s[ids,2])
    # Change only if two forward critics and the reverse nearest match agree.
    v=mask[nn].sum(0)
    out['mutual_edit']=(top&~(d&(pos==0)&(v==0)))|(d&(pos==3)&(v==3))
    for name,field in [('rank_stable',s[:,2]),('cand_stable',s[:,0])]:
        surface=field.reshape(3,3)
        pool(name,field+surface.mean(0)[np.arange(9)%3]+surface.mean(1)[np.arange(9)//3])
    # Empty support or absent background has no valid two-sided reference.
    if not valid:
        for name in list(out)[9:]:out[name]=top
    # EXP-008 reconstruction check (outside selection)
    check=iou(back[1],mask)
    info=np.array([len(np.unique(g,axis=0)),core.sum(),union.sum(),d.sum(),mask.sum(),
                   abs(check-s[:,0]).max(),s[ids[0],2]-s[ids[1],2],valid])
    return out,info

def unpack(z):
    bits=lambda k:np.unpackbits(z[k],axis=-1).astype(bool)
    return bits('grid'),z['scores'],bits('sup'),bits('back'),z['gap'],z['rev'],z['nn']
