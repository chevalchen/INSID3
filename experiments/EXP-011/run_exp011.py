"""A/B, then C, then locked CRF shortlist. Metrics and oracle run outside prediction."""
from cycle import *
import time,json,hashlib,os
def ab(pair):
    v=pair.gate(1) if pair.n not in (0,4096) else pair.gate(0)
    for name in FIELDS:
        u=pair.field(name)
        keys=choices(name)
        normal=[k for k in keys if not k.startswith('ratio')]
        yield name,u,v,pair.cuts(u,v,normal),False
        for key in sorted(set(keys)-set(normal)):
            z=direct(pair,name,key=='ratio_reg')
            k='soft_'+name.split('_')[1]
            yield name,z,v,{key:pair.cuts(z,v,[k])[k]},False

def report_group(name,u,v,dec,binary,gt,g64):
    # All objective values for the oracle are computed only after decoding.
    keys=list(dec)
    tau=torch.stack([torch.as_tensor(dec[k],device=u.device,dtype=u.dtype) for k in keys])
    patch=(u[None]>tau[:,None])&v[None]
    if binary:
        full=F.interpolate(patch.float().reshape(-1,1,64,64),(1024,1024),mode='bilinear',align_corners=False)[:,0]>.5
    else:
        full=(up(u)[None]>tau[:,None,None])&gate_up(v.view(64,64),1024,1024)
    j,t,end=order(u,v)
    z=g64[j].long().cumsum(0)
    union=g64.sum()+torch.arange(1,len(j)+1,device=u.device)-z
    oracle=(z/union.clamp_min(1)).masked_fill(~end,-1).max()
    def stats(p,y):
        t=(p&y).flatten(1).sum(1,dtype=torch.int32)
        return torch.stack([t,p.flatten(1).sum(1,dtype=torch.int32)-t,y.sum(dtype=torch.int32)-t],1)
    return [name+'__'+k for k in keys],torch.cat([stats(full,gt),stats(patch,g64)],1),tau,oracle

def counts(y,gt):
    tp=(y&gt).sum(dtype=torch.int32)
    return torch.stack([tp,y.sum(dtype=torch.int32)-tp,gt.sum(dtype=torch.int32)-tp])

def refs(model,maps,s,q,mask,crf,gt):
    r={}
    for k,cls in [('wtc',Cut),('frost',FROST)]:
        y=reference(cls,model,maps,s,q,mask)
        r[k+'_pre']=counts(y,gt)
        r[k+'_post']=counts(refine(crf,q,y),gt)
    return torch.stack(list(r.values()))

def run(pair,gt,phase):
    groups=ab(pair) if phase==1 else stage_c(pair,phase==4)
    g64=downsample_mask(gt[None,None],64,64).reshape(-1)
    names=[];vals=[];taus=[];oracle=[]
    for name,u,v,dec,binary in groups:
        n,c,t,o=report_group(name,u,v,dec,binary,gt,g64)
        names.extend(n);vals.append(c);taus.append(t);oracle.extend([o]*len(n))
    X=torch.cat(vals).cpu().numpy()
    scores=torch.stack(oracle).cpu().numpy()
    t=torch.cat(taus).cpu().numpy()
    assert np.isfinite(t).all() and np.isfinite(scores).all()
    assert np.all(X[:,3]/X[:,3:].sum(1).clip(1)<=scores+1e-6)
    return dict(names=names,X=X,oracle=scores,tau=t)

@torch.no_grad()
def main():
    global stage_c
    phase,rank,workers=map(int,sys.argv[1:4])
    if phase>1:from variants import stage_c,shortlist
    model,crf=init()
    digest=hashlib.sha256(model.positional_basis.cpu().numpy().tobytes()).hexdigest()
    assert digest=='700e7dee5ec00b454deb5878a679e7524edff168ebdc4cf1c327e2bae0130b71'
    start=time.time();done=0
    for index in range(rank,sum(N),workers):
        f=int(np.searchsorted(np.cumsum(N),index,side='right'))
        i=index-sum(N[:f])
        folder=Path(f'p{phase}_{f}');folder.mkdir(exist_ok=True)
        path=folder/f'{i:04}.npz'
        if path.exists():continue
        s,q,mask,packed=sample(model,f,i)
        maps=embed(model,s,q)
        pair=Pair(model,maps,mask,q)
        gt=torch.as_tensor(np.unpackbits(packed).reshape(1024,1024),device='cuda').bool()
        if phase!=3:
            row=run(pair,gt,phase)
            if phase==1:
                row['ref']=refs(model,maps,s,q,mask,crf,gt).cpu().numpy()
                if i<10 and pair.n not in (0,4096):
                    x,y=pair.white[2:]
                    row['fp64']=np.array([float((logreg(x.double(),y.double(),pair.m,l)-pair.field(k)).abs().max()) for k,l in [('lr01',.01),('lr05',.05)]])
        else:
            names=[];values=[]
            for tag,pred in shortlist(pair):
                names.append(tag);values.append(torch.cat([counts(pred,gt),counts(refine(crf,q,pred),gt)]))
            row=dict(names=names,X=torch.stack(values).cpu().numpy())
        tmp=path.with_suffix('.tmp')
        with tmp.open('wb') as buf:np.savez(buf,index=i,area=pair.n,**row)
        tmp.replace(path)
        del pair,maps
        done+=1
        if done<=3 or done%100==0:print(f,i,done,round(time.time()-start,1),torch.cuda.max_memory_allocated()//1048576,flush=True)
    print('DONE',done,flush=True)
if __name__=='__main__':main()
