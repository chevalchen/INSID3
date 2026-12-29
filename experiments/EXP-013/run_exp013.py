"""Evaluation only. The runner decodes images, then scores independent outputs."""
from controls import *
from scipy.ndimage import label
import hashlib,time,json,os
rules=['free','pix','any','core']
def counts(y,g):
    t=(y&g).flatten(1).sum(1,dtype=torch.int32)
    return torch.stack([t,y.flatten(1).sum(1,dtype=torch.int32)-t,g.sum(dtype=torch.int32)-t],1)

def diag(u,v,g):
    # Same valid superlevel sets as EXP-011, all-equal scores grouped.
    h,j=u.masked_fill(~v,-torch.inf).sort(dim=1,descending=True,stable=True)
    end=torch.cat([h[:,1:]!=h[:,:-1],torch.ones_like(h[:,-1:],dtype=torch.bool)],1)&h.isfinite()
    z=g[j].int().cumsum(1)
    den=g.sum()+torch.arange(1,u.shape[1]+1,device=u.device)-z
    oracle=(z/den.clamp_min(1)).masked_fill(~end,0).amax(1)
    pred=(u>0)&v
    actual=(pred&g).sum(1)/(pred|g).sum(1).clamp_min(1)
    assert (actual<=oracle+1e-6).all()
    return torch.stack([oracle,actual],1)

def evaluate(p,g):
    ref=controls(p)
    tr={key(f,t,'free'):(u,a) for f in families for t,(u,a) in enumerate(p.trace(f))}
    a=torch.stack([x[1] for x in tr.values()])
    fields=list(ref)+list(tr)
    u=torch.stack(list(ref.values())+[x[0] for x in tr.values()])
    assert torch.isfinite(u).all()
    logits=u[len(ref):]
    gates=p.filters(logits,rules)
    names=list(ref)+[key(f,t,gname) for gname in rules for f in families for t in range(5)]
    xs,vs=zip(*(apply_component(logits,gates[k],k) for k in rules))
    scores=torch.cat([u[:len(ref)],*xs])
    vetos=torch.cat([torch.ones_like(u[:len(ref)],dtype=torch.bool),*vs])
    # The ceiling is defined for the ungated scalar field, never over decision-dependent CCL.
    g64=downsample_mask(g[None,None],64,64).flatten()
    grid=counts((scores>0)&vetos,g64)
    d=diag(u,torch.ones_like(u,dtype=torch.bool),g64)
    chunks=[counts(decode(x,y),g) for x,y in zip(scores.split(8),vetos.split(8))]
    cc,n=label(g64.cpu().numpy().reshape(64,64))
    pieces=np.bincount(cc.ravel())[1:]
    return dict(names=names,fields=fields,X=torch.cat(chunks).cpu().numpy(),D=d.cpu().numpy(),
                grid=grid.cpu().numpy(),prior=a.cpu().numpy(),scale=float(p.beta),parts=int((pieces>=4).sum()))
def post(p,g,crf,short):
    cache=controls(p)
    for f in families:
        if any(k.startswith(f+'_') for k in short):
            for i,(u,_) in enumerate(p.trace(f)):cache[key(f,i,'free')]=u
    out=[];seen={};masks=[]
    for k in short:
        if k in cache:
            u=cache[k];v=torch.ones_like(u,dtype=torch.bool)
        else:
            f,t,r=parse(k);u=cache[key(f,t,'free')];v=p.filters(u[None],[r])[r][0]
            u,v=apply_component(u,v,r)
        y=decode(u,v)[0]
        base=k.rsplit('_',1)[0]
        if base in seen and torch.equal(y,seen[base][0]):val,postmask=seen[base][1:]
        else:
            postmask=refine(crf,p.q,y)
            val=counts(torch.stack([y,postmask]),g)
        if k.endswith('_free'):seen[base]=(y,val,postmask)
        masks.append(F.avg_pool2d(postmask.float()[None,None],16)[0,0]>.5)
        out.append(val)
    # Evaluation only. Match separated target regions after all predictions.
    cc,n=label(downsample_mask(g[None,None],64,64).cpu().numpy().reshape(64,64))
    size=np.bincount(cc.ravel(),minlength=n+1)[1:]
    reg=(cc[None]==(1+np.where(size>=4)[0])[:,None,None])
    y=np.stack([np.count_nonzero(m&reg,axis=(1,2)) for m in torch.stack(masks).cpu().numpy()])
    hits=(2*y>=size[size>=4]).sum(1)
    return dict(names=short,X=torch.stack(out).cpu().numpy(),hits=hits)

@torch.no_grad()
def main():
    phase,rank=map(int,sys.argv[1:3])
    model,crf=init()
    assert hashlib.sha256(model.positional_basis.cpu().numpy().tobytes()).hexdigest()=='700e7dee5ec00b454deb5878a679e7524edff168ebdc4cf1c327e2bae0130b71'
    if phase==2:short=json.loads(Path('short.json').read_text())
    start=time.time();done=0
    for offset in range(0,sum(N),12):
        block=Path(f'locks{phase}')/str(offset)
        try:block.mkdir(parents=True)
        except FileExistsError:continue
        for idx in range(offset,min(sum(N),offset+12)):
            f=int(np.searchsorted(np.cumsum(N),idx,side='right'))
            i=idx-sum(N[:f])
            out=Path(f'p{phase}_{f}/{i:04}.npz')
            out.parent.mkdir(exist_ok=True)
            if out.exists():continue
            s,q,m,packed=sample(model,f,i)
            p=Prior(model,embed(model,s,q),m,q)
            gt=torch.tensor(np.unpackbits(packed).reshape(1024,1024),device='cuda').bool()
            row=evaluate(p,gt) if phase==1 else post(p,gt,crf,short)
            with out.with_suffix('.tmp').open('wb') as b:np.savez(b,index=i,area=p.n,**row)
            out.with_suffix('.tmp').replace(out)
            del p
            done+=1
            if done<=3 or done%100==0:print(f,i,done,round(time.time()-start,1),torch.cuda.max_memory_allocated()//1048576,flush=True)
    print('DONE',done,flush=True)
if __name__=='__main__':main()
