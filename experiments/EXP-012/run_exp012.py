"""Parallel evaluation. Each result is atomically written once per stage and pair."""
from scope import *
from cycle import sample,refine,downsample_mask
import time,hashlib,os,json
import numpy as np

def meas(y,truth,sib):
    tp=(y&truth).flatten(1).sum(1,dtype=torch.int32)
    return torch.stack([tp,y.flatten(1).sum(1,dtype=torch.int32)-tp,
                        truth.sum(dtype=torch.int32)-tp,(y&sib).flatten(1).sum(1,dtype=torch.int32)],1)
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
def anchor_stats(pair,g,other):
    vals=[];labels=[]
    for role,soft in dict.fromkeys(tuple(t.split('-')[:2]) for t in TAGS if '-' in t):
        if pair.n in (0,4096):abc=[torch.zeros_like(g)]*3
        else:abc=pair.anchors(role,int(soft))
        for name,a in zip(['core','sib','bg'],abc):
            labels.append(role+'_'+soft+'_'+name)
            a=(a>0)
            vals.append(torch.stack([a.sum(),(g&a).sum(),(a&other).sum()]))
    return labels,torch.stack(vals).cpu().numpy()

def eval_pair(pair,gt,sib,phase,crf):
    g=downsample_mask(gt[None,None],64,64).flatten()
    if phase==1:
        labels,anchors=anchor_stats(pair,g,F.avg_pool2d(sib[None,None].float(),16).flatten()>.5)
        u,v=map(torch.stack,zip(*(pair.scope(t) for t in TAGS)))
        assert torch.isfinite(u).all()
        stats=diag(u,v,g)
        # Secondary ceiling with fixed veto, even for pure fields.
        same=diag(u,pair.gate(1)[None].expand_as(v),g)
        vals=[]
        for a,b in zip(u.split(8),v.split(8)):
            scale=lambda z:F.interpolate(z.view(-1,1,64,64).float(),(1024,1024),mode='bilinear',align_corners=False)[:,0]
            y=(scale(a)>0)&(scale(b)>.5)
            vals.append(meas(y,gt,sib))
        return dict(names=TAGS,X=torch.cat(vals).cpu().numpy(),D=torch.cat([stats,same],1).cpu().numpy(),labels=labels,A=anchors)
    tags=json.loads(Path('short.json').read_text())
    vals=[];change=[]
    ref=pair.predict('x_kde')
    for tag in tags:
        y=pair.predict(tag)
        post=refine(crf,pair.q,y)
        vals.append(meas(torch.stack([y,post]),gt,sib))
        change.append(meas(torch.stack([y&~ref,ref&~y]),gt,sib))
    return dict(names=tags,X=torch.stack(vals).cpu().numpy(),changes=torch.stack(change).cpu().numpy())

@torch.no_grad()
def main():
    phase,rank,workers=map(int,sys.argv[1:4])
    model,crf=init()
    assert hashlib.sha256(model.positional_basis.cpu().numpy().tobytes()).hexdigest()=='700e7dee5ec00b454deb5878a679e7524edff168ebdc4cf1c327e2bae0130b71'
    start=time.time();done=0
    # Claim blocks using an exclusive directory; faster GPUs take more blocks.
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
            sp=Path(f'sib{f}/{i:04}.npz')
            for _ in range(900):
                if sp.exists():break
                time.sleep(2)
            with np.load(sp) as a:
                assert a['index']==i
                sib=torch.tensor(np.unpackbits(a['sib']).reshape(1024,1024),device='cuda').bool()
            s,q,mask,packed=sample(model,f,i)
            gt=torch.tensor(np.unpackbits(packed).reshape(1024,1024),device='cuda').bool()
            assert not (gt&sib).any()
            pair=Scope(model,embed(model,s,q),mask,q)
            record=eval_pair(pair,gt,sib,phase,crf)
            tmp=out.with_suffix('.tmp')
            with tmp.open('wb') as file:np.savez(file,index=i,area=pair.n,total=int(sib.sum()),**record)
            tmp.replace(out)
            del pair
            done+=1
            if done<=3 or done%100==0:print(f,i,done,round(time.time()-start,1),torch.cuda.max_memory_allocated()//1048576,flush=True)
    print('DONE',done,flush=True)
if __name__=='__main__':main()
