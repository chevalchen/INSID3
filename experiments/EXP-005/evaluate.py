"""Shared node computations, original INSID3 scores. Scoring is isolated from inference."""
import time,sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from prepare import cache, old, previous, INSID3, here, out
from utils.clustering import compute_cluster_prototypes
from utils.refinement import upsample_mask
from cuts import NAMES, make_plans, N, ADAPT, DEB
previous.compute_cluster_prototypes=compute_cluster_prototypes
previous.upsample_mask=upsample_mask
rows=here/'rows'
rows.mkdir(exist_ok=True)
class Aggregator:
    merge_threshold=.2
    _seed_and_aggregate=INSID3._seed_and_aggregate

def predict(d,plans,check):
    raw,deb,ref=(d[x].cuda() for x in ('raw','deb','ref'))
    x,y=[f[0].flatten(1).T for f in (raw,deb)]
    cm=d['cm'].astype(bool).ravel()
    cand=torch.as_tensor(cm,device='cuda').reshape(64,64)
    v=dict(feat_tgt=raw,feat_tgt_deb=deb,feat_tgt_deb_flat=y,candidate_mask=cand,ref_prototype=ref)
    sim=torch.einsum('bchw,cd->bhw',deb,ref).flatten()
    memo={}
    def aggregate(z):
        if not cm.any():return cand,-1
        area=np.bincount(z)
        k=len(area)
        hits=np.bincount(z[cm],minlength=k)
        ids=np.flatnonzero(hits)
        # A noncandidate has weight zero and cannot be a seed. Keep K rows for einsum.
        order=z.argsort(kind='stable')
        end=area.cumsum()
        data=[]
        for j in ids:
            idx=order[end[j]-area[j]:end[j]]
            key=idx.tobytes()
            if key not in memo:
                i=torch.as_tensor(idx,device='cuda')
                memo[key]=(F.normalize(x[i].mean(0),dim=0),F.normalize(y[i].mean(0),dim=0),sim[i].mean())
            data.append(memo[key])
        r,b,f=map(torch.stack,zip(*data))
        si=int((ref.T@b.T).squeeze(0).argmax())
        seed=int(ids[si])
        m=torch.as_tensor(ids,device='cuda')
        whole=r.new_zeros((k,r.shape[1]))
        whole[m]=r
        intra=torch.einsum('c,kc->k',whole[seed],whole)
        weight=torch.as_tensor(np.stack((hits[ids],area[ids])),device='cuda').float()
        weight=weight[0]/weight[1]
        weight[si]=1.
        result=torch.zeros(k,dtype=torch.bool,device='cuda')
        result[m]=(f*intra[m]*weight)>.2
        return result[torch.as_tensor(z.astype('int64'),device='cuda')].reshape(64,64),seed
    unique={}; masks=[]; seeds=[]
    for z,*_ in plans:
        key=z.tobytes()
        if key not in unique:unique[key]=aggregate(z)
        mask,seed=unique[key]
        masks.append(mask)
        seeds.append(seed)
    grid=torch.stack(masks)
    pred=F.interpolate(grid[:,None].float(),size=(1024,1024),mode='bilinear',align_corners=False)[:,0]>.5
    if check and cm.any():
        for g,(z,*_) in enumerate(plans):
            direct,s=previous.aggregate(Aggregator(),v,z.astype(np.int64))
            assert seeds[g]==s and torch.equal(direct,pred[g]),(d['index'],NAMES[g],s,seeds[g])
    return grid.cpu().numpy(),pred,np.asarray(seeds)

def score(i,plans,grid,pred,seeds,cm,check):
    with np.load(old[i]) as h,np.load(cache/f'{i:04}.npz') as base:
        gt=h['gt']
        assert np.array_equal(gt,base['gt'])
        for a,b in [('tau60','base'),('tau70','tau70'),('gain_5_cap70','gain_5')]:
            j=NAMES.index(a)
            assert np.array_equal(plans[j][0],h['z_'+b].ravel()),(i,a,'partition')
            assert np.array_equal(np.packbits(pred[j].cpu().numpy()),h[b]),(i,a,'prediction')
    truth=np.unpackbits(gt).reshape(1024,1024)
    pos=truth.reshape(64,16,64,16).sum((1,3)).ravel()
    fg=torch.as_tensor(truth,device='cuda').bool()
    tp=(pred & fg).sum((1,2),dtype=torch.int32).cpu().numpy().astype(np.int64)
    fp=pred.sum((1,2),dtype=torch.int32).cpu().numpy().astype(np.int64)-tp
    fn=int(pos.sum())-tp
    result=[]; depth=[]; splits=[]; labels=[]; k=[]; added=[]; reuse={}
    for j,(z,r,ids,sim) in enumerate(plans):
        key=z.tobytes()
        if key not in reuse:
            reuse[key]=[previous.oracle(z,pos),previous.oracle(z,pos,np.unique(z[cm]))]
        result.append(reuse[key]+[(tp[j],fp[j],fn[j])])
        labels.append(z)
        k.append(r+len(ids));added.append(len(ids))
        if NAMES[j] in ADAPT+DEB[-2:]:
            depth.append(np.pad(sim,(0,30-len(sim)),constant_values=np.nan))
            splits.append(np.pad(ids,(0,30-len(ids)),constant_values=-1))
    return dict(index=i,X=np.array(result,dtype='int32'),K=np.int16(k),added=np.int16(added),
                z=np.stack(labels),depth=np.stack(depth),splits=np.stack(splits),seed=seeds,
                grid=np.packbits(grid.reshape(len(pred),-1),axis=1),direct=check and bool(cm.any()))

@torch.no_grad()
def main():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    lo,step,hi=map(int,sys.argv[1:4])
    start=time.time()
    count=0
    print('start',lo,step,hi,flush=True)
    while True:
        pending=0
        for i in range(lo,hi,step):
            target=rows/f'{i:04}.npz'
            if target.exists():continue
            path=out/f'{i:04}.pt'
            if not path.exists():
                pending+=1
                continue
            d=torch.load(path,map_location='cpu',weights_only=False)
            assert d['index']==i
            check=i%250==0
            t=time.time()
            plans=make_plans(d)
            u=time.time()
            grid,pred,seeds=predict(d,plans,check)
            w=time.time()
            result=score(i,plans,grid,pred,seeds,d['cm'].astype(bool).ravel(),check)
            tmp=target.with_suffix(f'.{lo}.tmp')
            with tmp.open('wb') as f:np.savez(f,**result)
            tmp.replace(target)
            count+=1
            if count<4 or count%50==0 or check:
                print('verified',i,count,round(w-start,2),'cut/infer/score',*[round(a,3) for a in (u-t,w-u,time.time()-w)],'Kmax',max(result['K']),'direct',result['direct'],flush=True)
        if not pending:break
        time.sleep(5)
    print('done',count,time.time()-start)
if __name__=='__main__':main()
