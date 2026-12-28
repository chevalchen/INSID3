"""Exploratory extension beyond top three. Runs after expansion and reuses exact duplicate mask counts."""
from pathlib import Path
import time,argparse
import numpy as np
from PIL import Image
from evaluate import torch,F,init_crf,crf_refine,upsample_mask,build_transform,load_image,snaps
from methods import POST
EXTRA=['tail6','halo','rescue','veto','rescue_veto']
def decide(grid,s,gap,m,nn):
    g=grid[np.argsort(-s,kind='stable')[:3]]
    u=g.any(0); u9=grid.any(0);core=g.all(0)
    pos=(gap>0).sum(0)
    hit=m[nn].sum(0)
    base=g[0]|(u&(pos>=2))
    band=np.pad(u.reshape(64,64),1)
    neighbor=np.logical_or.reduce([band[a:a+64,b:b+64] for a in range(3) for b in range(3)]).ravel()
    beyond=(~u)&u9&(pos==3)&(hit>=2)
    halo=(~u9)&neighbor&(pos==3)&(hit==3)
    veto=core&(pos==0)&(hit==0)
    if not m.any() or m.all():
        base=g[0];beyond[:]=False;halo[:]=False;veto[:]=False
    final=base|beyond|halo
    return dict(tail6=base|beyond,halo=base|halo,rescue=final,veto=base&~veto,rescue_veto=final&~veto),base
@torch.no_grad()
def main():
    ap=argparse.ArgumentParser()
    for n in ['fold','lo','hi']:ap.add_argument('--'+n,type=int,required=True)
    ap.add_argument('--out-dir',type=Path,required=True)
    a=ap.parse_args()
    root=a.out_dir;f=a.fold
    src=snaps(f)
    torch.set_num_threads(1)
    torch.manual_seed(0)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    crf=init_crf(640,'cuda')
    transform=build_transform(1024)
    folder=root/f'beyond_fold{f}'
    folder.mkdir(exist_ok=True)
    pending=set(range(a.lo,a.hi))
    start=time.time();count=0;cost=0
    while pending:
        progress=0
        for i in sorted(pending):
            dest=folder/f'{i:04}.npz'
            if dest.exists():pending.remove(i);continue
            old=root/f'eval_fold{f}'/dest.name
            if not old.exists():continue
            with np.load(old) as e:
                assert e['index']==i
                cache={v.tobytes():c for v,c in zip(e['selected'],e['counts'][-len(POST):])}
            with np.load(root/f'rows_fold{f}'/dest.name) as z:
                pred,base=decide(np.unpackbits(z['grid'],axis=1).astype(bool),z['scores'][:,2],z['gap'],np.unpackbits(z['sup']).astype(bool),z['nn'])
                gt=torch.as_tensor(np.unpackbits(z['gt']).reshape(1024,1024),device='cuda').bool()
            with np.load(root/f'extra_fold{f}'/dest.name) as extra:
                cache[np.packbits(base).tobytes()]=extra['counts'][list(extra['names']).index('add2__crf')]
            image=None
            def measure(p):
                tp=(p & gt).sum(dtype=torch.int32)
                return torch.stack((tp,p.sum(dtype=torch.int32)-tp,gt.sum(dtype=torch.int32)-tp))
            pre=[];post=[]
            for k,v in pred.items():
                grid=torch.as_tensor(v.reshape(64,64),device='cuda')
                pre.append(measure(upsample_mask(grid,1024,1024)))
                if k not in EXTRA:continue
                key=np.packbits(v).tobytes()
                if key not in cache:
                    if image is None:
                        with np.load(src[i]) as h:image=load_image(Image.fromarray(h['query']),transform,'cuda')[0]
                        image=F.interpolate(image,size=(640,640),mode='bilinear',align_corners=False)
                    if v.any() and not v.all():
                        refined=crf_refine(*crf,image,upsample_mask(grid,640,640))
                        cache[key]=measure(upsample_mask(refined,1024,1024)).cpu().numpy()
                        cost+=1
                    else:cache[key]=pre[-1].cpu().numpy()
                post.append(cache[key])
            counts=np.concatenate([torch.stack(pre).cpu().numpy(),np.stack(post)])
            top=base
            changes=[]
            for layer in ('tail6','halo','veto'):
                g=torch.as_tensor((pred[layer]^top).reshape(64,64),device='cuda')
                changes.append(measure(g.repeat_interleave(16,0).repeat_interleave(16,1)))
            tmp=dest.with_suffix('.tmp')
            with tmp.open('wb') as file:
                np.savez_compressed(file,index=i,names=[k+'__pre' for k in pred]+[k+'__crf' for k in EXTRA],counts=counts,changes=torch.stack(changes).cpu().numpy())
            tmp.replace(dest)
            pending.remove(i)
            count+=1;progress+=1
            if count in (1,5) or count%100==0 or not pending:print('beyond',f,i,count,round(time.time()-start,1),'CRFs',cost,flush=True)
        if pending and not progress:time.sleep(15)
if __name__=='__main__':main()
