"""Exploratory area controls: specified after inspecting folds 0-2."""
from pathlib import Path
import time,argparse
import numpy as np
from PIL import Image
from evaluate import torch,F,init_crf,crf_refine,upsample_mask,build_transform,load_image,snaps
from methods import POST
EXTRA=['max_area','upper','raw_pseudo','two_views','add2','add3','add_vote']
def decide(grids,s,gap,m):
    three=grids[np.argsort(-s,kind='stable')[:3]]
    core=three.all(0);u=three.any(0);top=three[0]
    agree=(gap>0).sum(0)
    out=dict(max_area=three[three.sum(1).argmax()],upper=u,raw_pseudo=core|(u&(gap[2]>0)),
             two_views=core|(u&(agree>=2)),add2=top|(u&(agree>=2)),add3=top|(u&(agree==3)),
             add_vote=top|(three.sum(0)>=2))
    if not m.any() or m.all():
        for k in EXTRA[2:6]:out[k]=top
    return out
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
    folder=root/f'extra_fold{f}'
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
                pred=decide(np.unpackbits(z['grid'],axis=1).astype(bool),z['scores'][:,2],z['gap'],np.unpackbits(z['sup']))
                gt=torch.as_tensor(np.unpackbits(z['gt']).reshape(1024,1024),device='cuda').bool()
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
            tmp=dest.with_suffix('.tmp')
            with tmp.open('wb') as file:
                np.savez_compressed(file,index=i,names=[k+'__pre' for k in pred]+[k+'__crf' for k in EXTRA],counts=counts)
            tmp.replace(dest)
            pending.remove(i)
            count+=1;progress+=1
            if count in (1,5) or count%100==0 or not pending:print('extra',f,i,count,round(time.time()-start,1),'CRFs',cost,flush=True)
        if pending and not progress:time.sleep(15)
if __name__=='__main__':main()
