"""Evaluate on the original 1024 grid and run official 640 CRF once per distinct core mask."""
import argparse,time,sys
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from methods import POST,unpack,decisions
here=Path(__file__).resolve().parent
root=here.parent
sys.path.insert(0,str(root/'area_e08b4be_01'))
from utils.data import load_image,build_transform
from utils.refinement import upsample_mask,init_crf,crf_refine

def snaps(f):
    if not f:return {int(z.stem):z for z in (root/'exp003_tree_01').glob('*/snap/*.npz')}
    sub='exp007c_f01_01' if f==1 else 'exp008_adapt_01'
    return {int(z.stem):z for z in (root/sub/f'fold{f}_snaps').glob('*.npz')}

@torch.no_grad()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--fold',type=int,required=True)
    ap.add_argument('--lo',type=int,required=True)
    ap.add_argument('--hi',type=int,required=True)
    ap.add_argument('--out-dir',type=Path,required=True)
    a=ap.parse_args()
    f=a.fold
    src=snaps(f)
    assert len(src)==[2500,959,2500,2500][f]
    torch.set_num_threads(1)
    torch.manual_seed(0)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    crf=init_crf(640,'cuda')
    transform=build_transform(1024)
    folder=a.out_dir/f'eval_fold{f}'
    folder.mkdir(exist_ok=True)
    start=time.time();count=0;cost=0
    with np.load(root/'exp008_adapt_01'/f'counts_fold{f}.zip') as d:
        orig=d['counts'][:,[list(d['configs']).index('qbg05__cyc_both_9__'+k) for k in ('pre','crf')]]
    pending=set(range(a.lo,a.hi))
    while pending:
        progress=0
        for i in sorted(pending):
            path=folder/f'{i:04}.npz'
            if path.exists():
                pending.remove(i);continue
            inp=a.out_dir/f'rows_fold{f}'/path.name
            if not inp.exists():continue
            with np.load(inp) as z:
                assert z['index']==i
                features=unpack(z)
                pred,info=decisions(*features,seed=90000+10000*f+i)
                gt=z['gt']
                counts=z['counts']
                delta=z['delta']
            with np.load(src[i]) as h:
                assert np.array_equal(h['gt'],gt)
                image=load_image(Image.fromarray(h['query']),transform,'cuda')[0]
            image=F.interpolate(image,size=(640,640),mode='bilinear',align_corners=False)
            truth=torch.as_tensor(np.unpackbits(gt).reshape(1024,1024),device='cuda').bool()
            def measure(y):
                tp=(truth&y).sum(dtype=torch.int32)
                return torch.stack((tp,y.sum(dtype=torch.int32)-tp,truth.sum(dtype=torch.int32)-tp))
            memo={}
            result={}
            for k in sorted(pred,key=lambda k:k not in POST):
                m=pred[k]
                key=m.tobytes()
                if key not in memo:
                    g=torch.as_tensor(m.reshape(64,64),device='cuda')
                    pre=measure(upsample_mask(g,1024,1024))
                    post=None
                    if k in POST:
                        if g.any() and not g.all():
                            refined=crf_refine(*crf,image,upsample_mask(g,640,640))
                            post=measure(upsample_mask(refined,1024,1024))
                            cost+=1
                        else:post=pre
                    memo[key]=pre,post
                result[k]=memo[key]
            matrix=torch.stack([result[k][0] for k in pred]+[result[k][1] for k in POST]).cpu().numpy()
            names=[k+'__pre' for k in pred]+[k+'__crf' for k in POST]
            assert np.array_equal(matrix[0],counts[features[1][:,2].argmax()])
            dif=matrix[[0,len(pred)]]-orig[i]
            tmp=path.with_suffix('.tmp')
            with tmp.open('wb') as file:
                np.savez_compressed(file,index=i,counts=matrix,names=names,info=info,delta=delta,diff=dif,
                                    selected=np.packbits(np.stack([pred[k] for k in POST]),axis=1))
            tmp.replace(path)
            pending.remove(i)
            progress+=1;count+=1
            if count in (1,5) or count%100==0 or not pending:
                print('eval',f,i,count,round(time.time()-start,1),'CRFs',cost,'diff',abs(dif).max(),flush=True)
        if pending and not progress:time.sleep(10)
if __name__=='__main__':main()
