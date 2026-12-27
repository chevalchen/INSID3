"""Reuse EXP-003's gain_5 tree cut. Record inference-only score inputs apart from evaluation."""
import sys, time, hashlib
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from unittest.mock import patch
from PIL import Image

work=Path(__file__).resolve().parent
root=work.parent
src=root/'exp003_tree_01'
files={int(f.stem):f for f in src.glob('*/snap/*.npz')}
assert len(files)==2500
sys.path.insert(0,str(root/'area_e08b4be_01'))
from models.insid3 import INSID3
from utils.clustering import compute_cluster_prototypes
out=work/'cache'
out.mkdir(exist_ok=True)

@torch.no_grad()
def process(i,model):
    with np.load(files[i]) as d:
        labels=d['z_gain_5'].astype(np.int64)
        p=d['p'].astype(float).ravel()
        model.set_reference(Image.fromarray(d['support']),torch.from_numpy(d['supmask'].astype(np.float32)))
        model.set_target(Image.fromarray(d['query']))
        expected=d['gain_5']
    labels_gpu=torch.as_tensor(labels,device='cuda').long()
    v={}
    def trace(frame,event,result):
        if event!='return':return
        if frame.f_code.co_name=='predict_mask':
            for k in ('feat_tgt','feat_tgt_deb','feat_refs_deb','mask_s','ref_prototype','candidate_mask','sim_maps'):
                v[k]=frame.f_locals[k]
        if frame.f_code.co_name=='_seed_and_aggregate':
            for k in ('cross_sim','intra_sim','seed_id','orig_protos','combined'):
                v[k]=frame.f_locals[k]
    with patch('models.insid3.agglomerative_clustering',return_value=labels_gpu.flatten()):
        sys.setprofile(trace)
        try: pred=model.segment()
        finally: sys.setprofile(None)
    assert np.array_equal(np.packbits(pred.cpu().numpy()),expected),('baseline',i)
    fg=v['mask_s'].flatten().bool()
    val,ix=torch.topk(v['sim_maps'][0].reshape(4096,4096),5,dim=0)
    pp=((val.float()/.07).softmax(dim=0)*fg[ix].float()).sum(0)
    assert np.array_equal(pp.cpu().numpy(),p),('response',i)
    z=labels_gpu.flatten()
    k=labels.max().item()+1
    candidate=v['candidate_mask'].flatten()
    count=torch.bincount(z,minlength=k)
    coverage=torch.bincount(z[candidate],minlength=k).float()/count
    orig=v['feat_tgt'][0].flatten(1).T.float()
    deb=v['feat_tgt_deb'][0].flatten(1).T.float()
    sup=v['feat_refs_deb'][0,0].flatten(1).T.float()
    def unit(m):return F.normalize(m.mean(0),dim=0)
    def proto(x):return compute_cluster_prototypes(x,z,k).float()
    def avg(x):
        return torch.stack([x[z==j].mean() for j in range(k)])
    pos,neg=pp>.8,pp<.2
    seed=v.get('seed_id',-1)
    cross=v.get('cross_sim',torch.zeros(k,device='cuda')).float()
    intra=v.get('intra_sim',torch.zeros_like(cross)).float()
    base=v.get('combined',torch.zeros_like(cross))>.2
    # Extra statistics allow scoring all full alternatives and gated component tests without another backbone pass.
    cfg=dict(seed=seed,npos=int(pos.sum()),nneg=int(neg.sum()),spos=int(fg.sum()),z=labels.astype('int16'))
    data=dict(cross=cross,intra=intra,base=base,r=coverage,size=count,p=avg(pp))
    for prefix,x in [('raw',orig),('deb',deb)]:
        centers=proto(x)
        if pos.any() and neg.any():
            f,b=unit(x[pos]),unit(x[neg])
            self_fg,self_bg=centers@f,centers@b
            slope=(f*b).sum()
            data.update({prefix+'f':self_fg,prefix+'b':self_bg,prefix+'cos':slope})
            data[prefix+'pair']=centers@centers.T
            # Distribution of per-patch responses for episode-wise calibration.
            for j,sig in [('self',x@(f-b)),('cross',deb@v['ref_prototype'].float().flatten())]:
                data[prefix+j+'anchors']=torch.stack([sig[pos].mean(),sig[neg].mean()])
    if (~fg).any():
        sf,sb=unit(sup[fg]),unit(sup[~fg])
        data.update(sf=proto(deb)@sf,sb=proto(deb)@sb,scos=(sf*sb).sum())
    path=out/f'{i:04}.npz'
    with path.with_suffix('.tmp').open('wb') as h:
        np.savez(h,**cfg,**{k:v.cpu().numpy() for k,v in data.items()})
    path.with_suffix('.tmp').replace(path)

if __name__=='__main__':
    start=time.monotonic()
    torch.set_num_threads(2)
    torch.manual_seed(0)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.hub.set_dir(str(root/'hub'))
    weight=root/'attribution_3bba82b_01/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth'
    h=hashlib.sha256()
    with weight.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
    assert h.hexdigest()=='8aa4cbddda325040fc78db2c272754af6ebe8ff2c55f6ec4f1964d8890f66035'
    enc=torch.hub.load(str(root/'dinov3'),'dinov3_vitl16',source='local',weights=str(weight))
    model=INSID3(enc,resize_to_orig_size=False,mask_refiner='bilinear').cuda().eval()
    assert model.tau==.6 and model.merge_threshold==.2
    for i in range(2500):
        if (out/f'{i:04}.npz').exists():continue
        process(i,model)
        if i in (0,4,9) or (i+1)%50==0:print('verified',i+1,round(time.monotonic()-start,1),'s',flush=True)
    print('complete',len(list(out.glob('*.npz'))),torch.cuda.max_memory_allocated())
