"""Replay the fixed EXP-001 sampler and score counterfactual seeds after prediction."""
import argparse,csv,json,random,sys,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
p=argparse.ArgumentParser()
p.add_argument('workspace',type=Path)
p.add_argument('output',type=Path)
a=p.parse_args()
base=a.workspace.resolve()
repo=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(repo))
from datasets.pascal_part import DatasetPASCALPart
from models.insid3 import INSID3
from utils.refinement import upsample_mask
ref=repo/'diagnostics/results'
truth=base/'insid3_run01/full'
manifest=[json.loads(s) for s in (ref/'manifest.jsonl').read_text().splitlines()]
assert (ref/'manifest.jsonl').read_bytes()==(truth/'manifest.jsonl').read_bytes()
paired=list(csv.DictReader((ref/'paired.csv').open()))
torch.set_num_threads(2)
torch.manual_seed(0);np.random.seed(0);random.seed(0)
torch.backends.cudnn.deterministic=True
torch.backends.cudnn.benchmark=False
torch.backends.cuda.matmul.allow_tf32=True
torch.backends.cudnn.allow_tf32=True
ds=DatasetPASCALPart('/data6/chensq/datasets',0,1)
torch.hub.set_dir(str(base/'hub'))
weight='/data6/chensq/INSID3/pretrain/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth'
enc=torch.hub.load(str(base/'dinov3'),'dinov3_vitl16',source='local',weights=weight)
model=INSID3(enc,resize_to_orig_size=False,mask_refiner='bilinear').cuda().eval()
def hook(frame,event,result):
    if event!='return':return
    v=frame.f_locals
    if frame.f_code.co_name=='sample_episode':
        assert m['query']==str(v['query_img_id']) and m['support']==str(v['support_img_ids'][0])
        assert m['query_box']==v['query_obj_box'] and m['support_box']==v['support_boxes'][0]
    if frame.f_code.co_name=='_seed_and_aggregate': captured.update(v)

def counts(mask,y):
    tp=int((mask&y).sum());fp=int(mask.sum())-tp
    return tp,fp,int(y.sum())-tp

def iou(c):return c[0]/max(1,sum(c))
assert len(ds)==len(manifest)==len(paired)==2500
a.output.mkdir(parents=True,exist_ok=True)
start=time.monotonic()
with (a.output/'episodes.csv').open('x') as out,torch.no_grad():
    for i,m in enumerate(manifest):
        captured={}
        sys.setprofile(hook)
        try:
            b=ds[i]
            model.set_reference(b['ref_imgs'][0],b['ref_masks'][0])
            model.set_target(b['tgt_img'])
            original=model.segment()
        finally:sys.setprofile(None)
        y=F.interpolate(b['tgt_mask'][None,None],size=original.shape,mode='nearest')[0,0].bool().cuda()
        with np.load(truth/f'{i:04}.npz') as old:
            assert np.array_equal(np.packbits(original.cpu().numpy()),old['pre'])
            assert np.array_equal(np.packbits(y.cpu().numpy()),old['gt'])
            orig=int(old['seed'])
            ids=old['candidates'].astype(int)
            if len(ids):
                v=captured
                assert np.array_equal(v['cluster_labels'].cpu().numpy(),old['labels'])
                assert np.array_equal(v['matched_ids'].cpu().numpy(),ids)
                scores=v['cross_sim_matched'].float().cpu().numpy()
                assert np.array_equal(scores,old['scores'])
                ids=ids[np.argsort(-scores,kind='stable')]
                assert ids[0]==orig==v['seed_id']
        c0=counts(original,y)
        assert c0==tuple(int(paired[i]['C_'+k]) for k in ('tp','fp','fn'))
        options=[]
        if len(ids):
            labels=v['cluster_labels']
            area=torch.zeros_like(v['area_weights'])
            area[v['matched_ids']]=v['n_pixels'].float()
            area/=v['all_areas']
            for sid in ids:
                s=int(sid)
                intra=torch.einsum('c,kc->k',v['orig_protos'][s],v['orig_protos'])
                weight=area.clone();weight[s]=1
                score=v['cross_sim']*intra
                score*=weight
                raw=score[labels]>model.merge_threshold
                mask=upsample_mask(raw,*original.shape)
                if s==orig:assert torch.equal(mask,original)
                options.append((s,counts(mask,y)))
        else:options=[(orig,c0)]
        best=max(options,key=lambda x:iou(x[1]))
        top=max(options[:3],key=lambda x:iou(x[1]))
        assert iou(best[1])>=iou(top[1])>=iou(c0)
        row=dict(index=i,part=m['part'],query=m['query'],support=m['support'],candidates=len(ids),original_seed=orig,best_seed=best[0],best_rank=options.index(best)+1 if len(ids) else 0,top3_seed=top[0])
        for name,c in [('original',c0),('top3',top[1]),('best',best[1])]:
            row[name]=iou(c)
            for k,val in zip(('tp','fp','fn'),c):row[name+'_'+k]=val
        if i==0:w=csv.DictWriter(out,row.keys());w.writeheader()
        w.writerow(row);out.flush()
        if i==7 or i%100==0:print(i+1,time.monotonic()-start,flush=True)
print('seconds',time.monotonic()-start,'peak bytes',torch.cuda.max_memory_allocated())
