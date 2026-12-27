"""Run EXP-003. Uses the unmodified EXP-002 run.py for replay, aggregation and oracle."""
import argparse, csv, sys, time, json, hashlib, random
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import AgglomerativeClustering
from sklearn.cluster._agglomerative import _hc_cut
import run as stage1


from cuts import plan, BUDGETS, METHODS

def prepare(i,dist,l,signals):
    tree=AgglomerativeClustering(n_clusters=None,metric='precomputed',linkage='average',
                                 distance_threshold=1-.6).fit(dist)
    plans,nodes=plan(i,tree,l,signals)
    for name,z,ids in plans:
        if name in ('base','tau70') or name.startswith('tree_'):
            assert np.array_equal(z,_hc_cut(tree.n_clusters_+len(ids),tree.children_,len(l)))
    return plans,nodes

def capture(i,pair,ds,cache,hashes,model,executor):
    path=cache/f'{i:04}.npz'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==hashes[path.name]
    with np.load(path) as old:
        batch,base,v=stage1.replay(model,ds,pair,old)
        l=old['labels'].astype(np.int64).ravel()
        cm=v['candidate_mask'].cpu().numpy().ravel().astype(bool)
        assert np.array_equal(np.unique(l[cm]),old['candidates'])
        seed=int(old['seed']) if cm.any() else -1
        gt=old['gt']
    x=v['feat_tgt'][0].flatten(1).T
    dist=(1.-(x@x.T).clamp(-1,1)).cpu().numpy()
    # Ties in NN follow torch.argmax used by INSID3. Soft vote uses the top 5.
    s=v['sim_maps'][0].reshape(4096,4096)
    fg=v['mask_s'].flatten().bool()
    singleton=fg[s.argmax(dim=0)].float()
    val,idx=torch.topk(s,k=5,dim=0)
    p=((val.float()/0.07).softmax(dim=0)*fg[idx].float()).sum(0).cpu().numpy().astype(float)
    assert np.isfinite(p).all()
    signals=np.stack([p,singleton.cpu().numpy(),cm,np.random.default_rng(40000+i).permutation(p)])
    work=executor.submit(prepare,i,dist,l,signals)
    keep={k:v[k] for k in ('candidate_mask','feat_tgt_deb_flat','ref_prototype','feat_tgt','feat_tgt_deb') if k in v}
    return i,pair,batch,gt,base,keep,l,cm,seed,p,work

def evaluate(state,ref,model):
    i,pair,batch,gt,base,v,l,cm,seed,p,work=state
    mask=batch['tgt_mask']
    planned,nodes=work.result()
    pool=nodes
    outputs={}
    for name,z,ids in planned:
        key=z.tobytes()
        if key in outputs:
            continue
        if cm.any():
            pred,sid=stage1.aggregate(model,v,z)
        else:
            pred,sid=base,-1
        if name=='base':
            assert sid==seed and torch.equal(pred,base)
        outputs[key]=(pred,sid)
    y=F.interpolate(mask[None,None],size=(1024,1024),mode='nearest')[0,0].bool().cuda()
    assert np.array_equal(np.packbits(y.cpu().numpy()),gt)
    pos=y.cpu().numpy().reshape(64,16,64,16).sum((1,3)).ravel()
    n=int(pos.sum())
    counts={}
    rows=[]
    for name,z,ids in planned:
        key=z.tobytes()
        if key not in counts:
            pred,sid=outputs[key]
            tp=int((pred&y).sum())
            A=stage1.oracle(z,pos)
            B=stage1.oracle(z,pos,np.unique(z[cm]))
            C=(tp,int(pred.sum())-tp,n-tp)
            counts[key]=(sid,int(not torch.equal(pred,base)),A,B,C)
        sid,changed,A,B,C=counts[key]
        r=dict(index=i,part=pair['part'],query=pair['query'],support=pair['support'],group=name,
               options=len(pool),n_clusters=int(z.max())+1,added=int(z.max()-l.max()),
               parents='|'.join(map(str,ids)),orig_seed=seed,seed=sid,mask_changed=changed)
        if name=='base':
            a0=stage1.iou(A)
        assert stage1.iou(A)+1e-10>=a0
        for stage,t in zip('ABC',(A,B,C)):
            for k,val in zip(('tp','fp','fn'),t):
                r[stage+'_'+k]=val
                if name=='base':
                    assert val==int(ref[stage+'_'+k]),(i,stage,k,val)
        rows.append(r)
    # Record the exact reference/query and masks before selecting display examples.
    snap=dict(query=np.asarray(batch['tgt_img']),support=np.asarray(batch['ref_imgs'][0]),
              supmask=batch['ref_masks'][0].numpy().astype(bool),gt=gt,p=p.astype('float32').reshape(64,64))
    for name,z,ids in planned:
        if name in ('base','tree_5','gain_5','dp_5','tau70','gain_10','gain_3'):
            snap[name]=np.packbits(outputs[z.tobytes()][0].cpu().numpy())
            snap['z_'+name]=z.astype(np.int16).reshape(64,64)
    np.savez_compressed(snapdir/f'{i:04}.npz',**snap)
    return rows,nodes

@torch.no_grad()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('output',type=Path)
    ap.add_argument('rank',type=int)
    ap.add_argument('--shards',type=int,default=2)
    ap.add_argument('--start',type=int,default=0)
    ap.add_argument('--stop',type=int,default=2500)
    ap.add_argument('--datasets',type=Path,default=Path(__file__).resolve().parent.parent/'datasets')
    ap.add_argument('--base',type=Path,default=Path(__file__).resolve().parent.parent)
    args=ap.parse_args()
    root=args.base
    repo=root/'area_e08b4be_01'
    sys.path.insert(0,str(repo))
    from datasets.pascal_part import DatasetPASCALPart
    from models.insid3 import INSID3
    from utils.clustering import compute_cluster_prototypes
    from utils.refinement import upsample_mask
    stage1.compute_cluster_prototypes=compute_cluster_prototypes
    stage1.upsample_mask=upsample_mask
    ref=repo/'diagnostics/results'
    cache=root/'insid3_run01/full'
    manifest=(ref/'manifest.jsonl').read_text()
    assert manifest==(cache/'manifest.jsonl').read_text()
    pairs=[json.loads(s) for s in manifest.splitlines()]
    previous=list(csv.DictReader((ref/'paired.csv').open()))
    hashes=dict(line.split()[::-1] for line in (ref/'arrays.sha256').read_text().splitlines())
    weight=root/'attribution_3bba82b_01/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth'
    digest=hashlib.sha256()
    with weight.open('rb') as f:
        for data in iter(lambda:f.read(2**20),b''):
            digest.update(data)
    assert digest.hexdigest()=='8aa4cbddda325040fc78db2c272754af6ebe8ff2c55f6ec4f1964d8890f66035'
    torch.set_num_threads(2)
    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    ds=DatasetPASCALPart(str(args.datasets),0,1)
    assert len(pairs)==len(previous)==len(ds)==2500 and 0<=args.rank<args.shards
    torch.hub.set_dir(str(root/'hub'))
    enc=torch.hub.load(str(root/'dinov3'),'dinov3_vitl16',source='local',weights=str(weight))
    model=INSID3(enc,resize_to_orig_size=False,mask_refiner='bilinear').cuda().eval()
    assert model.tau==.6 and model.merge_threshold==.2
    args.output.mkdir(exist_ok=False)
    global snapdir
    snapdir=args.output/'snap'
    snapdir.mkdir()
    pending=deque()
    start=time.monotonic()
    writers={}
    done=0
    with ThreadPoolExecutor(max_workers=4) as executor, (args.output/'episodes.csv').open('x',newline='') as f, (args.output/'candidates.csv').open('x',newline='') as g:
        def finish():
            nonlocal done
            state=pending.popleft()
            rows,cands=evaluate(state,previous[state[0]],model)
            assert len(rows)==2+len(BUDGETS)*len(METHODS)
            for file,records in [(f,rows),(g,cands)]:
                if records and file not in writers:
                    writers[file]=csv.DictWriter(file,records[0].keys(),lineterminator=chr(10))
                    writers[file].writeheader()
                if records:
                    writers[file].writerows(records)
                file.flush()
            done+=1
            if done in [1,8,16] or done%25==0:
                print('verified',done,state[0],round(time.monotonic()-start,2),'s',flush=True)
        for i,pair in enumerate(pairs):
            assert pair['index']==int(previous[i]['index'])==i and pair['part']==previous[i]['part']
            if i>=args.stop:
                break
            if i<args.start or i%args.shards!=args.rank:
                ds[i]  # advance the original sampler, no encoder call
                continue
            pending.append(capture(i,pair,ds,cache,hashes,model,executor))
            if len(pending)>=3:
                finish()
        while pending:
            finish()
    print('complete',done,round(time.monotonic()-start,2),'s peak',torch.cuda.max_memory_allocated())


if __name__=='__main__':
    main()
