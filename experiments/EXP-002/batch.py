"""EXP-002 stage 2: paired budgets, equal-count tree cuts and abstention."""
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


def prepare(dist,feat,l,cm,margin):
    tree=AgglomerativeClustering(n_clusters=None,metric='precomputed',linkage='average',
                                 distance_threshold=1-.6).fit(dist)
    assert np.array_equal(tree.labels_,l), 'base tree mismatch'
    k=tree.n_clusters_
    n7=int(np.count_nonzero(tree.distances_ >= 1-.7))+1
    def at(n):
        return _hc_cut(n,tree.children_,len(l)).astype(np.int64)
    pool=stage1.proposals(l,cm,feat,margin) if cm.any() and margin is not None else {}
    trees={0:l}
    for b in range(1,min(5,len(pool))+1):
        trees[b]=at(k+b)
        # Every leaf of the finer tree must belong to precisely one original cluster.
        assert len(np.unique(trees[b]*k+l))==k+b
    return pool,trees,at(n7)


def plans(i,l,pool,trees,tau7,margin):
    order={}
    order['cut']=sorted(pool,key=lambda c:(pool[c]['cut'],c))
    order['sem']=sorted(pool,key=lambda c:(-pool[c]['flip'],-pool[c]['gap'],c))
    order['cov']=sorted(pool,key=lambda c:(-pool[c]['coverage'],c))
    rng=np.random.default_rng(20000+i)
    remaining=sorted(pool)
    order['rnd']=[]
    while remaining:
        order['rnd'].append(remaining.pop(int(rng.integers(len(remaining)))))
    if pool:
        assert [order[x][0] for x in ['rnd','cut','sem','cov']]==stage1.choose(pool,i)
    k=int(l.max())+1
    def divide(ids):
        z=l.copy()
        for offset,c in enumerate(ids):
            z[pool[c]['move']]=k+offset
        return z
    yield 'base',l,[]
    yield 'tau70',tau7,[]
    # Both gates operate without inspecting query labels. Compare with the same count per image.
    flip=[c for c in order['sem'] if pool[c]['flip']][:5]
    agree=[c for c in flip if pool[c]['coverage']>=.5]
    for name,limit in [('1',1),('2',2),('3',3),('5',5),('flip',len(flip)),('agree',len(agree))]:
        budget=min(limit,len(pool))
        yield 'tree_'+name,trees[budget],[]
        for key,seq in order.items():
            ids=seq[:budget]
            if name=='agree' and key=='sem':
                ids=agree
            yield key+'_'+name,divide(ids),ids
    # Split the single semantically chosen parent by raw margin sign, no graph.
    z=l.copy()
    ids=[]
    if pool:
        c=order['sem'][0]
        b=np.flatnonzero(l==c)
        positive=margin[b]>0
        if min(positive.sum(),(~positive).sum())>=2:
            z[b[positive!=positive[0]]]=k
            ids=[c]
    yield 'sign_1',z,ids
    yield 'paired_cut_1',divide(ids),ids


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
    margin=np.zeros(len(l),float)
    if cm.any():
        s=v['sim_maps'][0].reshape(4096,4096)
        fg=v['mask_s'].flatten().bool()
        assert fg.any()
        if fg.all():
            print('full_support_no_negative',i,pair['support'],pair['part'],flush=True)
            margin=None  # shared eligibility: no margin available for this episode
        else:
            margin=(s[fg].amax(0).float()-s[~fg].amax(0).float()).cpu().numpy().astype(float)
    work=executor.submit(prepare,dist,x.contiguous().float().cpu().numpy(),l,cm,margin)
    keep={k:v[k] for k in ('candidate_mask','feat_tgt_deb_flat','ref_prototype','feat_tgt','feat_tgt_deb') if k in v}
    return i,pair,batch['tgt_mask'],gt,base,keep,l,cm,seed,margin,work


def evaluate(state,ref,model):
    i,pair,mask,gt,base,v,l,cm,seed,margin,work=state
    pool,trees,tau7=work.result()
    planned=list(plans(i,l,pool,trees,tau7,margin))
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
    cand=[]
    for c,p in pool.items():
        gain=100*(stage1.iou(stage1.oracle(stage1.split(l,p),pos))-a0)
        cand.append(dict(index=i,parent=c,seed=int(c==seed),**{k:w for k,w in p.items() if k!='move'},gain_A_pp=gain))
    return rows,cand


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
    pending=deque()
    start=time.monotonic()
    writers={}
    done=0
    with ThreadPoolExecutor(max_workers=4) as executor, (args.output/'episodes.csv').open('x',newline='') as f, (args.output/'candidates.csv').open('x',newline='') as g:
        def finish():
            nonlocal done
            state=pending.popleft()
            rows,cands=evaluate(state,previous[state[0]],model)
            assert len(rows)==34
            for file,records in [(f,rows),(g,cands)]:
                if records and file not in writers:
                    writers[file]=csv.DictWriter(file,records[0].keys(),lineterminator=chr(10))
                    writers[file].writeheader()
                if records:
                    writers[file].writerows(records)
                file.flush()
            done+=1
            if done in [1,8,32] or done%50==0:
                print('verified',done,state[0],round(time.monotonic()-start,2),'s',flush=True)
        for i,pair in enumerate(pairs):
            assert pair['index']==int(previous[i]['index'])==i and pair['part']==previous[i]['part']
            if i>=args.stop:
                break
            if i<args.start or i%args.shards!=args.rank:
                ds[i]  # advance the original sampler, no encoder call
                continue
            pending.append(capture(i,pair,ds,cache,hashes,model,executor))
            if len(pending)>=5:
                finish()
        while pending:
            finish()
    print('complete',done,round(time.monotonic()-start,2),'s peak',torch.cuda.max_memory_allocated())


if __name__=='__main__':
    main()
