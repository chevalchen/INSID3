"""EXP-002 stage 1. Run inside the EXP-001 environment, using the area replay snapshot."""
import argparse
import csv
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh, ArpackNoConvergence

GROUPS = ('E0', 'E1', 'E2', 'E3', 'E4', 'E5')


def cut(x):
    # Positive cosine affinity on the original normalized target embeddings.
    w = np.maximum(x @ x.T, 0).astype(np.float64)
    np.fill_diagonal(w, 0)
    d = w.sum(1)
    if d.min() <= 1e-10 or np.ptp(w[np.triu_indices(len(x), 1)]) < 1e-7:
        return None
    z = 1 / np.sqrt(d)
    h = (w * z[None, :]) * z[:, None]
    if len(x) <= 128:
        ev, v = eigh(h, subset_by_index=(len(x)-3, len(x)-1))
    else:
        try:
            ev, v = eigsh(h, k=3, which='LA', tol=1e-7, v0=np.random.default_rng(0).normal(size=len(x)))
        except ArpackNoConvergence:
            return None
    if np.min(np.diff(ev)) < 1e-8:
        return None
    y = z * v[:, -2]
    side = y > y.mean()
    if min(side.sum(), (~side).sum()) < 2:
        return None
    if side[0]:
        side = ~side
    cost = w[side][:, ~side].sum() * (1 / d[side].sum() + 1 / d[~side].sum())
    return side, float(cost)


def proposals(labels, cand, feat, margin):
    options = {}
    for c in np.unique(labels[cand]):
        loc = np.flatnonzero(labels == c)
        if len(loc) < 8:
            continue
        result = cut(feat[loc])
        if result is None:
            continue
        side, cost = result
        a, b = loc[~side], loc[side]
        ma, mb = margin[a].mean(), margin[b].mean()
        ca, cb = cand[a].mean(), cand[b].mean()
        options[int(c)] = dict(n1=len(a), n2=len(b), cut=cost, mu1=ma, mu2=mb,
                               flip=int(ma*mb < 0), gap=abs(ma-mb), coverage=abs(ca-cb), move=b)
    return options


def choose(pool, i):
    if not pool:
        return [-1]*4
    return [int(np.random.default_rng(20000+i).choice(sorted(pool))),
            min(pool, key=lambda c: (pool[c]['cut'], c)),
            min(pool, key=lambda c: (-pool[c]['flip'], -pool[c]['gap'], c)),
            min(pool, key=lambda c: (-pool[c]['coverage'], c))]


def oracle(l, pos, ids=None):
    # On this fold each patch maps to 16x16 evaluation pixels (nearest).
    area = np.bincount(l)*256
    fg = np.bincount(l, weights=pos).astype(np.int64)
    ids = np.arange(len(area)) if ids is None else ids
    idx = ids[np.argsort(-fg[ids]/area[ids], kind='stable')]
    tp = np.r_[0, np.cumsum(fg[idx])]
    fp = np.r_[0, np.cumsum(area[idx]-fg[idx])]
    n = pos.sum()
    best = np.argmax(tp/(n+fp).clip(1))
    return int(tp[best]), int(fp[best]), int(n-tp[best])


def iou(t):
    return t[0]/max(1, sum(t))


def replay(model, ds, pair, old):
    v, meta = {}, {}
    def capture(frame, event, result):
        if event != 'return':
            return
        name = frame.f_code.co_name
        if name == 'sample_episode':
            a = frame.f_locals
            meta.update(query=str(a['query_img_id']), support=str(a['support_img_ids'][0]),
                        query_box=a['query_obj_box'], support_box=a['support_boxes'][0])
        if name == 'predict_mask':
            v.update(frame.f_locals)
    grid = torch.as_tensor(old['labels'], device='cuda', dtype=torch.long)
    with patch('models.insid3.agglomerative_clustering', return_value=grid.flatten()):
        sys.setprofile(capture)
        try:
            batch = ds[pair['index']]
            model.set_reference(batch['ref_imgs'][0], batch['ref_masks'][0])
            model.set_target(batch['tgt_img'])
            pred = model.segment()
        finally:
            sys.setprofile(None)
    assert len(meta)==4 and all(pair[k]==val for k,val in meta.items())
    assert np.array_equal(np.packbits(pred.cpu().numpy()), old['pre'])
    return batch, pred, v


def select(v, l, i):
    cm = v['candidate_mask'].flatten().cpu().numpy().astype(bool)
    x = v['feat_tgt'][0].flatten(1).T.contiguous()
    assert len(cm)==4096 and l.min()==0
    pool = {}
    if cm.any():
        s = v['sim_maps'][0].reshape(4096,4096)
        fg = v['mask_s'].flatten().bool()
        assert fg.any() and (~fg).any()
        margin = (s[fg].amax(0).float()-s[~fg].amax(0).float()).cpu().numpy().astype(float)
        pool = proposals(l, cm, x.float().cpu().numpy(), margin)
    return cm, x, pool, choose(pool, i)


def aggregate(model, v, labels):
    h,w = v['candidate_mask'].shape
    grid = torch.as_tensor(labels, device='cuda', dtype=torch.long).reshape(h,w)
    k = int(labels.max())+1
    p = compute_cluster_prototypes(v['feat_tgt_deb_flat'],grid.flatten(),k)
    scores = (v['ref_prototype'].T @ p[grid[v['candidate_mask']].unique()].T).flatten()
    seed = int(grid[v['candidate_mask']].unique()[scores.argmax()])
    raw = model._seed_and_aggregate(v['candidate_mask'],grid,p,k,v['ref_prototype'],
                                     v['feat_tgt'],v['feat_tgt_deb'],h,w)
    return upsample_mask(raw,1024,1024), seed


def split(l, p):
    a = l.copy()
    a[p['move']] = l.max()+1
    return a


def run_pair(model, ds, pair, old, ref):
    i = pair['index']
    batch, baseline, v = replay(model,ds,pair,old)
    l = old['labels'].astype(np.int64).ravel()
    cm,x,pool,ids = select(v,l,i)
    assert np.array_equal(np.unique(l[cm]), old['candidates'])
    k = int(l.max())+1
    seed = int(old['seed']) if cm.any() else -1
    predictions = {-1:(l,baseline,seed)}
    if cm.any():
        check, sid = aggregate(model,v,l)
        assert sid==seed and torch.equal(check,baseline)
    global_l = agglomerative_clustering(x,0.7).cpu().numpy()
    predictions[-2] = (global_l, *aggregate(model,v,global_l)) if cm.any() else (global_l,baseline,-1)
    for c in set(ids)-{-1}:
        new = split(l,pool[c])
        predictions[c] = new, *aggregate(model,v,new)
    # No query annotation is passed into the selector or the segmentation routines.
    y = F.interpolate(batch['tgt_mask'][None,None],size=(1024,1024),mode='nearest')[0,0].bool().cuda()
    assert np.array_equal(np.packbits(y.cpu().numpy()),old['gt'])
    pos = y.cpu().numpy().reshape(64,16,64,16).sum((1,3)).ravel()
    base_a = oracle(l,pos)
    rows, candidates = [], []
    for c,p in pool.items():
        a = oracle(split(l,p),pos)
        assert iou(a)+1e-10>=iou(base_a)
        candidates.append(dict(index=i, parent=c, seed=int(c==seed),
                               **{n:b for n,b in p.items() if n!='move'},
                               gain_A_pp=100*(iou(a)-iou(base_a))))
    for g,c in zip(GROUPS,[-1,-2]+ids):
        labels,pred,sid = predictions[c]
        tp = int((pred & y).sum())
        counts = dict(A=oracle(labels,pos),B=oracle(labels,pos,np.unique(labels[cm])),
                      C=(tp,int(pred.sum())-tp,int(pos.sum())-tp))
        r = dict(index=i,part=pair['part'],query=pair['query'],support=pair['support'],group=g,
                 options=len(pool),parent=c,n_clusters=int(labels.max())+1,orig_seed=seed,
                 seed=sid,seed_parent=c if sid==k and c>=0 else sid,
                 mask_changed=int(not torch.equal(pred,baseline)))
        for tag,vals in counts.items():
            for key,value in zip(('tp','fp','fn'),vals):
                r[tag+'_'+key]=value
                if g=='E0':
                    assert value==int(ref[tag+'_'+key]), (i,tag,key,value,ref[tag+'_'+key])
        rows.append(r)
    return rows,candidates


@torch.no_grad()
def main():
    global compute_cluster_prototypes, agglomerative_clustering, upsample_mask
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    p.add_argument('--datasets',type=Path,default=Path(__file__).resolve().parent.parent/'datasets')
    p.add_argument('--base',type=Path,default=Path(__file__).resolve().parent.parent)
    p.add_argument('--limit',type=int,default=155)
    args=p.parse_args()
    base=args.base
    repo=base/'area_e08b4be_01'
    sys.path.insert(0,str(repo))
    from datasets.pascal_part import DatasetPASCALPart
    from models.insid3 import INSID3
    from utils.clustering import compute_cluster_prototypes, agglomerative_clustering
    from utils.refinement import upsample_mask
    ref=repo/'diagnostics/results'
    cache=base/'insid3_run01/full'
    manifest=(ref/'manifest.jsonl').read_text()
    assert manifest==(cache/'manifest.jsonl').read_text()
    pairs=[json.loads(s) for s in manifest.splitlines()]
    prev=list(csv.DictReader((ref/'paired.csv').open()))
    hashes=dict(line.split()[::-1] for line in (ref/'arrays.sha256').read_text().splitlines())
    weight=base/'attribution_3bba82b_01/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth'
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
    assert 0<args.limit<=len(ds)==len(pairs)==len(prev)==2500
    torch.hub.set_dir(str(base/'hub'))
    enc=torch.hub.load(str(base/'dinov3'),'dinov3_vitl16',source='local',weights=str(weight))
    model=INSID3(enc,resize_to_orig_size=False,mask_refiner='bilinear').cuda().eval()
    assert model.merge_threshold==0.2 and model.tau==0.6
    args.output.mkdir(exist_ok=False)
    writers={}
    start=time.monotonic()
    with (args.output/'episodes.csv').open('x',newline='') as f, (args.output/'candidates.csv').open('x',newline='') as g:
        for i,pair in enumerate(pairs[:args.limit]):
            assert pair['index']==i==int(prev[i]['index']) and pair['part']==prev[i]['part']
            path=cache/f'{i:04}.npz'
            assert hashlib.sha256(path.read_bytes()).hexdigest()==hashes[path.name]
            with np.load(path) as old:
                rows,cands=run_pair(model,ds,pair,old,prev[i])
            for fp,records in ((f,rows),(g,cands)):
                if records and fp not in writers:
                    writers[fp]=csv.DictWriter(fp,records[0].keys(),lineterminator=chr(10))
                    writers[fp].writeheader()
                if records:
                    writers[fp].writerows(records)
                fp.flush()
            if i in (0,7) or (i+1)%31==0:
                print(i+1, 'verified', round(time.monotonic()-start,1),'seconds',flush=True)
    print('complete',args.limit,'peak bytes',torch.cuda.max_memory_allocated(),flush=True)


if __name__=='__main__':
    main()
