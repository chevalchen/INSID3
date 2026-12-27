"""One frozen forward per manifest row, one tree per feature space."""
import sys,os,time,hashlib,json,random
from pathlib import Path
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from sklearn.cluster import AgglomerativeClustering

here=Path(__file__).resolve().parent
root=here.parent
repo=root/'area_e08b4be_01'
sys.path.insert(0,str(here.parent/'EXP-002'))
import run as previous
assert hasattr(previous,'replay')
sys.path.insert(0,str(repo))
from datasets.pascal_part import DatasetPASCALPart
from models.insid3 import INSID3
cache=root/'insid3_run01/full'
ref=repo/'diagnostics/results'
old={int(f.stem):f for f in (root/'exp003_tree_01').glob('*/snap/*.npz')}
out=here/'features'
out.mkdir(exist_ok=True)

def build(x):
    if os.getenv('CONDENSED')=='1':
        from scipy.spatial.distance import squareform
        from scipy.cluster.hierarchy import linkage
        from sklearn.cluster._agglomerative import _hc_cut
        # Same strict upper triangle, order and scipy kernel as sklearn.
        z=linkage(squareform(x,checks=False),method='average')
        ch=z[:,:2].astype(np.int64)
        labels=_hc_cut(1+int((z[:,2]>=.4).sum()),ch,len(x))
        return ch.astype(np.int32),z[:,2].copy(),labels.astype(np.int64)
    ac=AgglomerativeClustering(n_clusters=None,metric='precomputed',linkage='average',
                               distance_threshold=1.-.6).fit(x)
    return ac.children_.astype(np.int32),ac.distances_,ac.labels_.astype(np.int64)

def finish(state):
    path,data,raw,deb,l=state
    data['raw_tree']=raw.result()
    data['deb_tree']=deb.result()
    assert np.array_equal(data['raw_tree'][2],l)
    temp=path.with_suffix('.tmp')
    torch.save(data,temp)
    temp.replace(path)

@torch.no_grad()
def main():
    start=time.time()
    manifest=(ref/'manifest.jsonl').read_bytes().replace(b'\r\n',b'\n')
    assert manifest==(cache/'manifest.jsonl').read_bytes().replace(b'\r\n',b'\n')
    pairs=[json.loads(l) for l in manifest.splitlines()]
    hashes={r.split()[1]:r.split()[0] for r in (ref/'arrays.sha256').read_text().splitlines()}
    weight=root/'attribution_3bba82b_01/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth'
    h=hashlib.sha256()
    with weight.open('rb') as f:
        for t in iter(lambda:f.read(1048576),b''):h.update(t)
    assert h.hexdigest()=='8aa4cbddda325040fc78db2c272754af6ebe8ff2c55f6ec4f1964d8890f66035'
    torch.set_num_threads(2)
    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    ds=DatasetPASCALPart(os.environ.get('PART_DATA',str(root/'datasets')),0,1)
    assert len(pairs)==len(old)==len(ds)==2500
    torch.hub.set_dir(str(root/'hub'))
    enc=torch.hub.load(str(root/'dinov3'),'dinov3_vitl16',source='local',weights=str(weight))
    model=INSID3(enc,resize_to_orig_size=False,mask_refiner='bilinear').cuda().eval()
    assert model.tau==.6 and model.merge_threshold==.2
    print('manifest',hashlib.sha256(manifest).hexdigest(),'ready',time.time()-start,flush=True)
    pending=deque()
    lo,hi=map(int,sys.argv[1:3] if len(sys.argv)>1 else (0,2500))
    assert 0<=lo<hi<=2500
    with ThreadPoolExecutor(max_workers=int(os.getenv('THREADS','8'))) as pool:
        for i,pair in enumerate(pairs):
            if i>=hi:break
            assert pair['index']==i and pair['seed']==0
            path=out/f'{i:04}.pt'
            if i<lo or path.exists():
                ds[i]
                continue
            f=cache/f'{i:04}.npz'
            assert hashlib.sha256(f.read_bytes()).hexdigest()==hashes[f.name]
            with np.load(f) as hist:
                batch,base,v=previous.replay(model,ds,pair,hist)
                l=hist['labels'].astype(np.int64).ravel()
                cm=v['candidate_mask'].cpu().numpy().ravel()
                assert np.array_equal(np.unique(l[cm]),hist['candidates'])
            raw,deb=v['feat_tgt'],v['feat_tgt_deb']
            def submit(t):
                x=t[0].flatten(1).T
                return pool.submit(build,(1.-(x@x.T).clamp(-1,1)).cpu().numpy())
            a=submit(raw)
            b=submit(deb)
            val,idx=torch.topk(v['sim_maps'][0].reshape(4096,4096),5,dim=0)
            p=((val.float()/.07).softmax(0)*v['mask_s'].flatten().bool()[idx].float()).sum(0).cpu().numpy()
            with np.load(old[i]) as prev:
                assert np.array_equal(p,prev['p'].ravel()) and np.array_equal(np.packbits(base.cpu().numpy()),prev['base'])
                assert np.array_equal(prev['query'],np.asarray(batch['tgt_img']))
                assert np.array_equal(prev['support'],np.asarray(batch['ref_imgs'][0]))
                assert np.array_equal(prev['supmask'],batch['ref_masks'][0].numpy().astype(bool))
            data=dict(index=i,p=p,cm=cm,raw=raw.cpu().clone(),deb=deb.cpu().clone(),
                      ref=v['ref_prototype'].cpu().clone(),pair=pair)
            pending.append((path,data,a,b,l))
            if len(pending)>=8:finish(pending.popleft())
            if i-lo in (0,9,24) or (i+1)%50==0:
                print('verified',i+1,round(time.time()-start,2),raw.dtype,deb.dtype,flush=True)
        while pending:finish(pending.popleft())
    print('done',len(list(out.glob('*.pt'))),time.time()-start)
if __name__=='__main__':main()
