"""Keep all selected partitions on the server, export only the six example inputs."""
from pathlib import Path
import csv, json, time
import numpy as np
import torch
import torch.nn.functional as F
from cuts import NAMES
from collect import old,here,pairs

def main():
    torch.set_num_threads(1)
    r=here/'results'
    best=json.loads((r/'audit.json').read_text())['best']
    groups=list(dict.fromkeys(best.values()))
    chosen=[NAMES.index(g) for g in groups]
    with (r/'examples.csv').open(encoding='utf-8-sig') as f:
        examples={int(row['index']) for row in csv.DictReader(f)}
    snap=here/'snap'
    snap.mkdir(exist_ok=True)
    sample={}
    start=time.time()
    with np.load(here/'counts2500.zip') as source:X=source['X']
    for i,pair in enumerate(pairs):
        with np.load(here/'rows'/f'{i:04}.npz') as v:
            labels=v['z'][chosen].reshape(-1,64,64)
            grids=np.unpackbits(v['grid'][chosen],axis=1).reshape(-1,1,64,64)
            seeds=v['seed'][chosen]
            assert np.array_equal(v['X'],X[i])
        masks=F.interpolate(torch.from_numpy(grids).float(),size=(1024,1024),
                            mode='bilinear',align_corners=False)[:,0].numpy()>.5
        packed=np.packbits(masks.reshape(len(chosen),-1),axis=1)
        buf=dict(index=i,query_id=pair['query'],support_id=pair['support'],part=pair['part'],
                 groups=groups,seeds=seeds)
        for j,g in enumerate(groups):
            buf[g]=packed[j]
            buf['z_'+g]=labels[j]
        path=snap/f'{i:04}.npz'
        np.savez_compressed(path,**buf)
        with np.load(path) as b:
            for j,g in enumerate(groups):
                assert np.array_equal(labels[j],b['z_'+g]) and np.array_equal(packed[j],b[g])
        if i in examples:
            with np.load(old[i]) as h:
                for k in ('query','support','supmask','gt'):sample[str(i)+'_'+k]=h[k]
                gt=np.unpackbits(h['gt']).reshape(1024,1024).astype(bool)
                for j,g in enumerate(groups):
                    sample[str(i)+'_'+g]=packed[j]
                    m=masks[j]
                    assert np.array_equal([(m & gt).sum(),(m & ~gt).sum(),(~m & gt).sum()],X[i,chosen[j],2])
        if (i+1)%500==0:print('reopened',i+1,round(time.time()-start,2),flush=True)
    assert len(list(snap.glob('*.npz')))==2500
    np.savez_compressed(here/'examples.npz',**sample)
    (snap/'index.json').write_text(json.dumps(best,indent=2)+'\n')
    print('done',len(examples),groups)
if __name__=='__main__':main()
