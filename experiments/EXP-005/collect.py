"""Read the server rows once. Independently check every C count and the three archived masks."""
from collections import defaultdict
from pathlib import Path
import hashlib,json,time
import numpy as np
import torch
import torch.nn.functional as F
from cuts import NAMES, ADAPT, DEB
here=Path(__file__).resolve().parent
root=here.parent
old={int(f.stem):f for f in (root/'exp003_tree_01').glob('*/snap/*.npz')}
manifest=(root/'insid3_run01/full/manifest.jsonl').read_bytes().replace(b'\r\n',b'\n')
assert hashlib.sha256(manifest).hexdigest()=='a2e8b06d999bf007ce2660d77cd36f528a278c7676a2e3b38bd693ffb7908456'
pairs=[json.loads(l) for l in manifest.splitlines()]
assert len(pairs)==len(old)==2500
keys=['X','K','added','seed','depth','direct']
def check(i,f):
    with np.load(f) as z:
        assert z['index']==i and pairs[i]['index']==i
        values={key:z[key] for key in keys}
        labels=z['z']
        assert labels.shape==(40,4096)
        grid=np.unpackbits(z['grid'],axis=1).reshape(-1,1,64,64)
        assert (labels.max(1)+1==values['K']).all() and (labels.min(1)==0).all()
        assert np.array_equal(np.isfinite(values['depth']),z['splits']>=0)
        assert ((values['seed']>=-1)&(values['seed']<values['K'])).all()
    with np.load(old[i]) as h:
        gt=torch.as_tensor(np.unpackbits(h['gt']).reshape(1024,1024),device='cuda').bool()
        binary=F.interpolate(torch.as_tensor(grid,device='cuda').float(),size=(1024,1024),
                             mode='bilinear',align_corners=False)[:,0]>.5
        # Independent TP/FP/FN reductions from masks, including empty outputs.
        count=torch.stack([v.sum((1,2),dtype=torch.int32) for v in
                           (binary & gt,binary & ~gt,~binary & gt)],1).cpu().numpy()
        assert np.array_equal(count,values['X'][:,2]),i
        for a,b in [('tau60','base'),('tau70','tau70'),('gain_5_cap70','gain_5')]:
            j=NAMES.index(a)
            assert np.array_equal(np.packbits(binary[j].cpu().numpy()),h[b])
            assert np.array_equal(labels[j],h['z_'+b].ravel())
    return values

def main():
    torch.set_num_threads(1)
    start=time.time()
    data={}
    while len(data)<2500:
        ready=[f for f in sorted((here/'rows').glob('*.npz')) if int(f.stem) not in data]
        if not ready:time.sleep(10)
        for f in ready:
            i=int(f.stem)
            data[i]=check(i,f)
            if len(data)%100==0 or len(data)==1:
                print('independent checks',len(data),round(time.time()-start,2),flush=True)
    arrays={k:np.stack([data[i][k] for i in range(2500)]) for k in keys}
    arrays.update({k:np.array([p[k] for p in pairs]) for k in ('part','query','support','index')})
    arrays.update(groups=NAMES,adaptive=ADAPT+DEB[-2:])
    assert len(list((here/'features').glob('*.pt')))==2500
    dest=here/'counts2500.zip'
    with dest.open('wb') as f:np.savez_compressed(f,**arrays)
    print(hashlib.sha256(dest.read_bytes()).hexdigest(),dest.stat().st_size,'done')
if __name__=='__main__':main()
