"""Small independent tests. No feature forward or evaluation mask required."""
import os
import numpy as np
from cuts import dp

def exhaustive():
    rng=np.random.default_rng(5)
    # Two roots, one deep arm. A low immediate gain can unlock a high gain.
    kids={11:(9,10),9:(6,7),10:(8,5),8:(3,4),7:(1,2),13:(12,0),12:(14,15)}
    nodes=sorted(kids,reverse=True)
    for _ in range(25):
        gain={t:float(rng.random()) for t in kids}
        best=dp([11,13],kids,gain,len(kids))
        expected={}
        for bits in range(1<<len(kids)):
            chosen={t for i,t in enumerate(nodes) if (bits>>i)&1}
            if any(c in chosen and t not in chosen for t in kids for c in kids[t]):continue
            expected[len(chosen)]=max(expected.get(len(chosen),0.),sum(gain[t] for t in chosen))
        for n,target in expected.items():
            value,order=best[n]
            assert abs(target-value)<1e-12
            front={11,13}
            for t in order:
                front.remove(t)
                front.update(kids[t])
    print('DP exhaustive optima and legal orders:',len(expected)*25)

def backend():
    from prepare import build,out
    import torch
    torch.backends.cuda.matmul.allow_tf32=True
    torch.set_num_threads(1)
    # Reconstruct tree inputs directly from cached normalized feature tensors.
    for i in [0,700,1300,1900]:
        state=torch.load(out/f'{i:04}.pt',map_location='cpu',weights_only=False)
        for name in ('raw','deb'):
            x=state[name].cuda()[0].flatten(1).T
            assert float((x.norm(dim=1)-1).abs().max())<1e-4
            mat=(1-(x@x.T).clamp(-1,1)).cpu().numpy()
            os.environ['CONDENSED']='1' if i==0 else '0'
            result=build(mat)
            for a,b in zip(result,state[name+'_tree']):assert np.array_equal(a,b),(i,name)
            print('exact linkage',i,name,flush=True)
if __name__=='__main__':
    import sys
    exhaustive()
    if '--backend' in sys.argv:backend()
