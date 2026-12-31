from pathlib import Path
import numpy as np
import json,sys
root=Path.cwd().parent
ten=root/'exp010_graph_01';eleven=root/'exp011_cycle_01';twelve=root/'exp012_scope_01'
N=[2500,959,2500,2500]
def iou(x):return 100*x[...,0]/x[...,:3].sum(-1).clip(1)
def read(f,p):return dict(np.load(f'fold{f}p{p}.npz'))
def select(order):
    pool=[t for t in order if t.endswith(('_any','_core')) and int(t.split('_')[1])>=2]
    best=next(t for t in pool if t.startswith('C'))
    f,t,g=best.split('_')
    tags=['old','valley','valley_shift','fixed'+f,'fixedU'+f[1:]]
    tags.extend(f+'_'+str(i)+'_'+r for r in ['free',g] for i in range(5))
    tags.extend([f+'_'+t+'_'+r for r in ['pix','any','core']])
    tags.extend(['U'+f[1:]+'_'+t+'_'+r for r in ['free',g]])
    tags.append(next(k for k in pool if k.startswith('U')))
    tags.append(next(k for k in pool if k.startswith('C') and k[1]!=f[1]))
    # Additional diagnostic after seeing phase 1. Do not reselect the primary.
    tags.extend(['fixedCM9','fixedUM9'])
    Path('winner.txt').write_text(best+'\n')
    Path('short.json').write_text(json.dumps(list(dict.fromkeys(tags)),indent=2)+'\n')
    print('locked',best,Path('short.json').read_text().replace('\n',''))
def collect(p):
    avg=[];prev=None
    for f,n in enumerate(N):
        h=dict(np.load(twelve/f'fold{f}p2.npz'))
        meta={k:h[k] for k in ['part','query','support','area','index']}
        gt=h['X'][:,0,0,0]+h['X'][:,0,0,2]
        rows=[];names=None
        keys=['X','D','grid','prior','scale','parts'] if p==1 else ['X','hits']
        for i in range(n):
            with np.load(f'p{p}_{f}/{i:04}.npz') as z:
                if names is None:
                    names=z['names'].tolist()
                    if p==1:meta['fields']=z['fields']
                assert i==z['index']==meta['index'][i] and z['area']==meta['area'][i]
                assert z['names'].tolist()==names
                if p==1:assert np.array_equal(meta['fields'],z['fields'])
                rows.append([z[k] for k in keys])
        assert len(set(names))==len(names)
        if prev is not None:assert prev==names
        prev=names
        meta.update(dict(zip(keys,map(np.stack,zip(*rows)))))
        X=meta['X']
        assert all(np.isfinite(meta[k]).all() for k in keys)
        assert (X>=0).all() and (X.sum(-1)<=1024**2).all()
        assert ((X[...,0]+X[...,2]).reshape(n,-1)==gt[:,None]).all()
        if p==1:
            assert len(names)==171
            assert (meta['grid'].sum(-1)<=4096).all()
            assert ((meta['prior']>0)&(meta['prior']<1)).all()
            assert np.allclose(iou(meta['grid'][:,:len(meta['fields'])]),100*meta['D'][:,:,1],atol=1e-4)
            ref=h['X'][:,h['names'].tolist().index('bg-0-deb-kde-free'),0,:3]
            meta['repeat']=abs(ref-X[:,names.index('old')]).max(-1)
        else:
            z=read(f,1)
            assert (meta['hits']<=z['parts'][:,None]).all()
            meta['repeat']=abs(z['X'][:,[z['names'].tolist().index(k) for k in names]]-X[:,:,0]).max(2)
        y=X if p==1 else X[:,:,1]
        np.savez(f'fold{f}p{p}.npz',**meta,names=names)
        avg.append(np.mean([iou(y[meta['part']==k].sum(0)) for k in np.unique(meta['part'])],0))
    scores=np.mean(avg,0)
    order=[names[i] for i in np.argsort(-scores,kind='stable')]
    print('phase',p,[(k,round(scores[names.index(k)].item(),4)) for k in order[:24]])
    if p==1:select(order)
if __name__=='__main__':collect(int(sys.argv[1]))
