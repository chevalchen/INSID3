from pathlib import Path
import numpy as np
import sys,json
root=Path.cwd().parent
ten=root/'exp010_graph_01'
eleven=root/'exp011_cycle_01'
N=[2500,959,2500,2500]
def iou(x):return 100*x[...,0]/x[...,:3].sum(-1).clip(1)
def read(f,p):return dict(np.load(f'fold{f}p{p}.npz'))
def collect(p):
    avg=[];prev=None
    for f,n in enumerate(N):
        old=dict(np.load(ten/f'counts_fold{f}.zip'))
        ref=dict(np.load(eleven/f'fold{f}p1.npz'))
        meta={k:old[k] for k in ['part','query','support','area','index']}
        for k in meta:assert np.array_equal(meta[k],ref[k])
        gt=old['counts'][:,0,0]+old['counts'][:,0,2]
        rows=[];names=None
        for i in range(n):
            with np.load(f'p{p}_{f}/{i:04}.npz') as z:
                if names is None:
                    names=z['names'].tolist()
                    if p==1:meta['labels']=z['labels']
                assert i==z['index']==meta['index'][i] and z['area']==meta['area'][i]
                assert z['names'].tolist()==names
                if p==1:assert np.array_equal(meta['labels'],z['labels'])
                rows.append([z[k] for k in (['X','total','D','A'] if p==1 else ['X','total','changes'])])
        assert len(set(names))==len(names)
        if prev is not None:assert prev==names
        prev=names
        X,total,*other=map(np.stack,zip(*rows))
        if p==1:meta.update(D=other[0],A=other[1])
        else:
            meta.update(changes=other[0])
            prior=read(f,1)
            assert np.array_equal(total,prior['total'])
            orig=prior['X'][:,[prior['names'].tolist().index(k) for k in names]]
            meta['repeat']=abs(orig-X[:,:,0]).max(2)
        y=X if p==1 else X[:,:,1]
        assert (X>=0).all() and (X[...,:3].sum(-1)<=1024**2).all()
        assert ((X[...,0]+X[...,2]).reshape(n,-1)==gt[:,None]).all()
        assert (X[...,3]<=X[...,1]).all() and (X[...,3].reshape(n,-1)<=total[:,None]).all()
        np.savez(f'fold{f}p{p}.npz',**meta,X=X,names=names,total=total)
        avg.append(np.mean([iou(y[meta['part']==k].sum(0)) for k in np.unique(meta['part'])],0))
    scores=np.mean(avg,0)
    order=[names[i] for i in np.argsort(-scores,kind='stable')]
    print('phase',p,[(k,round(scores[names.index(k)].item(),4)) for k in order[:15]])
    if p==1:
        # Full-fold selection; keep identical no-ring twins.
        ring=[k for k in order if k.startswith('ring-')]
        win=ring[0]
        keep=ring[:3]+[next(k for k in ring if '-'+method+'-' in k and k.endswith('-'+mode)) for method in ['rw','kde'] for mode in ['pure','blend']]
        keep+=[next(k for k in ring if k.startswith('ring-1-'))]
        tags=['x_kde','x_wtc','x_split']+list(dict.fromkeys(t for k in keep for t in [k,k.replace('ring-','bg-')]))
        Path('short.json').write_text(json.dumps(tags,indent=2)+'\n')
        print(tags)
    else:
        win=next(k for k in order if k.startswith('ring-'))
        Path('winner.txt').write_text(win+'\n')
    print('locked',win)
if __name__=='__main__':collect(int(sys.argv[1]))
