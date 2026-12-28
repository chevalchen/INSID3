"""Collect per-sample counts on the machine; never send GT or oracle values to prediction."""
from pathlib import Path
import sys,json
import numpy as np
N=[2500,959,2500,2500]
base=Path(__file__).resolve().parent.parent
hist=base/'exp010_graph_01'
def load(f,p):
    return dict(np.load(f'fold{f}p{p}.npz'))
def ciou(x):return 100*x[...,0]/x[...,:3].sum(-1).clip(1)
def collect(p):
    vals=[];last=None
    for f,n in enumerate(N):
        path=Path(f'fold{f}p{p}.npz')
        if not path.exists():
            with np.load(hist/f'counts_fold{f}.zip') as h:
                meta={k:h[k] for k in ['part','query','index','support','area']}
                old=h['counts'];tags=h['names'].tolist()
                gt=old[:,0,0]+old[:,0,2]
            data=[];fp=[];names=None
            assert np.array_equal(meta['index'],np.arange(n))
            for i in range(n):
                with np.load(f'p{p}_{f}/{i:04}.npz') as z:
                    assert i==z['index'] and z['area']==meta['area'][i]
                    if names is None:names=z['names'].tolist()
                    actual=z['names'].tolist()
                    assert sorted(names)==sorted(actual)
                    order=[actual.index(k) for k in names]
                    data.append([z[k][order] if k!='ref' else z[k] for k in ['X','tau','oracle','ref'] if k in z])
                    if 'fp64' in z:fp.append(z['fp64'])
            x,*rest=map(np.stack,zip(*data))
            assert (x>=0).all() and (x[:,:,0]+x[:,:,2]==gt[:,None]).all()
            assert (x[:,:,:3].sum(2)<=1024**2).all()
            assert len(names)==len(set(names))
            if p!=3:
                meta.update(tau=rest[0],oracle=rest[1])
                assert (x[:,:,3:].sum(2)<=4096).all()
                assert (ciou(x[:,:,3:])<=100*rest[1]+.0001).all()
            if p==1:
                ids=[tags.index(k+'_repro__'+stage) for k in ['wtc','frost'] for stage in ['pre','crf']]
                meta.update(ref=rest[2],historical=old[:,ids],fp64=fp)
                assert np.max(fp)<.0001
                assert (rest[2][:,:,0]+rest[2][:,:,2]==gt[:,None]).all()
            if p==3:assert (x[:,:,3]+x[:,:,5]==gt[:,None]).all()
            with path.with_suffix('.tmp').open('wb') as b:
                np.savez(b,names=names,X=x,**meta)
            path.with_suffix('.tmp').replace(path)
        r=load(f,p);names=r['names'].tolist()
        if last is not None:assert names==last
        last=names
        y=r['X'][:,:,3:] if p==3 else r['X'][:,:,:3]
        if p==2:
            ext=load(f,4)
            names+=ext['names'].tolist()
            last=names[:-len(ext['names'])]
            y=np.concatenate((y,ext['X'][:,:,:3]),axis=1)
        vals.append(np.mean([ciou(y[r['part']==k].sum(0)) for k in np.unique(r['part'])],0))
    scores=np.mean(vals,0)
    ordered=[names[i] for i in np.argsort(-scores,kind='stable')]
    print('phase',p,[(k,round(float(scores[names.index(k)]),4)) for k in ordered[:10]])
    if p==4:return
    if p==1:
        cyc=[k for k in ordered if k.split('__')[1] not in ['zero','glas','ratio_reg','ratio']]
        fields={}
        for k in cyc:fields.setdefault(k.split('__')[0],k)
        other=[v for k,v in fields.items() if k!='wtc']
        lock=dict(c=[fields['wtc'],*other[:2]],wtc=fields['wtc'],bidir=next(k for k in cyc if k.startswith('bidir')),best=cyc[0],all=fields)
        Path('lock.json').write_text(json.dumps(lock,indent=2)+'\n')
        print(lock)
    elif p==2:
        lock=json.loads(Path('lock.json').read_text())
        short=list(dict.fromkeys([lock['wtc'],lock['bidir'],lock['best']]))
        for k in ordered:
            if k.replace(':none:1:cont','') in short:continue
            short.append(k)
            if sum(':' in k for k in short)==5:break
        short+=['kde__glas','bidir_w05_5__glas']
        Path('short.json').write_text(json.dumps(short,indent=2)+'\n')
        print(short)
    else:
        Path('winner.txt').write_text(next(k for k in ordered if not k.endswith('__glas'))+'\n')
if __name__=='__main__':collect(int(sys.argv[1]))
