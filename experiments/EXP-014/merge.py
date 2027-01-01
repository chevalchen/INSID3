from run14 import *

def merge(phase):
    names=tags if phase==1 else json.loads(Path('short.json').read_text())
    score=[]
    for f,n in enumerate(N):
        r=dict(np.load(old/f'fold{f}p{phase}.npz'))
        ref=r['X'][:,r['names'].tolist().index('fixedCM9')]
        rows={}
        for idx in range(sum(N[:f]),sum(N[:f])+n):
            with np.load(f'p{phase}/{idx}.npz') as item:
                assert idx==item['idx']
                for k in item.files:
                    if k!='u':rows.setdefault(k,[]).append(item[k])
        z={k:np.stack(a) for k,a in rows.items()}
        assert all(np.isfinite(a).all() for a in z.values())
        x=z['X']
        assert np.array_equal(x[...,0]+x[...,2],np.broadcast_to((ref[...,0]+ref[...,2])[:,None],x.shape[:-1]))
        if phase==1:
            assert np.array_equal(z['area'],r['area'])
            assert np.array_equal(x[:,0],ref)
            assert np.allclose(z['D'][:,0,0],r['D'][:,r['fields'].tolist().index('fixedCM9'),0],atol=1e-5)
        else:
            assert np.array_equal(x[:,:,0],np.load(f'fold{f}p1.npz')['X'][:,[tags.index(k) for k in names]])
            x=x[:,:,1]
        print('baseline max abs',f,abs(z['X'][:,0]-ref).max())
        np.savez(f'fold{f}p{phase}.npz',**z,names=names)
        score.append(np.mean([iou(x[r['part']==k].sum(0)) for k in np.unique(r['part'])],0))
    avg=np.mean(score,0)
    print('phase',phase,dict(zip(names,avg.tolist())))
    if phase==1:
        top=tags[1+avg[1:5].argmax()]
        Path('short.json').write_text(json.dumps(list(dict.fromkeys(locked+[top])))+'\n')
if __name__=='__main__':merge(int(sys.argv[1]))
