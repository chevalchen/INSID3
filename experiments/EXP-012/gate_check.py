"""Additional matched gate analysis only. No configurations enter CRF selection."""
from scope import *
from cycle import sample,downsample_mask
from run_exp012 import diag
import csv,json,numpy as np,hashlib
case=['x_wtc','x_kde','bg-0-deb-kde-free','ring-0-deb-kde-free','bg-0-deb-kde-pure','ring-0-deb-kde-pure','ring-0-deb-rw-pure']
@torch.no_grad()
def run(worker):
    model,_=init()
    assert hashlib.sha256(model.positional_basis.cpu().numpy().tobytes()).hexdigest()=='700e7dee5ec00b454deb5878a679e7524edff168ebdc4cf1c327e2bae0130b71'
    for f,n in enumerate(N):
        for i in range(worker,n,2):
            out=Path(f'gate{f}/{i:04}.npz');out.parent.mkdir(exist_ok=True)
            if out.exists():continue
            s,q,m,packed=sample(model,f,i)
            p=Scope(model,embed(model,s,q),m,q)
            u=torch.stack([p.scope(t)[0] for t in case])
            v=p.gate(1)
            g=downsample_mask(torch.tensor(np.unpackbits(packed).reshape(1,1,1024,1024),device='cuda'),64,64).flatten()
            a=diag(u,torch.ones_like(u,dtype=torch.bool),g)
            b=diag(u,v[None].expand_as(u),g)
            r=torch.cat([a,b],1).cpu().numpy()
            tmp=out.with_suffix('.tmp')
            with tmp.open('wb') as file:np.savez(file,stats=r,index=i,miss=int((g&~v).sum()),positive=int(g.sum()))
            tmp.replace(out)
            del p
            if i%500==worker:print(f,i,flush=True)
    print('GATE_DONE')
def collect():
    data=[];ids=[];stats=[];checks=[];rows=[]
    for f,n in enumerate(N):
        a=[];m=[]
        for i in range(n):
            with np.load(f'gate{f}/{i:04}.npz') as z:
                assert z['index']==i
                a.append(z['stats']);m.append([z['miss'],z['positive']])
        a=np.stack(a).astype(float);m=np.stack(m)
        z=np.load(f'fold{f}p1.npz')
        b=z['D'][:,[z['names'].tolist().index(t) for t in case],2:]
        checks.append(dict(fold=f,max_common_abs_pp=float(abs(a[:,:,2:]-b).max()*100),gt_excluded_pct=100*m[:,0].sum()/m[:,1].sum(),
                           pairs_any_miss=int((m[:,0]>0).sum()),pairs_all_missed=int((m[:,0]==m[:,1]).sum())))
        data.append(a);ids.append(z['query'])
    univ=np.unique(np.concatenate(ids));assert len(univ)==3523
    W=np.vstack([np.ones(len(univ)),np.random.default_rng(811).multinomial(len(univ),np.full(len(univ),1/len(univ)),size=1000)])
    for f,a in enumerate(data):
        w=W[:,np.searchsorted(univ,ids[f])]
        stats.append((w@a.reshape(len(a),-1)).reshape(len(w),len(case),4)*100/w.sum(1)[:,None,None])
    for f,d in enumerate(stats+[np.mean(stats,0)]):
        for j,t in enumerate(case):
            for k,label in [(0,'free'),(2,'common')]:
                oracle,cut=d[0,j,k:k+2]
                r=dict(fold=f if f<4 else 'fold_mean',config=t,gate=label,oracle=oracle,actual=cut,capture=100*cut/max(oracle,1e-9))
                for b,name in enumerate(['wtc','kde','no_ring_blend']):
                    delta=d[:,j,k]-d[:,b,k]
                    r[name+'_delta']=delta[0]
                    r[name+'_low'],r[name+'_high']=np.quantile(delta[1:],[.025,.975])
                rows.append(r)
    dest=Path('results');dest.mkdir(exist_ok=True)
    with (dest/'matched_gate.csv').open('w',newline='') as h:
        w=csv.DictWriter(h,list(rows[0]));w.writeheader();w.writerows(rows)
    (dest/'gate_audit.json').write_text(json.dumps(checks,indent=2)+'\n')
    print('GATE_VERIFIED')
if __name__=='__main__':
    if sys.argv[1]=='collect':collect()
    else:run(int(sys.argv[1]))
