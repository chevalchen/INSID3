"""Reproduce the tables from counts2500.zip using only NumPy and Python."""
from pathlib import Path
import csv, json, hashlib
import numpy as np
from cuts import NAMES,GLOBAL,FIXED,CAND,DP,ADAPT,DEB,BUDGETS

here=Path(__file__).resolve().parent
out=here/'results'
ix=NAMES.index
domains=['NECK','TAIL','LEG','FACE','TORSO','WINGS']
areas=['<5%','5%-20%','>=20%']
def iou(a):return 100.*a[...,0]/a.sum(-1).clip(1)
def wdl(d):return [int((d>1e-8).sum()),int((abs(d)<=1e-8).sum()),int((d< -1e-8).sum())]
def fmt(v):
    if isinstance(v,(float,np.floating)):return f'{v:.7f}' if np.isfinite(v) else ''
    return v
def write(file,rows):
    with (out/(file+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:w.writerow({k:fmt(v) for k,v in r.items()})

def bootstrap(x,p,q):
    u,idx=np.unique(q,return_inverse=True)
    assert len(u)==1192
    draws=np.random.default_rng(2005).multinomial(len(u),np.full(len(u),1/len(u)),size=1000)
    total=np.zeros((len(draws),x.shape[1]))
    for c in np.unique(p):
        mask=p==c
        weight=draws[:,idx[mask]].astype(float)
        assert weight.sum(1).min()>0
        total+=iou((weight@x[mask].reshape(mask.sum(),-1)).reshape(len(draws),-1,3))
    w=draws[:,idx].astype(float)
    return total/len(np.unique(p)),(w@iou(x))/w.sum(1,keepdims=True)

def main():
    out.mkdir(exist_ok=True)
    file=here/'counts2500.zip'
    with np.load(file,allow_pickle=False) as d:
        assert list(d['groups'])==NAMES and list(d['adaptive'])==ADAPT+DEB[-2:]
        assert np.array_equal(d['index'],np.arange(2500))
        p,q,s=d['part'],d['query'],d['support']
        X,K,D=d['X'].astype('int64'),d['K'],d['added']
        depth=d['depth']
        direct=np.flatnonzero(d['direct']).tolist()
    assert X.shape==(2500,40,3,3) and X.min()>=0
    assert len(np.unique(p))==31 and len(np.unique(q))==1192
    assert np.array_equal(np.isfinite(depth).sum(-1),D[:,list(map(ix,ADAPT+DEB[-2:]))])
    assert np.nanmin(depth)>=.6-1e-7 and np.nanmax(depth)<=.90+1e-7
    pixels=X[:,0,2,0]+X[:,0,2,2]
    assert np.all(X[:,:,:,0]+X[:,:,:,2]==pixels[:,None,None])
    a,b,c=map(iou,(X[:,:,0],X[:,:,1],X[:,:,2]))
    assert (a>=b-1e-9).all()
    for start,end in [(0,len(NAMES)-len(DEB)),(ix(DEB[0]),len(NAMES))]:
        assert (K[:,start:end]-K[:,start,None]==D[:,start:end]).all()
        assert (a[:,start:end]>=a[:,start,None]-1e-9).all()
    for groups in [GLOBAL,DEB[:5]]:
        ind=list(map(ix,groups))
        assert np.all(np.diff(K[:,ind],axis=1)>=0)
        assert np.all(np.diff(a[:,ind],axis=1)>=-1e-9)
    for n in BUDGETS:
        for prefix in ['gain','tree','cand']+(['dp'] if n in (10,15) else []):
            assert np.array_equal(K[:,ix(f'{prefix}_deep_{n}')],np.minimum(K[:,0]+n,K[:,ix('tau90')]))
    cls=np.unique(p)
    parts=np.array([v.split('+')[1] for v in p])
    assert set(parts)==set(domains)
    size=np.array(areas)[np.digitize(pixels/1024**2,[.05,.20])]
    scores=iou(np.stack([X[p==v].sum(0) for v in cls]))
    macro=scores.mean(0)
    C=macro[:,2]
    for g,expected in [('tau60',45.10),('tau70',50.17),('gain_5_cap70',50.22)]:
        assert round(C[ix(g)],2)==expected,(g,C[ix(g)])
    families=dict(global_raw=GLOBAL,fixed=FIXED,adaptive=ADAPT,soft=FIXED+ADAPT+DP,
                  support=FIXED+ADAPT+DP+CAND,raw=NAMES[:-len(DEB)],deb=DEB,
                  deb_support=DEB[5:],all_methods=NAMES)
    best={key:max(pool,key=lambda g:C[ix(g)]) for key,pool in families.items()}
    global_g=best['global_raw']
    ref=ix(global_g)
    def records(mask):
        m=X[mask]
        y=p[mask]
        labels=np.unique(y)
        values=iou(np.stack([m[y==v].sum(0) for v in labels])).mean(0)
        for j,g in enumerate(NAMES):
            t,f,h=m[:,j,2].sum(0)
            u,v,w=wdl(c[mask,j]-c[mask,ref])
            A,B,actual=values[j]
            yield dict(group=g,n=len(y),n_query=len(np.unique(q[mask])),n_class=len(labels),
                       clusters=K[mask,j].mean(),added=D[mask,j].mean(),A=A,B=B,C=actual,
                       vs_base=actual-values[0,2],vs_tau70=actual-values[ix('tau70'),2],
                       vs_best_global=actual-values[ref,2],pair_mean=c[mask,j].mean(),
                       precision=100.*t/max(1,t+f),recall=100.*t/max(1,t+h),
                       empty=int((m[:,j,2,:2].sum(-1)==0).sum()),win_vs_global=u,
                       tie_vs_global=v,loss_vs_global=w)
    full=np.ones(len(p),bool)
    write('summary',list(records(full)))
    strata=[('part',t,parts==t) for t in domains]+[('size',t,size==t) for t in areas]
    write('by_size_and_part',[dict(axis=k,level=t,**r) for k,t,m in strata for r in records(m)])
    write('classes',[dict(part=t,**r) for t in cls for r in records(p==t)])
    depth_rows=[]
    for j,g in enumerate(ADAPT+DEB[-2:]):
        for k,t,m in [('all','all',full)]+strata:
            v=depth[m,j]
            selected=v[np.isfinite(v)]
            count=D[m,ix(g)]
            quant=np.quantile(selected,[.25,.5,.75,.9]) if len(selected) else [np.nan]*4
            depth_rows.append(dict(group=g,axis=k,level=t,n=int(m.sum()),added=count.mean(),
                         zero_pct=100*(count==0).mean(),at_cap_pct=100*(count==30).mean(),
                         splits=len(selected),above70_pct=100*(selected>.7).mean() if len(selected) else np.nan,
                         any_deep_pct=100*(v>.7).any(1).mean(),
                         **dict(zip(('p25','p50','p75','p90'),quant))))
    write('depth_stats',depth_rows)
    boot,pboot=bootstrap(X[:,:,2],p,q)
    contrasts=[]
    def compare(reason,g,h):
        j,k=ix(g),ix(h)
        diff=c[:,j]-c[:,k]
        lo,hi=np.quantile(boot[:,j]-boot[:,k],[.025,.975])
        pl,ph=np.quantile(pboot[:,j]-pboot[:,k],[.025,.975])
        w,d,l=wdl(diff)
        contrasts.append(dict(question=reason,method=g,reference=h,delta=C[j]-C[k],low=lo,high=hi,
                              pair_delta=diff.mean(),pair_low=pl,pair_high=ph,
                              delta_A=macro[j,0]-macro[k,0],delta_B=macro[j,1]-macro[k,1],
                              delta_K=K[:,j].mean()-K[:,k].mean(),win=w,tie=d,loss=l,
                              n_query=1192,resamples=1000))
    for family in ['support','soft','fixed','adaptive']:
        for h in ['tau60','gain_5_cap70',global_g]:
            compare(family,best[family],h)
    compare('best_equal_budget',best['fixed'],best['fixed'].replace('gain','tree'))
    compare('stopping',best['adaptive'],best['fixed'])
    compare('feature_space',best['deb'],best['raw'])
    compare('deb_support',best['deb_support'],best['support'])
    for n in BUDGETS:
        g='gain_deep_'+str(n)
        compare('soft_binary',g,'cand_deep_'+str(n))
        compare('equal_budget',g,'tree_deep_'+str(n))
        if n in (10,15):compare('lookahead','dp_deep_'+str(n),g)
    for g in DEB:
        h=g[4:].replace('gain_','gain_deep_')
        compare('same_setting',g,h)
        if h in GLOBAL:
            match=min(GLOBAL,key=lambda k:abs(K[:,ix(k)].mean()-K[:,ix(g)].mean()))
            compare('nearest_mean_K',g,match)
    for g in NAMES:
        if g!=global_g:compare('vs_global',g,global_g)
    write('contrasts',contrasts)
    # Secondary sensitivity analysis: select both winners by C again in each draw.
    winners={}
    for key,pool in families.items():
        ids=np.array(list(map(ix,pool)))
        winners[key]=ids[boot[:,ids].argmax(1)]
    def reselect(left,right):
        l,r=winners[left],winners[right]
        rows=np.arange(1000)
        low,med,high=np.quantile(boot[rows,l]-boot[rows,r],[.025,.50,.975])
        return dict(left=left,right=right,low=low,median=med,high=high,
                    left_winner_pct=100*(l==ix(best[left])).mean(),right_winner_pct=100*(r==ix(best[right])).mean())
    write('reselection',[reselect(f,'global_raw') for f in ('support','soft','adaptive','fixed')]+[reselect('deb','raw')])
    cases=[]
    for part in ['cat+NECK','sheep+TAIL','bird+TORSO']:
        j=ix(best['support'])
        delta=c[:,j]-c[:,ref]
        for sign,name in [(1,'gain'),(-1,'loss')]:
            ids=np.flatnonzero((p==part)&(sign*delta>1e-8))
            if not len(ids):continue
            # Nearest to the upper quartile of nonzero changes, avoiding best-case cherry picking.
            target=np.quantile(abs(delta[ids]),.75)
            i=ids[np.argmin(abs(abs(delta[ids])-target))]
            cases.append(dict(part=part,direction=name,index=int(i),query=q[i],support=s[i],pool=len(ids),
                              area_pct=100.*pixels[i]/1024**2,reference=global_g,ref_iou=c[i,ref],
                              method=best['support'],method_iou=c[i,j],delta=delta[i],
                              adaptive=best['adaptive'],adaptive_iou=c[i,ix(best['adaptive'])]))
    write('examples',cases)
    audit=dict(pairs=len(p),groups=len(NAMES),queries=len(np.unique(q)),classes=len(cls),
               sha256=hashlib.sha256(file.read_bytes()).hexdigest(),best=best,
               baseline_pixel_checks=3*len(p),recounted_masks=int(c.size),direct_rows=direct,
               seed=2005,bootstrap_queries=1192,draws=1000)
    (out/'audit.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf8')
    print(best)
    for g in dict.fromkeys(GLOBAL+list(best.values())):
        j=ix(g)
        print(g,*[round(float(t),4) for t in (K[:,j].mean(),*macro[j],c[:,j].mean())])
if __name__=='__main__':main()
