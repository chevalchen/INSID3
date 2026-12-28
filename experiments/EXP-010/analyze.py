"""Collect compact integer counts or reproduce tables using only the four published archives."""
from pathlib import Path
import numpy as np
import sys,csv,json,hashlib
root=Path(__file__).resolve().parent.parent
res=Path('results');res.mkdir(exist_ok=True)
N=[2500,959,2500,2500]
def write(name,rows):
    with (res/(name+'.csv')).open('w',newline='',encoding='utf8') as file:
        w=csv.DictWriter(file,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def iou(a):return 100*a[...,0]/a[...,:3].sum(-1).clip(1)
def loadrows(f,p):
    rows=[];names=None
    for i in range(N[f]):
        with np.load(f'p{p}_{f}/{i:04}.npz') as z:
            assert z['index']==i
            if names is None:names=z['names'].tolist()
            assert names==z['names'].tolist()
            rows.append((z['X'],int(z['area']),int(z['miss']),float(z['similarity'])))
    return names,*map(np.stack,zip(*rows))
def select():
    vals=[]
    for f in range(4):
        names,x,*_=loadrows(f,1)
        keys=[k for k in names if k.startswith('rbf_') and k.endswith('_cond__pre')]
        assert len(keys)==6
        with np.load(root/f'exp008_adapt_01/counts_fold{f}.zip') as z:part=z['part']
        vals.append(np.mean([iou(x[part==p].sum(0)) for p in np.unique(part)],0)[[names.index(k) for k in keys]])
    means=np.mean(vals,0)
    best=keys[int(means.argmax())].split('_cond')[0]
    Path('selected.txt').write_text(best+'\n')
    print('SELECTION',list(zip(keys,means)),best)
def collect(f):
    names,x,area,miss,sim=loadrows(f,1)
    extra,y,a,m,_=loadrows(f,2)
    assert np.array_equal(a,area) and np.array_equal(m,miss)
    first=x[:,0].copy()
    names=names[1:]+extra
    x=np.concatenate([x[:,1:],y],1)
    selected=Path('selected.txt').read_text().strip()
    repeats=[]
    for term in ['_unary__pre','_cond__pre','_cond__crf']:
        aa=x[:,names.index(selected+term)];bb=x[:,names.index('selected'+term)]
        repeats.append(int(np.all(aa==bb,1).sum()))
    meta={}
    with np.load(root/f'exp008_adapt_01/counts_fold{f}.zip') as z,np.load(root/f'exp009_verify_01/counts_fold{f}.zip') as h:
        for k in ['index','query','support','part']:
            meta[k]=z[k];assert np.array_equal(z[k],h[k])
        assert np.array_equal(area,h['info'][:,4])
        assert np.array_equal(meta['index'],np.arange(N[f]))
        assert (meta['query']!=meta['support']).all()
        hist=[]
        for old,new in [('insid3_orig','insid3_orig'),('exp005_deb80','exp005_deb80'),('qbg05__cyc_both_9','exp008_cyc_both'),('add2','exp009_add2')]:
            for stage in ['pre','crf']:
                tag=old+'__'+stage
                c=h['X'][:,list(h['names']).index(tag)] if old=='add2' else z['counts'][:,list(z['configs']).index(tag)]
                if old.startswith('qbg') and stage=='pre':assert np.array_equal(first[:,:3],c)
                hist.append(c);names.append(new+'__'+stage)
    hist=np.stack(hist,1)
    cnt=np.concatenate([x[:,:,:3],hist],1).astype('int32')
    recovered=np.column_stack([x[:,:,3],np.full((len(x),8),-1,dtype=np.int32)])
    recovered[:,names.index('exp008_cyc_both__pre')]=first[:,3]
    with open(f'counts_fold{f}.zip','wb') as file:
        np.savez_compressed(file,**meta,names=names,counts=cnt,recovered=recovered,miss=miss,area=area,selected=selected,repeats=repeats,cosine=sim.min())
def analyze():
    groups=[dict(np.load(f'counts_fold{f}.zip')) for f in range(4)]
    names=groups[0]['names'].tolist();fix=str(groups[0]['selected'])
    ix=names.index
    univ=np.unique(np.concatenate([z['query'] for z in groups]))
    assert len(univ)==3523
    W=np.vstack([np.ones(len(univ)),np.random.default_rng(810).multinomial(len(univ),np.full(len(univ),1/len(univ)),size=1000)])
    folds=[];boots=[];area_rows=[];coverage=[];checks=[];class_rows=[]
    def rows(f,x,b):
        for j,key in enumerate(names):
            t,p,n=x[:,j].sum(0)
            lo,hi=np.quantile(b[1:,j],[.025,.975])
            yield dict(fold=f,config=key,n=len(x),C=b[0,j],low=lo,high=hi,pair_mean=iou(x[:,j]).mean(),
                       precision=100*t/max(t+p,1),recall=100*t/max(t+n,1),empty=int((x[:,j,:2].sum(1)==0).sum()))
    for f,z in enumerate(groups):
        assert names==z['names'].tolist() and str(z['selected'])==fix
        x=z['counts'];p=z['part'];m=z['miss'];a=z['area'];r=z['recovered']
        assert len(x)==N[f] and (x>=0).all() and (x.sum(2)<=1024**2).all()
        gt=x[:,:,0]+x[:,:,2]
        assert (gt==gt[:,:1]).all() and (r<=m[:,None]).all() and (r<=x[:,:,0]).all()
        assert (a>=0).all() and (a<=4096).all()
        w=W[:,np.searchsorted(univ,z['query'])]
        vals=[]
        for part in np.unique(p):
            sel=p==part
            assert (w[:,sel].sum(1)>0).all()
            v=iou((w[:,sel]@x[sel].reshape(sel.sum(),-1)).reshape(len(w),-1,3))
            vals.append(v)
            for j,key in enumerate(names):class_rows.append(dict(fold=f,part=part,n=int(sel.sum()),config=key,C=v[0,j]))
        b=np.mean(vals,0);boots.append(b);folds.extend(rows(f,x,b))
        checks.append(dict(fold=f,n=len(x),queries=len(set(z['query'])),classes=len(vals),support_degenerate=int(((a==0)|(a==4096)).sum()),
                           repeated_exact=z['repeats'].tolist(),min_query_cosine=float(z['cosine']) if not f else None,
                           sha256=hashlib.sha256(Path(f'counts_fold{f}.zip').read_bytes()).hexdigest()))
        for j,key in enumerate(names):
            if (r[:,j]>=0).all():
                before=r[:,ix('exp008_cyc_both__pre')].sum()
                coverage.append(dict(fold=f,config=key,foreground=gt[:,0].sum(),common_fn=m.sum(),recovered=r[:,j].sum(),
                        recovery_pct=100*r[:,j].sum()/m.sum(),vs_cycle_pre_pp=100*(r[:,j].sum()-before)/m.sum()))
    allx=np.concatenate([z['counts'] for z in groups])
    areas=np.concatenate([z['area'] for z in groups])
    for band,sel in zip(['small','medium','large'],[areas<205,(areas>=205)&(areas<820),areas>=820]):
        for j,key in enumerate(names):
            t,p,n=allx[sel,j].sum(0)
            area_rows.append(dict(band=band,config=key,n=int(sel.sum()),pair_mean=iou(allx[sel,j]).mean(),precision=100*t/max(t+p,1),recall=100*t/max(t+n,1)))
    b=np.mean(boots,0)
    summary=list(rows('mean',allx,b))
    for j,row in enumerate(summary):
        for f in range(4):row[f'fold{f}']=boots[f][0,j]
    comps=[]
    for j,key in enumerate(names):
        suffix=key.split('__')[-1]
        for base in ['insid3_orig','exp008_cyc_both','exp009_add2','frost_repro','wtc_repro','kde_cond','lin_cond','selected_cond','selected_unary','lposs_a7','zero_veto','valley']:
            ref=base+'__'+suffix
            if key==ref:continue
            d=b[:,j]-b[:,ix(ref)]
            l,h=np.quantile(d[1:],[.025,.975])
            comps.append(dict(method=key,reference=ref,delta=d[0],low=l,high=h))
    for key,value in zip(['insid3_orig','exp005_deb80','exp008_cyc_both','exp009_add2'],[49.48,51.82,56.88,57.95]):
        assert abs(b[0,ix(key+'__crf')]-value)<.0051
    assert fix==max([k for k in names if k.startswith('rbf_') and k.endswith('_cond__pre')],key=lambda k:b[0,ix(k)]).split('_cond')[0]
    for file,tab in [('summary_4fold',summary),('summary_by_fold',folds),('contrasts_4fold',comps),('by_area',area_rows),('coverage',coverage),('classes',class_rows)]:write(file,tab)
    check=dict(selected=fix,n=len(allx),unique_queries=len(univ),bootstrap=1000,seed=810,folds=checks,configs=len(names))
    if (res/'latency.csv').exists():
        timing=list(csv.DictReader((res/'latency_pairs.csv').open()))
        assert len(timing)==1200
        check['bench']={}
        for tag in sorted({r['tag'] for r in timing}):
            records=[r for r in timing if r['tag']==tag]
            assert [int(r['index']) for r in records]==list(range(200))
            exact=[]
            for stage in ['pre','post']:
                meas=np.array([[int(r[stage+'_'+v]) for v in ['tp','fp','fn']] for r in records])
                hist=allx[:200,ix(tag+('__pre' if stage=='pre' else '__crf'))]
                assert np.array_equal(meas[:,0]+meas[:,2],hist[:,0]+hist[:,2])
                exact.append(dict(matches=int((meas==hist).all(1).sum()),max_delta=int(abs(meas-hist).max())))
            check['bench'][tag]=exact
    (res/'audit.json').write_text(json.dumps(check,indent=2)+'\n')
    for row in summary:
        if row['config'].endswith('crf'):print(row['config'],round(row['C'],3))
if __name__=='__main__':
    if '--select' in sys.argv:select()
    else:
        if '--collect' in sys.argv:
            for f in range(4):collect(f)
        analyze()
