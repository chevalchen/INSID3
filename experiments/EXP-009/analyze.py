"""Collect shards and independently recompute fold and pooled metrics. NumPy only."""
from pathlib import Path
import csv,json,sys,hashlib
import numpy as np
from surface import run,home,base
res=home/'results'
res.mkdir(exist_ok=True)
N=(2500,959,2500,2500)
def write(key,rows):
    with (res/(key+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        for r in rows:w.writerow({k:round(float(v),7) if isinstance(v,(float,np.floating)) else v for k,v in r.items()})
def iou(x):return x[...,0]*100./x.sum(-1).clip(1)
def collect(f,n,dest):
    vals=[]; names=None; info=[];diff=[];delta=[];changes=[]
    with np.load(base/f'counts_fold{f}.zip') as z:
        meta={k:z[k] for k in ('query','index','support','part')}
        old=z['counts']; keys=list(z['configs'])
    for i in range(n):
        with np.load(home/f'eval_fold{f}/{i:04}.npz') as v,np.load(home/f'axis_fold{f}/{i:04}.npz') as a,np.load(home/f'extra_fold{f}/{i:04}.npz') as ex:
            assert v['index']==a['index']==ex['index']==i==meta['index'][i]
            ns=list(v['names'])+list(a['names'])
            aliases={'max_area':'large','raw_pseudo':'raw_direct','two_views':'majority_edit'}
            existing=np.concatenate([v['counts'],a['counts']])
            extra=[]
            for key,row in zip(ex['names'],ex['counts']):
                method,stage=key.split('__')
                tag=aliases.get(method,method)+'__'+stage
                if tag in ns:
                    assert np.array_equal(existing[ns.index(tag)],row)
                else:
                    ns.append(tag)
                    extra.append(row)
            with np.load(home/f'beyond_fold{f}/{i:04}.npz') as beyond:
                assert beyond['index']==i
                ns+=list(beyond['names'])
                extra.extend(beyond['counts'])
                changes.append(beyond['changes'])
            if names is None:names=ns
            assert ns==names
            vals.append(np.concatenate([existing,np.stack(extra)]))
            info.append(v['info']);diff.append(v['diff']);delta.append(v['delta'])
    x=np.stack(vals)
    for j,stage in enumerate(['pre','crf']):
        assert np.array_equal(x[:,names.index('cycle__'+stage)]-old[:,keys.index('qbg05__cyc_both_9__'+stage)],np.array(diff)[:,j])
    with dest.open('wb') as file:
        np.savez_compressed(file,**meta,names=names,X=x,info=info,diff=diff,delta=delta,changes=changes)
def bootstrap(x,p,w):
    total=np.zeros((len(w),x.shape[1]))
    for l in np.unique(p):
        mask=p==l
        assert (w[:,mask].sum(1)>0).all()
        val=iou((w[:,mask]@x[mask].reshape(mask.sum(),-1)).reshape(len(w),-1,3))
        total+=val
    return total/len(set(p))
def tabulate(names,x,boot,f):
    result=[]
    for j,g in enumerate(names):
        t,a,b=x[:,j].sum(0)
        low,high=np.quantile(boot[1:,j],[.025,.975])
        result.append(dict(fold=f,method=g,C=boot[0,j],low=low,high=high,pair=iou(x[:,j]).mean(),
                   precision=100.*t/max(1,t+a),recall=100.*t/max(1,t+b),empty=int((x[:,j,:2].sum(1)==0).sum())))
    return result
def compare(names,y,b):
    result=[]
    for j,name in enumerate(names):
        stage=name.split('__')[-1]
        k=names.index('cycle__'+stage)
        d=b[:,j]-b[:,k]
        lo,hi=np.quantile(d[1:],[.025,.975])
        v=iou(y[:,j])-iou(y[:,k])
        # Simultaneous, unstudentized max-deviation band over this stage's tested methods.
        sub=[t for t,g in enumerate(names) if g.endswith('__'+stage)]
        z=b[:,sub]-b[:,k,None]
        half=np.quantile(np.max(np.abs(z[1:]-z[0]),axis=1),.95)
        result.append(dict(method=name,delta=d[0],low=lo,high=hi,family_low=d[0]-half,family_high=d[0]+half,
                       pair_delta=v.mean(),win=int((v>1e-8).sum()),tie=int((abs(v)<=1e-8).sum()),
                       loss=int((v< -1e-8).sum()),**{f'fold{f}':w[0,j]-w[0,k] for f,w in enumerate(boots)}))
    return result
surface,packed=run()
univ=np.unique(np.concatenate([q for _,_,q in packed]))
assert len(univ)==3523
weights=np.vstack((np.ones(len(univ)),np.random.default_rng(809).multinomial(len(univ),np.full(len(univ),1/len(univ)),size=1000)))
audit=dict(queries=len(univ),seed=809,draws=1000,history={},folds={})
boots=[];xs=[];rows=[];diagnostics=[];byclass=[];combined=None;bands=[];classes=[];extension=[]
for f,n in enumerate(N):
    archive=home/f'counts_fold{f}.zip'
    if '--collect' in sys.argv:collect(f,n,archive)
    sx,sp,sq=packed[f]
    with np.load(archive) as d:
        names=list(d['names']);p=d['part'];q=d['query'];x=d['X'].astype('int64');info=d['info']
        diff=d['diff'];delta=d['delta']
        for j,k in enumerate(['tail6','halo','veto']):
            y=d['changes'][:,j,:2]
            tp,fp=y.sum(0)
            extension.append(dict(fold=f,action=k,affected=int((y.sum(1)>0).sum()),foreground=tp,background=fp,
                                  foreground_pct=100.*tp/max(1,tp+fp)))
        assert np.array_equal(p,sp) and np.array_equal(q,sq) and np.array_equal(d['index'],np.arange(n))
    audit['folds'][f]=dict(n=n,classes=len(set(p)),queries=len(set(q)),sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        mismatch_pool=int(np.any(delta,axis=2).sum()),max_abs_pool=int(abs(delta).max()),mismatch_pre=int(np.any(diff[:,0],1).sum()),
        mismatch_crf=int(np.any(diff[:,1],1).sum()),max_abs_crf=int(abs(diff[:,1]).max()),max_cycle_score_diff=float(info[:,5].max()),
        degenerate=int((info[:,7]==0).sum()))
    audit['history'][f]=hashlib.sha256((base/f'counts_fold{f}.zip').read_bytes()).hexdigest()
    assert np.array_equal(x[:,names.index('cycle__pre')]-diff[:,0],sx[:,surface.index('qbg05_own')])
    assert np.array_equal(x[:,names.index('factor__pre')],sx[:,surface.index('qbg05_factorized')]) or np.any(delta)
    keep=[j for j,k in enumerate(surface) if k not in ('qbg05_own','qbg05_factorized')]
    x=np.concatenate((x,sx[:,keep]),1)
    names+=['surface_'+surface[j]+'__pre' for j in keep]
    # Exploratory support-area gate. Prediction chosen before scoring. Same gate for both stages.
    area=info[:,4]/4096
    bands.append(np.digitize(area,[.05,.20]))
    classes.append(p)
    for stage in ['pre','crf']:
        def field(k):return x[:,names.index(k+'__'+stage)]
        for tag,rule in [('area_raw',np.where(area>=.20,'upper','raw_direct')),
                         ('area_two',np.where(area>=.20,'upper','add2')),
                         ('area_three',np.where(area>=.20,'upper',np.where(area<.05,'raw_direct','add2'))),
                         ('area_reverse',np.where(area>=.20,'raw_direct','upper')),
                         ('area_cycle',np.where(area>=.20,'upper','cycle')),
                         ('area_shuffle',np.where(np.random.default_rng(990+f).permutation(area)>=.20,'upper','raw_direct'))]:
            result=np.zeros_like(x[:,0])
            for mode in np.unique(rule):
                sel=rule==mode
                result[sel]=field(mode)[sel]
            x=np.concatenate([x,result[:,None]],1)
            names.append(tag+'__'+stage)
    if combined is None:combined=names
    assert names==combined and len(set(names))==len(names)
    assert x.min()>=0 and np.all(x[:,:,0]+x[:,:,2]==(x[:,0,0]+x[:,0,2])[:,None])
    w=weights[:,np.searchsorted(univ,q)]
    b=bootstrap(x,p,w)
    boots.append(b);xs.append(x);rows.extend(tabulate(names,x,b,f))
    for part in sorted(set(p)):
        sc=iou(x[p==part].sum(0))
        byclass.append(dict(fold=f,part=part,n=int((p==part).sum()),**dict(zip(names,sc))))
    ref=x[:,names.index('cycle__pre')]
    overlap=info[:,1]/info[:,2].clip(1)
    for label,mask in [('all',np.ones(n,bool)),('identical',info[:,0]==1),('overlap_lt50',overlap<.5),
        ('overlap_50_90',(overlap>=.5)&(overlap<.9)),('overlap_ge90',(overlap>=.9)&(info[:,0]>1)),
        ('sup_small',info[:,4]<.05*4096),('sup_middle',(info[:,4]>=.05*4096)&(info[:,4]<.2*4096)),('sup_large',info[:,4]>=.2*4096)]:
        if not mask.any():continue
        for k in ('main','static_hamming','global_static','consensus_edit','factor','heldout_vote','row_vote','hub_inv','cycle_precision','large','upper','raw_direct','add2','add3','add_vote','area_raw','area_three'):
            new=x[:,names.index(k+'__pre')]
            d=(iou(new)-iou(ref))[mask]
            diagnostics.append(dict(fold=f,group=label,n=int(mask.sum()),method=k,pair_delta=d.mean(),win=int((d>1e-8).sum()),
                  loss=int((d< -1e-8).sum()),severe_gain=int((d>=10).sum()),severe_loss=int((d<=-10).sum())))
    print(f,audit['folds'][f],flush=True)
avg=np.mean(boots,0)
y=np.concatenate(xs)
agg=tabulate(names,y,avg,'mean')
for j,r in enumerate(agg):r.update({f'fold{f}':b[0,j] for f,b in enumerate(boots)})
write('summary',agg);write('by_fold',rows);write('contrasts',compare(names,y,avg))
write('classes',byclass);write('disagreement',diagnostics)
write('extension',extension)
checks=[]
for left,right in [(v,'add2') for v in ('tail6','halo','rescue','veto','rescue_veto')]+[('add2','upper'),('add2','raw_direct'),('add2','large'),('main','vote3'),('main','global_static'),
                   ('main','large'),('factor','vote3'),('raw_direct','upper'),('area_raw','area_shuffle'),
                   ('area_raw','upper'),('area_raw','raw_direct'),('area_raw','add2'),('area_three','area_raw'),
                   ('area_three','add2'),('area_three','upper'),('area_three','raw_direct')]:
    i,j=[names.index(k+'__crf') for k in (left,right)]
    for lab,block in zip(['equal',0,1,2,3],[avg,*boots]):
        d=block[:,i]-block[:,j]
        low,high=np.quantile(d[1:],[.025,.975])
        checks.append(dict(fold=lab,method=left,reference=right,delta=d[0],low=low,high=high))
write('paired_crf',checks)
# Negative controls: preserve rule frequencies either per fold or across the entire dataset.
# The permutation mean and quantiles describe randomized routing, not confidence intervals.
def routed(z):
    totals=[]
    for f,(x,p,ids) in enumerate(zip(xs,classes,z)):
        values=x[:,[names.index(k+'__crf') for k in ('raw_direct','add2','upper')]]
        sel=values[np.arange(len(ids)),ids]
        totals.append(iou(np.stack([sel[p==l].sum(0) for l in np.unique(p)])).mean())
    return np.mean(totals)
observed=routed(bands)
assert abs(observed-avg[0,names.index('area_three__crf')])<1e-9
control=[]
for mode in ['within_fold','global']:
    rng=np.random.default_rng(9009)
    draws=[]
    for _ in range(1000):
        shuffled=([rng.permutation(v) for v in bands] if mode=='within_fold' else
                  np.split(rng.permutation(np.concatenate(bands)),np.cumsum(N)[:-1]))
        draws.append(routed(shuffled))
    low,high=np.quantile(draws,[.025,.975])
    control.append(dict(mode=mode,observed=observed,null_mean=np.mean(draws),p025=low,p975=high,
                        fraction_at_least=np.mean(np.array(draws)>=observed)))
write('area_control',control)
audit.update(n=len(y),pre=sum(g.endswith('__pre') for g in names),crf=sum(g.endswith('__crf') for g in names))
(res/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
for stage in ['pre','crf']:
    print(stage,[(r['method'],round(float(r['C']),3)) for r in sorted(agg,key=lambda v:-v['C']) if r['method'].endswith('__'+stage)][:8])
