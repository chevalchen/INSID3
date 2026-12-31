"""Offline paired inference diagnostics. No access from prediction modules."""
from collect import *
import hashlib,csv
res=Path('results');res.mkdir(exist_ok=True)
def write(name,rows):
    with (res/(name+'.csv')).open('w',newline='') as h:
        w=csv.DictWriter(h,list(rows[0]));w.writeheader();w.writerows(rows)
def table(name):
    with (res/(name+'.csv')).open() as h:return list(csv.DictReader(h))
def pr(x):
    t,p,n=x[:,:3].astype(np.int64).sum(0)
    return dict(pair_mean=iou(x).mean(),precision=100*t/max(1,t+p),recall=100*t/max(1,t+n),empty=int((x[:,:2].sum(1)==0).sum()))
best=Path('winner.txt').read_text().strip()
family,step,gate=best.split('_')
univ=np.unique(np.concatenate([read(f,1)['query'] for f in range(4)]))
assert len(univ)==3523
W=np.vstack([np.ones(len(univ)),np.random.default_rng(811).multinomial(len(univ),np.full(len(univ),1/len(univ)),size=1000)])
def ci(v):return dict(zip(['low','high'],np.quantile(v[1:],[.025,.975])))
def cat(a):return np.concatenate(a)
def diff(x,y):return dict(equal=int((x==y).all(-1).sum()),max_abs=int(abs(x-y).max()))
checks=[];scores=[];summary=[];folds=[];areas=[];contrasts=[];multi=[];bias=[];oracle=[];field_ci=[]
xs=[];sz=[];ds=[];gs=[];pis=[];groups=[];hits=[];betas=[];truth=[];parts=[];ob=[]
def diagnostics(f,d,grid):
    for j,k in enumerate(tags):
        fld=k if k in fields else k.rsplit('_',1)[0]+'_free'
        top=100*d[fields.index(fld)]
        act=grid[j]
        oracle.append(dict(fold=f,config=k,field=fld,oracle=top,actual=act,capture=100*act/max(top,1e-8)))
for f,n in enumerate(N):
    z,r=read(f,1),read(f,2)
    h=dict(np.load(ten/f'counts_fold{f}.zip'))
    g,k=[dict(np.load(eleven/f'fold{f}p{p}.npz')) for p in [1,3]]
    e=dict(np.load(twelve/f'fold{f}p1.npz'))
    for item in [z,r,g,k,e]:
        for col in ['area','index','support','query','part']:assert np.array_equal(item[col],h[col])
    tags=z['names'].tolist();short=r['names'].tolist();fields=z['fields'].tolist()
    assert best in short and len(tags)==171 and set(short)<=set(tags)
    names=[t+'__pre' for t in tags]+[t+'__crf' for t in short]
    vals=[z['X'],r['X'][:,:,1],g['ref']]
    names+=[t+'__'+s for t in ['wtc_repro','frost_repro'] for s in ['pre','crf']]
    vals.append(k['X'][:,k['names'].tolist().index('kde__glas')].reshape(n,2,3))
    names+=['kde_glas__pre','kde_glas__crf']
    for t in ['insid3_orig','exp008_cyc_both','exp009_add2']:
        for s in ['pre','crf']:
            key=t+'__'+s
            names.append(key);vals.append(h['counts'][:,[h['names'].tolist().index(key)]])
    x=np.concatenate(vals,1).astype('int64')
    assert (x[:,:,0]+x[:,:,2]==(x[:,0,0]+x[:,0,2])[:,None]).all()
    assert x.min()>=0 and x.sum(2).max()<=1048576 and len(set(names))==len(names)
    if f:assert names==prev
    prev=names
    old=e['D'][:,e['names'].tolist().index('bg-0-deb-kde-free'),:2]
    d=z['D'][:,:,0].astype(float);grid=iou(z['grid'])
    assert np.all(grid[:,:len(fields)]<=100*d+.0001)
    checks.append(dict(fold=f,pairs=n,classes=len(np.unique(z['part'])),degenerate=int(np.isin(z['area'],[0,4096]).sum()),
        repeat={t:dict(equal=int((col==0).sum()),max_abs=int(col.max())) for t,col in zip(short,r['repeat'].T)},
        old_pre_equal=int((z['repeat']==0).sum()),old_pre_max=int(z['repeat'].max()),
        old_grid_max_pp=float(100*abs(old-z['D'][:,0]).max()),counts_sha256=hashlib.sha256(x.tobytes()).hexdigest()))
    w=W[:,np.searchsorted(univ,z['query'])]
    per=[]
    for part in np.unique(z['part']):
        sel=z['part']==part
        assert (w[:,sel].sum(1)>0).all()
        total=(w[:,sel]@x[sel].reshape(sel.sum(),-1)).reshape(len(w),-1,3)
        per.append(iou(total))
    B=np.mean(per,0)
    for j,key in enumerate(names):folds.append(dict(fold=f,config=key,n=n,C=B[0,j],**pr(x[:,j])))
    diagnostics(f,d.mean(0),grid.mean(0))
    scores.append(B);xs.append(x);sz.append(z['area']);ds.append(d);gs.append(grid)
    ob.append(100*(w@d)/w.sum(1)[:,None])
    truth.append((z['grid'][:,0,0]+z['grid'][:,0,2])/4096)
    pis.append(z['prior']);groups.append(z['parts']);hits.append(r['hits']);betas.append(z['scale']);parts.append(z['part'])
diagnostics('fold_mean',np.mean([x.mean(0) for x in ds],0),np.mean([x.mean(0) for x in gs],0))
b=np.mean(scores,0);x=cat(xs);ar=cat(sz);gr=cat(groups);hit=cat(hits);prior=cat(pis);gt=cat(truth);beta=cat(betas)
o=np.mean(ob,0);ps=ar/4096
for j,k in enumerate(fields):
    v=o[:,j]-o[:,0]
    field_ci.append(dict(config=k,oracle=o[0,j],delta_old=v[0],**ci(v)))
def bands(a):
    return [('all',a>=0),('small',a<.05),('medium',(a>=.05)&(a<.20)),('large',a>=.20)]
for j,key in enumerate(names):
    summary.append(dict(config=key,n=len(x),C=b[0,j],**ci(b[:,j]),**pr(x[:,j]),**{f'fold{f}':v[0,j] for f,v in enumerate(scores)}))
    tag,stage=key.split('__')
    refs=['wtc_repro','kde_glas','exp008_cyc_both','exp009_add2','old','valley','valley_shift']
    if tag in short:
        refs+=['U'+best[1:],family+'_'+step+'_free',family+'_'+step+'_pix','fixed'+family,best,'fixedCM9','fixedUM9']
    for ref in refs:
        base=ref+'__'+stage;v=b[:,j]-b[:,names.index(base)]
        contrasts.append(dict(config=key,reference=base,delta=v[0],**ci(v)))
    for label,sel in bands(ps)[1:]:
        areas.append(dict(config=key,band=label,n=int(sel.sum()),**pr(x[sel,j])))
part=cat(parts)
for label,sel in [('multi',gr>=2)]+[(t,(gr>=2)&np.array([t in a.split('+')[-1] for a in part])) for t in ('WHEEL','WING','LEG')]:
    if not sel.any():continue
    for j,k in enumerate(short):
        nh=hit[sel,j];total=gr[sel]
        multi.append(dict(group=label,config=k,pairs=len(total),regions=total.sum(),covered=nh.sum(),region_recall=100*nh.sum()/total.sum(),
                          all_covered=100*(nh==total).mean(),**pr(x[sel,names.index(k+'__crf')])))
for scale,a in [('support',ps),('query_gt',gt)]:
    for label,sel in bands(a):
        for j,k in enumerate(fields[-40:]):
            delta=(prior[sel,j]-gt[sel])*100
            bias.append(dict(grouping=scale,band=label,config=k,n=sel.sum(),support_pct=100*ps[sel].mean(),gt_pct=100*gt[sel].mean(),
                             estimate_pct=100*prior[sel,j].astype(float).mean(),bias_pp=delta.mean(),mae_pp=abs(delta).mean(),
                             beta=beta[sel].mean(),near_zero=int((prior[sel,j]<.001).sum())))
for tag,target in [('old',56.24),('wtc_repro',56.07),('kde_glas',56.23),('insid3_orig',49.48),('frost_repro',53.74),('exp008_cyc_both',56.88),('exp009_add2',57.95)]:
    assert abs(b[0,names.index(tag+'__crf')]-target)<.005
assert abs(o[0,0]-70.46)<.005
trajectory=[row for row in summary if row['config'].startswith(family+'_') and row['config'].split('__')[0].endswith(('_free','_'+gate))]
for key,data in [('summary_4fold',summary),('summary_by_fold',folds),('by_area',areas),('contrasts_4fold',contrasts),
                 ('oracle1d',oracle),('oracle_ci',field_ci),('prior_bias',bias),('trajectory',trajectory),('separated_parts',multi)]:write(key,data)
audit=dict(pairs=len(x),queries=len(univ),bootstrap=1000,seed=811,pre=len(tags),post=short,winner=best,checks=checks,
    beta_quantiles=np.quantile(beta,[0,.1,.5,.9,1]).tolist(),components=Path('validate.log').read_text().strip(),
    branch_base='54f6c3c110854615d133578d1ca6dd233156fc02',basis_sha256='700e7dee5ec00b454deb5878a679e7524edff168ebdc4cf1c327e2bae0130b71')
if (res/'latency.csv').exists():
    speed=table('latency_pairs')
    assert len(speed)==200*len(table('latency'))==1800
    audit['timing']={}
    for tag in sorted({s['tag'] for s in speed}):
        data=[s for s in speed if s['tag']==tag]
        assert [int(s['index']) for s in data]==list(range(200))
        audit['timing'][tag]={}
        for prefix,suffix in [('pre','pre'),('post','crf')]:
            v=np.array([[int(s[prefix+'_'+k]) for k in ['tp','fp','fn']] for s in data])
            w=x[:200,names.index(tag+'__'+suffix)]
            assert np.array_equal(v[:,0]+v[:,2],w[:,0]+w[:,2])
            audit['timing'][tag][suffix]=diff(v,w)
        audit['timing'][tag]['skip_lt5ms']=sum(float(s['crf_ms'])<5 for s in data)
for key in ['prior.py','controls.py','validate.py','run_exp013.py','bench_latency.py','collect.py','analyze.py','figures.py','run.sh',
            '../exp012_scope_01/scope.py','../exp011_cycle_01/cycle.py','../exp010_graph_01/run_exp010.py']:
    audit.setdefault('code_sha256',{})[key]=hashlib.sha256(Path(key).read_bytes()).hexdigest()
(res/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
for row in summary:
    if row['config'].endswith('__crf'):print(row['config'],round(row['C'],4),flush=True)
