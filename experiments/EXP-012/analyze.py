"""Post-hoc diagnostics only. Never imported by scope or the evaluation workers."""
from collect import *
import csv,hashlib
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
twin=best.replace('ring-','bg-')
univ=np.unique(np.concatenate([read(f,1)['query'] for f in range(4)]))
assert len(univ)==3523
W=np.vstack([np.ones(len(univ)),np.random.default_rng(811).multinomial(len(univ),np.full(len(univ),1/len(univ)),size=1000)])
def ci(v):return dict(zip(['low','high'],np.quantile(v[1:],[.025,.975])))
def cats(a):return np.concatenate(a)
def pct(t,d):return 100*t/max(1,d)
def diff(x,y):return dict(equal=int((x==y).all(-1).sum()),max_abs=int(abs(x-y).max()))
checks=[];scores=[];rows=[];folds=[];bands=[];contrasts=[];oracles=[];anchors=[];spill=[];changes=[];paired=[]
xs=[];area=[];Ds=[];As=[];totals=[];ys=[];adds=[];dboot=[];spillboot=[]
def diag(f,a,d,y,total,change):
    for j,k in enumerate(labels):
        size,t,s=a[:,j].sum(0)
        anchors.append(dict(fold=f,label=k,pairs=len(a),present=int((a[:,j,0]>0).sum()),patches=int(size),
                            target_pct=pct(t,size),sibling_pct=pct(s,size),other_pct=pct(size-t-s,size)))
    def oracle_row(k,r):
        u,c,v,b=100*r
        oracles.append(dict(fold=f,config=k,oracle=u,cut=c,capture=pct(c,u),common_oracle=v,common_cut=b,common_capture=pct(b,v)))
    for k,r in zip(fields,d.mean(0)):oracle_row(k,r)
    for k,x in zip(active,y.transpose(1,0,2)):
        fp=x[:,1].sum();s=x[:,3].sum()
        spill.append(dict(fold=f,config=k,sibling_pixels=total.sum(),fp_sibling=s,spill=pct(s,total.sum()),share_fp=pct(s,fp)))
    for k,delta in zip(short,change.transpose(1,0,2,3)):
        (t,p,_,s),(a,b,_,c)=delta.sum(0)
        changes.append(dict(fold=f,config=k,add_tp=t,add_fp=p,add_sibling=s,removed_tp=a,removed_fp=b,removed_sibling=c,
                            add_precision=pct(t,t+p),removed_target_pct=pct(a,a+b)))
for f,n in enumerate(N):
    z,r=read(f,1),read(f,2)
    h=dict(np.load(ten/f'counts_fold{f}.zip'))
    g,k=[dict(np.load(eleven/f'fold{f}p{p}.npz')) for p in [1,3]]
    for item in [z,r,g,k]:
        for col in ['area','index','support','query','part']:assert np.array_equal(item[col],h[col])
    tags=z['names'].tolist();short=r['names'].tolist()
    labels=z['labels'].tolist()
    assert len(tags)==71 and set(short)<=set(tags)
    active=[t+'__pre' for t in tags]+[t+'__crf' for t in short]
    names=active.copy()
    y=np.concatenate([z['X'],r['X'][:,:,1]],1).astype(np.int64)
    vals=[y[:,:,:3],g['ref']]
    names+=[t+'__'+s for t in ['wtc_repro','frost_repro'] for s in ['pre','crf']]
    d=[z['D'].astype(float)]
    fields=tags+['wtc_repro','kde_glas']
    for key in ['wtc__glas','kde__glas']:
        j=g['names'].tolist().index(key)
        dc=np.stack([g['oracle'][:,j],iou(g['X'][:,j,3:])/100],1)
        d.append(np.tile(dc,(1,2))[:,None,:])
    d=np.concatenate(d,1)
    assert np.isfinite(d).all() and (d[:,:,0]+1e-6>=d[:,:,1]).all()
    for t,key in [('kde_glas','kde__glas'),('cycle011','bidir_w05_5:sp6:1:bin__soft_d10')]:
        j=k['names'].tolist().index(key)
        vals.append(k['X'][:,j].reshape(n,2,3));names.extend([t+'__pre',t+'__crf'])
    for t in ['insid3_orig','exp008_cyc_both','exp009_add2']:
        for s in ['pre','crf']:
            key=t+'__'+s
            names.append(key);vals.append(h['counts'][:,[h['names'].tolist().index(key)]])
    x=np.concatenate(vals,1).astype('int64')
    assert (x[:,:,0]+x[:,:,2]==(x[:,0,0]+x[:,0,2])[:,None]).all()
    assert x.min()>=0 and x.sum(2).max()<=1048576 and len(set(names))==len(names)
    if f:assert names==prev
    prev=names
    ch=r['changes'];total=z['total'];a=z['A']
    delta=ch[:,:,0]-ch[:,:,1]
    assert np.array_equal(delta[:,:,[0,1,3]],(r['X'][:,:,0]-r['X'][:,[short.index('x_kde')],0])[:,:,[0,1,3]])
    for lab in ['core','bg']:assert np.array_equal(a[:,labels.index('bg_0_'+lab)],a[:,labels.index('ring_0_'+lab)])
    checks.append(dict(fold=f,pairs=n,classes=len(np.unique(z['part'])),no_sibling=int((total==0).sum()),
        degenerate=int(np.isin(z['area'],[0,4096]).sum()),repeat={t:dict(equal=int((col==0).sum()),max_abs=int(col.max())) for t,col in zip(short,r['repeat'].T)},
        counts_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
        oracle_max_abs_pp={tag:float(abs(d[:,fields.index(tag),0]-d[:,fields.index(old),0]).max()*100) for tag,old in [('x_wtc','wtc_repro'),('x_kde','kde_glas')]}))
    diag(f,a,d,y,total,ch)
    w=W[:,np.searchsorted(univ,z['query'])]
    parts=[]
    for part in np.unique(z['part']):
        sel=z['part']==part
        assert (w[:,sel].sum(1)>0).all()
        hit=(w[:,sel]@x[sel].reshape(sel.sum(),-1)).reshape(len(w),-1,3)
        parts.append(iou(hit))
    B=np.mean(parts,0)
    for j,key in enumerate(names):folds.append(dict(fold=f,config=key,n=n,C=B[0,j],**pr(x[:,j])))
    scores.append(B);xs.append(x);area.append(z['area']);Ds.append(d);As.append(a);ys.append(y);totals.append(total);adds.append(ch)
    dboot.append((w@d[:,:,[0,2]].reshape(n,-1)).reshape(len(w),-1,2)*100/w.sum(1)[:,None,None])
    spillboot.append(w@np.column_stack([y[:,:,3],total]))
diag('pooled',cats(As),cats(Ds),cats(ys),cats(totals),cats(adds))
diag('fold_mean',cats(As),np.stack([d.mean(0) for d in Ds]),cats(ys),cats(totals),cats(adds))
for arr in [anchors,spill,changes]:arr[:]=[r for r in arr if r['fold']!='fold_mean']
b=np.mean(scores,0);x=cats(xs);ar=cats(area)
for j,key in enumerate(names):
    rows.append(dict(config=key,n=len(x),C=b[0,j],**ci(b[:,j]),**pr(x[:,j]),**{f'fold{f}':v[0,j] for f,v in enumerate(scores)}))
    tag,stage=key.split('__')
    refs=['wtc_repro','kde_glas','exp008_cyc_both','exp009_add2','x_kde']
    if key.startswith('ring-'):refs.append(tag.replace('ring-','bg-'))
    for ref in refs:
        base=ref+'__'+stage;v=b[:,j]-b[:,names.index(base)]
        contrasts.append(dict(config=key,reference=base,delta=v[0],**ci(v)))
    for label,sel in zip(['small','medium','large'],[ar<205,(ar>=205)&(ar<820),ar>=820]):
        bands.append(dict(config=key,band=label,n=sel.sum(),**pr(x[sel,j])))
u=np.mean(dboot,0)
for j,key in enumerate(fields):
    for ref in ['wtc_repro','kde_glas']:
        for t,label in enumerate(['oracle','common_oracle']):
            v=u[:,j,t]-u[:,fields.index(ref),t]
            paired.append(dict(metric=label,fold='fold_mean',config=key,reference=ref,delta=v[0],**ci(v)))
for f,counts in enumerate(spillboot+[np.sum(spillboot,0)]):
    for j,key in enumerate(active):
        if not key.startswith('ring-'):continue
        ref=key.replace('ring-','bg-')
        v=(counts[:,j]-counts[:,active.index(ref)])*100/counts[:,-1].clip(1)
        paired.append(dict(metric='spill',fold=f if f<4 else 'pooled',config=key,reference=ref,delta=v[0],**ci(v)))
for key,target in [('wtc_repro',56.07),('kde_glas',56.23),('insid3_orig',49.48),('frost_repro',53.74),('exp008_cyc_both',56.88),('exp009_add2',57.95)]:
    assert abs(b[0,names.index(key+'__crf')]-target)<.005
for key,data in [('summary_4fold',rows),('summary_by_fold',folds),('by_area',bands),('contrasts_4fold',contrasts),('oracle1d',oracles),
                 ('anchor_stats',anchors),('sibling_spill',spill),('field_changes',changes),('diagnostic_ci',paired)]:write(key,data)
audit=dict(pairs=len(x),queries=len(univ),bootstrap=1000,seed=811,pre=len(tags),post=short,winner=best,checks=checks,
    branch_base='b34bf74d6df8e64d8d7e9b90449b7b1b8767d336',basis_sha256='700e7dee5ec00b454deb5878a679e7524edff168ebdc4cf1c327e2bae0130b71')
if (res/'latency.csv').exists():
    speed=table('latency_pairs')
    assert len(speed)==200*len(table('latency'))==1400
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
for key in ['scope.py','siblings.py','run_exp012.py','bench_latency.py','collect.py','analyze.py','figures.py','run.sh']:
    audit.setdefault('code_sha256',{})[key]=hashlib.sha256(Path(key).read_bytes()).hexdigest()
(res/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
for row in rows:
    if row['config'].endswith('__crf'):print(row['config'],round(row['C'],4),flush=True)
