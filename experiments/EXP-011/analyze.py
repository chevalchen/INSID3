"""Analyze all folds after prediction; oracle and GT are confined to evaluation."""
from collect import *
import csv,hashlib
res=Path('results');res.mkdir(exist_ok=True)
def write(file,rows):
    with (res/(file+'.csv')).open('w',newline='',encoding='utf8') as h:
        w=csv.DictWriter(h,list(rows[0]));w.writeheader();w.writerows(rows)
def read(file):
    with (res/(file+'.csv')).open() as h:return list(csv.DictReader(h))
universe=np.unique(np.concatenate([load(f,1)['query'] for f in range(4)]))
assert len(universe)==3523
weights=np.vstack([np.ones(len(universe)),np.random.default_rng(811).multinomial(len(universe),np.full(len(universe),1/len(universe)),size=1000)])
checks=[];boots=[];xs=[];areas=[];oracle=[];foldrows=[];oracleall=[];gridall=[]
best=Path('winner.txt').read_text().strip()
def metrics(x):
    t,p,n=x.astype(np.int64).sum(0).T
    return dict(pair_mean=ciou(x).mean(),precision=100*t/max(1,t+p),recall=100*t/max(1,t+n),empty=int((x[:,:2].sum(1)==0).sum()))
def oracle_table(f,keys,top,y):
    for j,key in enumerate(keys):
        a=100*top[:,j].mean();b=y[:,j].mean()
        oracle.append(dict(fold=f,config=key,oracle_pair=a,cut_pair=b,gap=a-b,capture=100*b/max(a,1e-9)))
def diffs(a,b):
    return {'exact':int((a==b).all(-1).sum()),'max_abs':int(abs(a-b).max())}
for f,n in enumerate(N):
    z,c,k,r=[load(f,p) for p in [1,2,4,3]]
    h=dict(np.load(hist/f'counts_fold{f}.zip'))
    for item in [z,c,k,r]:
        for col in ['area','index','support','query','part']:assert np.array_equal(item[col],h[col])
    tags=z['names'].tolist()+c['names'].tolist()+k['names'].tolist()
    raw=np.concatenate([u['X'] for u in [z,c,k]],1)
    top=np.concatenate([u['oracle'] for u in [z,c,k]],1)
    assert len(tags)==len(set(tags))==218
    grid=ciou(raw[:,:,3:])
    oracle_table(f,tags,top,grid)
    oracleall.append(top);gridall.append(grid)
    names=[t+'__pre' for t in tags]
    vals=[raw[:,:,:3]]
    short=r['names'].tolist()
    repeat={tag:diffs(raw[:,tags.index(tag),:3],r['X'][:,j,:3]) for j,tag in enumerate(short)}
    vals.append(r['X'][:,:,3:])
    names.extend(t+'__crf' for t in short)
    refnames=[k+'_repro__'+stage for k in ['wtc','frost'] for stage in ['pre','crf']]
    names+=refnames
    vals.append(z['ref'])
    for tag in ['insid3_orig','exp008_cyc_both','exp009_add2']:
        for stage in ['pre','crf']:
            key=tag+'__'+stage
            names.append(key);vals.append(h['counts'][:,[h['names'].tolist().index(key)]])
    x=np.concatenate(vals,1)
    assert (x[:,:,0]+x[:,:,2]==(x[:,0,0]+x[:,0,2])[:,None]).all()
    assert x.min()>=0 and x.sum(2).max()<=1048576
    if f:assert names==prev
    prev=names
    checks.append(dict(fold=f,pairs=n,classes=len(np.unique(z['part'])),degenerate=int(np.isin(z['area'],[0,4096]).sum()),
        fp64_n=len(z['fp64']),fp64_max=float(z['fp64'].max()),ref_vs_exp010={key:diffs(z['ref'][:,j],z['historical'][:,j]) for j,key in enumerate(refnames)},
        wtc_rebuilt=diffs(z['ref'][:,0],raw[:,tags.index('wtc__glas'),:3]),short_repeat=repeat,
        counts_sha256=hashlib.sha256(x.tobytes()).hexdigest()))
    w=weights[:,np.searchsorted(universe,z['query'])]
    b=[]
    for part in np.unique(z['part']):
        flag=z['part']==part
        assert (w[:,flag].sum(1)>0).all()
        hit=(w[:,flag]@x[flag].reshape(flag.sum(),-1)).reshape(len(w),-1,3)
        b.append(ciou(hit))
    B=np.mean(b,axis=0)
    for j,key in enumerate(names):
        foldrows.append(dict(fold=f,config=key,n=n,C=B[0,j],**metrics(x[:,j])))
    boots.append(B);xs.append(x);areas.append(z['area'])
oracle_table('all_pairs',tags,np.concatenate(oracleall),np.concatenate(gridall))
oracle_table('fold_mean',tags,np.stack([a.mean(0) for a in oracleall]),np.stack([a.mean(0) for a in gridall]))
x=np.concatenate(xs);area=np.concatenate(areas)
b=np.mean(boots,0)
summary=[];contrasts=[];bands=[]
for j,key in enumerate(names):
    low,high=np.quantile(b[1:,j],[.025,.975])
    summary.append(dict(config=key,n=len(x),C=b[0,j],low=low,high=high,**metrics(x[:,j]),**{f'fold{f}':val[0,j] for f,val in enumerate(boots)}))
    for base in ['wtc_repro','exp008_cyc_both','frost_repro','exp009_add2']:
        ref=base+'__'+key.split('__')[-1]
        d=b[:,j]-b[:,names.index(ref)]
        l,h=np.quantile(d[1:],[.025,.975])
        contrasts.append(dict(config=key,reference=ref,delta=d[0],low=l,high=h))
    for band,sel in zip(['small','medium','large'],[area<205,(area>=205)&(area<820),area>=820]):
        bands.append(dict(config=key,band=band,n=int(sel.sum()),**metrics(x[sel,j])))
for key,target in [('wtc_repro__pre',55.52),('wtc_repro__crf',56.07),('frost_repro__crf',53.74),('exp008_cyc_both__crf',56.88)]:
    assert abs(b[0,names.index(key)]-target)<.005
write('summary_4fold',summary)
write('ablation_pre',[r for r in summary if r['config'].endswith('__pre')])
write('summary_by_fold',foldrows);write('contrasts_4fold',contrasts);write('by_area',bands);write('oracle1d',oracle)
audit=dict(n=len(x),queries=len(universe),replicates=1000,bootstrap_seed=811,pre=len(tags),post=short,winner=best,checks=checks,
           branch_base='4bea0e9d484e0bdc2361a09d17ebc6c9d585e094',basis_sha256='700e7dee5ec00b454deb5878a679e7524edff168ebdc4cf1c327e2bae0130b71')
if (res/'latency.csv').exists():
    speed=read('latency_pairs')
    assert len(speed)==200*len(read('latency'))
    audit['timing']={}
    for tag in sorted({s['tag'] for s in speed}):
        data=[s for s in speed if s['tag']==tag]
        assert [int(s['index']) for s in data]==list(range(200))
        audit['timing'][tag]={}
        for prefix,suffix in [('pre','pre'),('post','crf')]:
            v=np.array([[int(s[prefix+'_'+k]) for k in ['tp','fp','fn']] for s in data])
            w=x[:200,names.index(tag+'__'+suffix)]
            assert np.array_equal(v[:,0]+v[:,2],w[:,0]+w[:,2])
            audit['timing'][tag][suffix]=diffs(v,w)
        audit['timing'][tag]['skip']=sum(float(s['crf_ms'])<5 for s in data)
for key in ['cycle.py','variants.py','run_exp011.py','bench_latency.py','collect.py','analyze.py','figures.py']:
    audit.setdefault('code_sha256',{})[key]=hashlib.sha256(Path(key).read_bytes()).hexdigest()
(res/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
for row in summary:
    if row['config'].endswith('__crf'):print(row['config'],round(row['C'],4),flush=True)
