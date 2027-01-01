"""Offline evaluation only. Run after merge.py and bench.py."""
from run14 import *
import csv
res=Path('results')
def write(name,rows):
    with (res/(name+'.csv')).open('w',newline='') as h:
        w=csv.DictWriter(h,list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def pr(x):
    t,p,n=x.astype('int64').sum(0)
    return dict(n=len(x),tp=t,fp=p,fn=n,P=100*t/max(t+p,1),R=100*t/max(t+n,1),
                pair=iou(x).mean(),empty=(x[:,:2].sum(1)==0).sum())

def ci(v):return dict(delta=v[0],lo=np.percentile(v[1:],2.5),hi=np.percentile(v[1:],97.5))
def bands(a):
    return [('all',a>=0),('small',a<.05),('medium',(a>=.05)&(a<.2)),('large',a>=.2)]
def data(folder,f,p):return dict(np.load(folder/f'fold{f}p{p}.npz'))
def cat(rows,key):return np.concatenate([r[key] for r in rows])
meta=[data(old,f,1) for f in range(4)]
ids=np.unique(cat(meta,'query'))
assert len(ids)==3523
W=np.vstack([np.ones(len(ids)),np.random.default_rng(811).multinomial(len(ids),np.full(len(ids),1/len(ids)),1000)])
pre=[data(Path.cwd(),f,1) for f in range(4)]
post=[data(Path.cwd(),f,2) for f in range(4)]
short=post[0]['names'].tolist()
audit=dict(queries=len(ids),seed=811,repeats=1000,short=short,checks=[],timing={})
summary=[];folds=[];pairs=[];classes=[];area=[];oracle=[];multi=[];sweep=[];direction=[];added=[]
for phase in [1,2]:
    stage='pre' if phase==1 else 'crf'
    names=tags if phase==1 else short+['WTC','KDE','EXP008','EXP009']
    scores=[];allx=[]
    for f,m in enumerate(meta):
        a,b=pre[f],post[f]
        if phase==1:
            x=a['X']
            grid=iou(a['grid'])
            top=100*a['D'][:,0,0].astype(float)
            for j,k in enumerate(tags):
                oracle.append(dict(fold=f,tag=k,oracle=top.mean(),actual=grid[:,j].mean(),capture=100*grid[:,j].mean()/top.mean()))
                dt,dp,_=(x[:,j]-x[:,0]).astype('int64').sum(0)
                if k not in ('minus25','once','once_joint'):
                    assert (x[:,j,:2]>=x[:,0,:2]).all()
                    added.append(dict(fold=f,tag=k,added_tp=dt,added_fp=dp,purity=100*dt/max(1,dt+dp),improve=100*(iou(x[:,j])>iou(x[:,0])).mean()))
            sc=iou(a['scan'])
            assert np.allclose(sc[:,10],grid[:,0])
            for band,sel in bands(m['area']/4096):
                y=sc[sel]
                for j in range(21):
                    sweep.append(dict(fold=f,band=band,offset=(j-10)/10,grid_pair=y[:,j].mean(),**{'pixel_'+k:v for k,v in pr(a['scan'][sel,j]).items() if k in ('P','R')}))
                left,right=y[:,:11].max(1),y[:,10:].max(1)
                direction.append(dict(fold=f,band=band,n=len(y),base=y[:,10].mean(),tight=left.mean(),loose=right.mean(),both=y.max(1).mean(),prefer_loose=100*(right>left).mean(),prefer_tight=100*(right<left).mean()))
        else:
            h=dict(np.load(old.parent/'exp010_graph_01'/f'counts_fold{f}.zip'))
            g,l=[data(old.parent/'exp011_cycle_01',f,p) for p in (1,3)]
            r=data(old,f,2)
            for z in [h,g,l,r]:
                for key in ['query','part','area','index','support']:assert np.array_equal(z[key],m[key])
            diff=abs(b['X'][:,0,1]-r['X'][:,r['names'].tolist().index('fixedCM9'),1])
            audit['checks'].append(dict(fold=f,n=N[f],base_post_max=int(diff.max()),base_post_diff=int(diff.any(1).sum())))
            x=np.concatenate([b['X'][:,:,1],g['ref'][:,1:2],l['X'][:,l['names'].tolist().index('kde__glas')].reshape(N[f],2,3)[:,1:],
                h['counts'][:,[h['names'].tolist().index(k+'__crf') for k in ['exp008_cyc_both','exp009_add2']]]],1)
        assert ((x[:,:,0]+x[:,:,2])==(x[:,0,0]+x[:,0,2])[:,None]).all()
        allx.append(x)
        w=W[:,np.searchsorted(ids,m['query'])]
        per=[]
        for part in np.unique(m['part']):
            sel=m['part']==part
            assert (w[:,sel].sum(1)>0).all()
            totals=(w[:,sel]@x[sel].reshape(sel.sum(),-1)).reshape(len(w),-1,3)
            per.append(iou(totals))
            for j,k in enumerate(names):
                classes.append(dict(stage=stage,fold=f,part=part,tag=k,C=per[-1][0,j],**pr(x[sel,j])))
        v=np.mean(per,0)
        scores.append(v)
        for j,k in enumerate(names):
            folds.append(dict(stage=stage,fold=f,tag=k,C=v[0,j],**pr(x[:,j])))
    z=np.mean(scores,0)
    x=np.concatenate(allx)
    for j,k in enumerate(names):
        summary.append(dict(stage=stage,tag=k,C=z[0,j],**{f'F{f}':s[0,j] for f,s in enumerate(scores)},**pr(x[:,j]),**{key:val for key,val in ci(z[:,j]).items() if key!='delta'}))
        for ref in (['base','joint','plus25','plus50'] if phase==2 else ['base','joint']):
            pairs.append(dict(stage=stage,tag=k,reference=ref,**ci(z[:,j]-z[:,names.index(ref)])))
        for band,sel in bands(cat(meta,'area')/4096)[1:]:
            area.append(dict(stage=stage,band=band,tag=k,**pr(x[sel,j])))
        if phase==2 and k in short:
            n=cat(meta,'parts')
            sel=n>=2
            hits=cat(post,'hits')[sel,j]
            multi.append(dict(tag=k,n=sel.sum(),regions=n[sel].sum(),hit=hits.sum(),recall=100*hits.sum()/n[sel].sum(),all_hit=100*(hits==n[sel]).mean()))
    print(stage,[(r['tag'],round(r['C'],4)) for r in summary if r['stage']==stage])

stats=cat(pre,'stats')
gt=cat(pre,'band_tp')
diagnostics=[]
for label,sel in [('all',stats[:,3]>0)]+[(str(i), (stats[:,3]>0)&(np.minimum((stats[:,1]*5).astype(int),4)==i)) for i in range(5)]:
    if not sel.any():continue
    v=stats[sel]
    y=cat(pre,'X')[sel]
    dt,dp,_=(y[:,9]-y[:,0]).astype('int64').sum(0)
    diagnostics.append(dict(bin=label,n=len(v),d=v[:,0].mean(),g=v[:,1].mean(),delta=v[:,2].mean(),cap_pct=100*(v[:,0]>=.5).mean(),
        soft=v[:,4].mean(),band_purity=100*gt[sel].sum()/v[:,3].sum(),added_tp=dt,added_fp=dp,added_purity=100*dt/max(1,dt+dp)))
# Same scalar fields, randomized assignment within each fold. Search sorted
# scores at 100 thresholds simultaneously, retaining strict ties.
rng=np.random.default_rng(814)
perm=[]
for f,a in enumerate(pre):
    valid=(a['stats'][:,3]>0)&(a['stats'][:,8]>0)&(a['area']>0)&(a['area']<4096)
    deltas=a['stats'][valid,2]
    offsets=np.column_stack([deltas,*[rng.permutation(deltas) for _ in range(100)]])
    vals=[]
    for idx,truth,ds in zip(a['idx'][valid],a['truth'][valid],offsets):
        u=np.load(f'p1/{idx}.npz')['u'][0]
        order=u.argsort()
        pos=np.searchsorted(u[order],-ds,side='right')
        tp=truth.sum()-np.r_[0,truth[order].cumsum()][pos]
        vals.append(100*tp/np.maximum(1,4096-pos+truth.sum()-tp))
    v=np.mean(vals,0)
    assert np.isclose(v[0],iou(a['grid'][valid,9]).mean())
    perm.append(dict(fold=f,n=len(vals),actual=v[0],shuffled=v[1:].mean(),sd=v[1:].std()))
for name,rows in [('summary',summary),('folds',folds),('classes',classes),('contrasts',pairs),('by_area',area),('oracle',oracle),
                  ('multi',multi),('sweep',sweep),('direction',direction),('added',added),('diagnostics',diagnostics),('permutation',perm)]:
    write(name,rows)
speed=list(csv.DictReader(open(res/'latency_pairs.csv')))
assert len(speed)==800
for k in ['base','joint','iou','plus25']:
    vals=np.array([[int(r[p+c]) for p in ('pre_','') for c in ('tp','fp','fn')] for r in speed if r['tag']==k])
    err=abs(vals.reshape(200,2,3)-post[0]['X'][:200,short.index(k)])
    audit['timing'][k]=dict(max_abs=int(err.max()),diff=int(err.any(2).any(1).sum()))
audit['sha256']={str(p.relative_to(Path.cwd().parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [*Path.cwd().glob('*.py'),Path.cwd()/'run.sh',old/'prior.py',old/'controls.py']}
(res/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
