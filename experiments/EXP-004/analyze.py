"""Recompute, verify and analyze the fixed-partition comparison, independent of the remote gate."""
import csv, io, json, zipfile
from pathlib import Path
import numpy as np
from methods import FULL
from PIL import Image

root=Path(__file__).resolve().parent
out=root/'results'
out.mkdir(exist_ok=True)
source=root/'export004.zip'
archive=zipfile.ZipFile(source if source.exists() else root/'counts004.zip')
gate=json.loads(archive.read('gate.json'))
def read(z,name):
    return csv.DictReader(io.TextIOWrapper(z.open(name),encoding='utf8',newline=''))
def save(name,rows):
    with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,rows[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def iou(x):
    return 100*x[...,0]/np.maximum(1,x.sum(axis=-1))
def counts(x):
    return dict(win=int((x>1e-8).sum()),tie=int((np.abs(x)<=1e-8).sum()),loss=int((x< -1e-8).sum()))

groups=['E0',*FULL]+(['E1','E2','E3','E4'] if gate['ablate'] else [])
assert ('ablation.csv' in archive.namelist())==gate['ablate']
rows={}
for file in ['main.csv']+(['ablation.csv'] if gate['ablate'] else []):
    for r in read(archive,file):
        key=(int(r['index']),r['group'])
        assert key not in rows
        rows[key]=r
n=2500
assert len(rows)==n*len(groups)
previous=root.parent/'EXP-003/export2500.zip'
old=zipfile.ZipFile(previous if previous.exists() else previous.with_name('counts2500.zip'))
prev={int(r['index']):r for r in read(old,'episodes.csv') if r['group']=='gain_5'}
X=np.empty((n,len(groups),3),np.int64)
sel=np.zeros_like(X[:,:,0])
for i in range(n):
    for j,g in enumerate(groups):
        r=rows[i,g]
        assert all(r[k]==prev[i][k] for k in ('part','query','support'))
        X[i,j]=[int(r[k]) for k in ('tp','fp','fn')]
        if j==0: assert X[i,j].tolist()==[int(prev[i]['C_'+k]) for k in ('tp','fp','fn')]
        sel[i,j]=int(r['selected'])
        assert sel[i,j]<=int(r['candidates'])
        if r['fallback']=='1' or r['changed']=='0':assert np.array_equal(X[i,j],X[i,0])
assert (X>=0).all()
assert ((X[:,:,0]+X[:,:,2])==(X[:,0:1,0]+X[:,0:1,2])).all()
assert (X[:,:,0]+X[:,:,1]<=1024**2).all()
p=np.array([prev[i]['part'] for i in range(n)])
q=np.array([prev[i]['query'] for i in range(n)])
classes=np.unique(p)
unique,indices=np.unique(q,return_inverse=True)
assert len(classes)==31 and len(unique)==1192
cls=iou(np.stack([X[p==c].sum(0) for c in classes]))
macro=cls.mean(0)
pair=iou(X)
best=groups.index(gate['best'])
assert groups[1+int(np.argmax(macro[1:5]))]==gate['best']
assert gate['ablate']==bool(macro[best]-macro[0]>=2)
assert abs(gate['threshold']-macro[0]-2)<1e-9
draws=np.random.default_rng(2004).multinomial(len(unique),np.ones(len(unique))/len(unique),size=2000)
valid=np.ones(len(draws),bool)
bootstrap=np.zeros((len(draws),len(groups)))
for c in classes:
    ids=p==c
    weights=draws[:,indices[ids]].astype(float)
    valid&=weights.sum(1)>0
    samples=(weights@X[ids].reshape(ids.sum(),-1)).reshape(len(draws),-1,3)
    bootstrap+=iou(samples)
bootstrap=bootstrap[valid]/len(classes)
summary=[]
for j,g in enumerate(groups):
    assert abs(gate['scores'][g]-macro[j])<1e-8
    tp,fp,fn=X[:,j].sum(0)
    lo,hi=np.quantile(bootstrap[:,j]-bootstrap[:,0],[.025,.975])
    diff=cls[:,j]-cls[:,0]
    row=dict(group=g,C=macro[j],delta=macro[j]-macro[0],low=lo,high=hi,
             precision=100*tp/(tp+fp),recall=100*tp/(tp+fn),empty=int((sel[:,j]==0).sum()),
             fallback=sum(int(rows[i,g]['fallback']) for i in range(n)),n_regions=sel[:,j].mean(),
             classes_up=int((diff>1e-8).sum()),classes_down=int((diff< -1e-8).sum()),
             **counts(pair[:,j]-pair[:,0]))
    summary.append(row)
    print(g,*(round(v,3) for v in list(row.values())[1:]))
print('valid bootstrap',len(bootstrap),'full winner',groups[best])
save('summary.csv',summary)
save('classes.csv',[dict(part=c,n=int((p==c).sum()),**dict(zip(groups,cls[k])),
                         best_delta=cls[k,best]-cls[k,0]) for k,c in enumerate(classes)])
# Error analysis uses query masks only after predictions are frozen.
area=(X[:,0,0]+X[:,0,2])/(1024**2)
slices=[('all',np.ones(n,bool)),('below_5pct',area<.05),
        ('5_to_20pct',(area>=.05)&(area<.2)),('20pct_plus',area>=.2)]
for part in sorted(set(x.split('+')[1] for x in classes)):
    slices.append((part,np.array([x.endswith('+'+part) for x in p])))
subgroups=[]
for name,mask in slices:
    for j,g in enumerate(groups):
        if not mask.any():continue
        tp,fp,fn=X[mask,j].sum(0)
        d=pair[mask,j]-pair[mask,0]
        subgroups.append(dict(slice=name,n=int(mask.sum()),group=g,mean_iou=pair[mask,j].mean(),
                              mean_diff=d.mean(),precision=100*tp/max(1,tp+fp),recall=100*tp/max(1,tp+fn),
                              empty=int((sel[mask,j]==0).sum()),**counts(d)))
save('by_size_and_part.csv',subgroups)
areas=X[:,:,0]+X[:,:,1]
changes=[]
for j,g in enumerate(groups[1:],1):
    inc=areas[:,j]-areas[:,0]
    buckets=[('all',np.ones(n,bool)),('larger',inc>0),('smaller',inc<0),('same_size',inc==0),
             ('new_empty',(areas[:,0]>0)&(areas[:,j]==0)),
             ('seed_fallback',np.array([rows[i,g]['fallback']=='1' for i in range(n)]))]
    for label,mask in buckets:
        if not mask.any():continue
        dt,df,_=X[mask,j].sum(0)-X[mask,0].sum(0)
        diff=pair[mask,j]-pair[mask,0]
        changes.append(dict(group=g,bucket=label,n=int(mask.sum()),delta_tp=int(dt),delta_fp=int(df),
                            delta_mean_iou=diff.mean(),**counts(diff)))
save('area_changes.csv',changes)
positive=np.array([int(rows[i,'E0']['npos']) for i in range(n)])
delta=pair[:,best]-pair[:,0]
new_empty=(areas[:,best]==0)&(areas[:,0]>0)
diagnostic=[]
for label,sub in [('all',np.ones(n,bool)),('new_empty',new_empty),('other',~new_empty),
                  ('0-40',positive<=40),('41-200',(positive>40)&(positive<=200)),
                  ('201-819',(positive>200)&(positive<820)),('820+',positive>=820)]:
    if not sub.any():continue
    diagnostic.append(dict(group=groups[best],subgroup=label,n=int(sub.sum()),
                           new_empty=int((sub&new_empty).sum()),new_empty_small=int((sub&new_empty&(area<.05)).sum()),
                           mean_delta=delta[sub].mean(),sum_delta=delta[sub].sum(),**counts(delta[sub])))
save('confidence.csv',diagnostic)
details=[]
for i in gate['examples']:
    folder=out/str(i)
    folder.mkdir(exist_ok=True)
    if f'viz/{i:04}.npz' not in archive.namelist():
        masks = {k:np.asarray(Image.open(folder/(k+'.png')).convert('1')) for k in ('gt','baseline','prediction')}
        gt = masks['gt']
        for j,m in [(0,masks['baseline']),(best,masks['prediction'])]:
            assert [int((m & gt).sum()),int((m&~gt).sum()),int((~m & gt).sum())]==X[i,j].tolist()
        details.append(dict(index=i,part=p[i],query=q[i],support=prev[i]['support'],method=groups[best],
                            baseline=pair[i,0],prediction=pair[i,best],delta=pair[i,best]-pair[i,0]))
        continue
    with np.load(io.BytesIO(archive.read(f'viz/{i:04}.npz'))) as s:
        gt=np.unpackbits(s['gt']).reshape(1024,1024).astype(bool)
        oldmask=np.unpackbits(s['gain_5']).reshape(1024,1024).astype(bool)
        tiny=np.unpackbits(s['new']).reshape(64,64)
        # Pillow floats and PyTorch bilinear at integer scale have identical half-pixel centers.
        new=np.asarray(Image.fromarray(tiny.astype('float32')).resize((1024,1024),Image.Resampling.BILINEAR))>.5
        for j,mask in [(0,oldmask),(best,new)]:
            v=[int((mask & gt).sum()),int((mask & ~gt).sum()),int((~mask & gt).sum())]
            assert v==X[i,j].tolist(),(i,j,v,X[i,j])
        # Save independent scientific image planes, with no text or montage.
        Image.fromarray(s['query']).save(folder/'query.png')
        for k,m in [('gt',gt),('baseline',oldmask),('prediction',new)]:
            Image.fromarray(m).save(folder/(k+'.png'))
        details.append(dict(index=i,part=p[i],query=q[i],support=prev[i]['support'],method=groups[best],
                            baseline=pair[i,0],prediction=pair[i,best],delta=pair[i,best]-pair[i,0]))
if details:save('examples.csv',details)
print(details)
