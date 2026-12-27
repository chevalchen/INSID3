"""Package completed prefixes and select a few actual examples for plotting on the client."""
from pathlib import Path
from collections import defaultdict
import csv, io, zipfile,sys
from statistics import median

root=Path(__file__).resolve().parent
limit=int(sys.argv[1])
rows=defaultdict(dict)
nodes=defaultdict(list)
sources={}
for d in sorted(root.glob('*/episodes.csv')):
    if not d.parent.name.startswith(('part','fix')): continue
    with d.open() as f:
        for r in csv.DictReader(f):
            i=int(r['index'])
            if i>=limit: continue
            assert r['group'] not in rows[i]
            rows[i][r['group']]=r
            sources[i]=d.parent
    with (d.parent/'candidates.csv').open() as f:
        for r in csv.DictReader(f):
            i=int(r['index'])
            if i<limit: nodes[i].append(r)

for i in range(limit):
    assert len(rows[i])==26,(i,len(rows[i]))
    assert int(rows[i]['base']['options'])==len(nodes[i])
    assert (sources[i]/'snap'/f'{i:04}.npz').exists()

def iou(i,g):
    r=rows[i][g]
    tp,fp,fn=[int(r['C_'+k]) for k in ('tp','fp','fn')]
    return 100*tp/max(1,tp+fp+fn)
def diff(i):
    return iou(i,'gain_5')-iou(i,'tree_5')
def eligible(i):
    r=rows[i]['base']
    area=(int(r['C_tp'])+int(r['C_fn']))/1024**2
    return .035<=area<=.40 and int(r['options'])>=5 and int(rows[i]['gain_5']['added'])==5
pool=[i for i in range(limit) if eligible(i)]
choose=[]
for sign in (1,-1,0):
    subset=[i for i in pool if (sign*diff(i)>5 if sign else abs(diff(i))<1e-9)]
    if not subset: continue
    target=median(diff(i) if sign else iou(i,'gain_5') for i in subset)
    subset.sort(key=lambda i:(abs((diff(i) if sign else iou(i,'gain_5'))-target),i))
    choose+=subset[:4]
# Find a fixed query object with different target parts and changing splits.
manifest=root.parent/'area_e08b4be_01/diagnostics/results/paired.csv'
objects=defaultdict(list)
with manifest.open() as f:
    for r in csv.DictReader(f):
        i=int(r['index'])
        if i<limit and eligible(i):
            objects[r['query'],r['query_box'],r['part'].split('+')[0]].append(i)
examples=[]
for obj,ids in objects.items():
    for a in ids:
        for b in ids:
            if a>=b or rows[a]['base']['part']==rows[b]['base']['part']: continue
            u,v=[set(rows[x]['gain_5']['parents'].split('|')) for x in (a,b)]
            if u==v:continue
            examples.append((a,b))
if limit==2500:
    # Rank visual legibility, without looking at which method wins on the query.
    import numpy as np
    from functools import lru_cache
    @lru_cache(None)
    def boundary(i):
        with np.load(sources[i]/'snap'/f'{i:04}.npz') as f:
            original,detail=f['z_base'],f['z_gain_5']
            lines=np.concatenate([((np.diff(original,axis=ax)==0)&(np.diff(detail,axis=ax)!=0)).ravel()
                                  for ax in (0,1)])
            return min(*f['support'].shape[:2],*f['query'].shape[:2]),lines
    def legibility(pair):
        (s,a),(t,b)=map(boundary,pair)
        return (min(s,t)>=120,int((a^b).sum()))
    examples.sort(key=legibility,reverse=True)
choose+=[i for p in examples[:5] for i in p]
choose+=[i for i in (1,2112,2388) if i<limit]
print('groups',limit,'pairs for heatmap',len(examples),examples[:5])
for i in dict.fromkeys(choose):
    print(i,rows[i]['base']['part'],[round(iou(i,g),1) for g in ['base','tree_5','gain_5','tau70']])
def table(z,name,items):
    content=io.StringIO()
    writer=None
    for item in items:
        if not writer:
            writer=csv.DictWriter(content,fieldnames=list(item),lineterminator='\n')
            writer.writeheader()
        writer.writerow(item)
    z.writestr(name,content.getvalue())
with zipfile.ZipFile(root/f'export{limit}.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
    table(z,'episodes.csv',(r for i in range(limit) for r in rows[i].values()))
    table(z,'nodes.csv',(r for i in range(limit) for r in nodes[i]))
    z.writestr('examples.txt',repr((choose,examples[:5])))
    for i in dict.fromkeys(choose):
        z.write(sources[i]/'snap'/f'{i:04}.npz',f'snap/{i:04}.npz')
