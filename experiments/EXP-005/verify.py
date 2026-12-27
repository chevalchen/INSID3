"""Compare all matched episodes against the published EXP-003 archive."""
import csv,io,zipfile,json,hashlib,sys
from pathlib import Path
import numpy as np
from cuts import NAMES
here=Path(__file__).resolve().parent
hist=Path(sys.argv[1]) if len(sys.argv)>1 else here.parent/'EXP-003/counts2500.zip'
assert hashlib.sha1(b'blob '+str(hist.stat().st_size).encode()+b'\0'+hist.read_bytes()).hexdigest()=='d0a4b928569803cde71708421c80bf72086c6a56'
mapped={'base':'tau60','tau70':'tau70','gain_5':'gain_5_cap70'}
seen=set()
with np.load(here/'counts2500.zip') as src:
    X,K,seed=src['X'],src['K'],src['seed']
    meta={k:src[k] for k in ('part','query','support')}
with zipfile.ZipFile(hist) as z:
    for r in csv.DictReader(io.TextIOWrapper(z.open('episodes.csv'),encoding='utf-8-sig')):
        if r['group'] not in mapped:continue
        i,j=int(r['index']),NAMES.index(mapped[r['group']])
        assert 0<=i<2500 and (i,j) not in seen
        seen.add((i,j))
        assert all(str(values[i])==r[k] for k,values in meta.items())
        assert int(r['n_clusters'])==K[i,j] and int(r['seed'])==seed[i,j],(i,j,'cluster/seed')
        for a,key in enumerate('ABC'):
            assert [int(r[key+'_'+k]) for k in ('tp','fp','fn')]==X[i,j,a].tolist(),(i,j,key)
assert len(seen)==7500
print('EXP-003 exact matches',len(seen),'metadata, K, seed, A/B/C counts')
