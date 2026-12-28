"""Standalone pre-CRF query strips. Run in the original server directory after analyze.py."""
import numpy as np
import csv
from pathlib import Path
from PIL import Image,ImageFilter
from evaluate import snaps,F,torch
home=Path(__file__).resolve().parent
fig=home/'figures'
fig.mkdir(exist_ok=True)
torch.set_num_threads(1)
examples=[]
for f in range(4):
    with np.load(home/f'counts_fold{f}.zip') as z:
        names=list(z['names'])
        methods=['cycle','main','consensus_edit']
        x=z['X'][:,[names.index(k+'__pre') for k in methods]]
        val=100.*x[:,:,0]/x.sum(2).clip(1)
        difference=val[:,2]-val[:,0]
        idx=np.flatnonzero(difference*(1 if f in [0,2] else -1)>0)
        target=np.quantile(abs(difference[idx]),.75)
        i=idx[np.argmin(abs(abs(difference[idx])-target))]
        examples.append(dict(fold=f,index=i,query=z['query'][i],part=z['part'][i],n_direction=len(idx),**dict(zip(methods,val[i]))))
    with np.load(snaps(f)[i]) as im:
        q=Image.fromarray(im['query']).convert('RGB')
        gt=np.unpackbits(im['gt']).reshape(1024,1024).astype(bool)
    with np.load(home/f'eval_fold{f}/{i:04}.npz') as e:
        grids=np.unpackbits(e['selected'],axis=1).reshape(-1,64,64)
        postkeys=[str(k).split('__')[0] for k in e['names'] if k.endswith('__crf')]
    m=grids[[postkeys.index(k) for k in methods]]
    pred=F.interpolate(torch.from_numpy(m).float()[:,None],size=(1024,1024),mode='bilinear',align_corners=False)[:,0].numpy()>.5
    for v,c in zip(pred,x[i]):
        assert np.array_equal([(v & gt).sum(),(v & ~gt).sum(),(~v & gt).sum()],c)
    q.thumbnail((320,320))
    scale=300/max(q.size)
    size=tuple(max(1,round(k*scale)) for k in q.size)
    q=q.resize(size,Image.Resampling.LANCZOS)
    row=Image.new('RGB',(4*q.width+12,q.height),'white')
    for j,(v,col) in enumerate(zip([gt,*pred],['#14efc7','#ffb344','#70c6ff','#e497ff'])):
        a=Image.fromarray(v.astype(np.uint8)*255).resize(size,Image.Resampling.NEAREST)
        b=Image.fromarray(np.asarray(a.filter(ImageFilter.MaxFilter(3)))-np.asarray(a.filter(ImageFilter.MinFilter(3))))
        tile=Image.composite(Image.blend(q,Image.new('RGB',size,col),.5),q,a)
        tile.paste(Image.new("RGB",size,col),mask=b)
        row.paste(tile,(j*(q.width+4),0))
    row.save(fig/f'fold{f}.png')
with (home/'results'/'examples.csv').open('w',encoding='utf8',newline='') as file:
    w=csv.DictWriter(file,list(examples[0]))
    w.writeheader();w.writerows(examples)
