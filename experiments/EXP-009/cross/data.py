"""Freeze support/query identities before inference. Run from the job directory."""
from pathlib import Path
import sys, random, json
from collections import defaultdict
import numpy as np
from PIL import Image, ImageOps

root=Path('/data6/chensq/datasets')
pin=root/'partimagenet'
fss=root/'FSS-1000'
cache=Path('episodes')

def plan():
    from pycocotools.coco import COCO
    coco=COCO(str(pin/'annotations/test.json'))
    pools=defaultdict(set)
    for a in coco.anns.values():
        if not a.get('iscrowd',0) and a['area']>0:
            pools[a['category_id']].add(a['image_id'])
    items=[]
    for c,ids in sorted(pools.items()):
        if len(ids)<2:continue
        for q in sorted(ids):
            rng=random.Random(f'0:{c}:{q}')
            s=rng.sample(sorted(ids-{q}),1)[0]
            if s==2453: # Missing file in test.zip; leave other episodes unchanged.
                s=rng.sample(sorted(ids-{q,2453}),1)[0]
            items.append(['pin',0,c,q,s])
    np.random.seed(0)
    for c,cat in enumerate((fss/'splits/test.txt').read_text().splitlines()):
        for q in sorted((fss/'data'/cat).glob('*.jpg')):
            while True:
                s=q.with_name(str(np.random.choice(range(1,11),1,replace=False)[0])+'.jpg')
                if s!=q:break
            items.append(['fss',0,c,cat+'/'+q.name,cat+'/'+s.name])
    for k in ['pin','fss']:
        print(k,sum(a[0]==k for a in items),len({a[2] for a in items if a[0]==k}),flush=True)
    items.extend(['paco',f,i] for f in range(4) for i in range(2500))
    Path('plan.json').write_text(json.dumps(items))
    for row in [items[0],next(x for x in items if x[0]=='fss')]:
        print(read(row)[-3:])

def paco(f):
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0,str(Path('../area_e08b4be_01').resolve()))
    from datasets.paco_part import DatasetPACOPart
    d=DatasetPACOPart(str(root),f,1,box_crop=True)
    cache.mkdir(exist_ok=True)
    np.random.seed(0)
    print(f,len(d.class_ids),flush=True)
    for i in range(len(d)):
        while True:
            q,y,ss,ms,qn,sn,c,_=d.load_frame()
            if 0 not in y.shape and 0 not in ms[0].shape:break
        assert qn!=sn[0]
        path=cache/f'{f}_{i}.npz'
        with path.with_suffix('.tmp').open('wb') as buf:
            np.savez(buf,q=np.asarray(q),s=np.asarray(ss[0]),y=y.numpy(),m=ms[0].numpy(),c=int(c),qn=qn,sn=sn[0])
        path.with_suffix('.tmp').replace(path)
    print('done',f,flush=True)

def read(row):
    k,f,c=row[:3]
    if k=='paco':
        with np.load(cache/f'{f}_{c}.npz') as a:
            return Image.fromarray(a['s']),a['m'],Image.fromarray(a['q']),a['y'],int(a['c']),str(a['qn']),str(a['sn'])
    q,s=row[3:]
    def load(i):
        if k=='fss':
            p=fss/'data'/i
            return Image.open(p).convert('RGB'),np.array(Image.open(p.with_suffix('.png')).convert('L'))>=128
        if not hasattr(read,'db'):
            from pycocotools.coco import COCO
            read.db=COCO(str(pin/'annotations/test.json'))
        db=read.db
        name=db.imgs[i]['file_name']
        im=Image.open(pin/'images/test'/name.split('_')[0]/name).convert('RGB')
        if im.size!=(db.imgs[i]['width'],db.imgs[i]['height']):
            im=ImageOps.exif_transpose(im)
            assert im.size==(db.imgs[i]['width'],db.imgs[i]['height'])
        anns=db.loadAnns(db.getAnnIds(imgIds=[i],catIds=[c],iscrowd=False))
        mask=np.zeros((im.height,im.width),dtype=np.uint8)
        for a in anns:
            polys=[p for p in a['segmentation'] if len(p)>=6 and len(p)%2==0]
            if polys:
                mask|=db.annToMask(dict(a,segmentation=polys))
        assert im.size==mask.shape[::-1]
        return im,mask
    return *load(s),*load(q),c,str(q),str(s)

if __name__=='__main__':
    if len(sys.argv)>1:paco(int(sys.argv[1]))
    else:plan()
