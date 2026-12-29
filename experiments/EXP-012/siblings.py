"""Evaluation only. Recover other labelled parts of the very same cropped instance."""
from pathlib import Path
import json,sys
import numpy as np
import pycocotools.mask as masks
import torch
import torch.nn.functional as F
torch.set_num_threads(1)
root=Path.cwd().parent
anno=Path('/data6/chensq/datasets/Pascal-Part/VOCdevkit/VOC2010/Annotations_Part_json_merged_part_classes')
folders=['insid3_run01/full/manifest.jsonl','exp007c_f01_01/fold1_manifest.jsonl','exp008_adapt_01/fold2_manifest.jsonl','exp008_adapt_01/fold3_manifest.jsonl']
snap={int(p.stem):p for p in (root/'exp003_tree_01').glob('*/snap/*.npz')}
def run(f):
    meta=list(map(json.loads,(root/folders[f]).read_text().splitlines()))
    hist=np.load(root/f'exp011_cycle_01/fold{f}p1.npz')
    for key in ['query','part','support','index']:assert np.array_equal([r[key] for r in meta],hist[key])
    target=Path(f'sib{f}');target.mkdir(exist_ok=True)
    for i,r in enumerate(meta):
        assert r['index']==i and r['seed']==0
        out=target/f'{i:04}.npz'
        if out.exists():continue
        path=snap[i] if not f else root/('exp007c_f01_01' if f==1 else 'exp008_adapt_01')/f'fold{f}_snaps/{i:04}.npz'
        with np.load(path) as z:truth=np.unpackbits(z['gt']).reshape(1024,1024).astype(bool)
        obj,part=r['part'].split('+')
        l,t,h,b=r['query_box']
        opts=[]
        for o in json.loads((anno/(r['query']+'.json')).read_text())['object']:
            if o['name']!=obj or [o['bndbox'][k] for k in ('xmin','ymin','xmax','ymax')]!=r['query_box']:continue
            def decode(same):
                a=[dict(a,counts=a['counts'].encode('ascii')) for p in o['parts'] if (p['name']==part)==same for a in p['mask']]
                if not a:return np.zeros_like(truth)
                y=masks.decode(masks.merge(a))[t:b,l:h].copy()
                return F.interpolate(torch.tensor(y)[None,None].float(),(1024,1024),mode='nearest')[0,0].numpy()>0
            if np.array_equal(decode(True),truth):opts.append(decode(False)&~truth)
        assert opts and all(np.array_equal(y,opts[0]) for y in opts),(i,r,len(opts))
        with out.with_suffix('.tmp').open('wb') as buf:np.savez_compressed(buf,sib=np.packbits(opts[0]),index=i)
        out.with_suffix('.tmp').replace(out)
    print('DONE',f,len(meta))
if __name__=='__main__':run(int(sys.argv[1]))
