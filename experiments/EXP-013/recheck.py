"""Post-hoc verification from the two frozen phases. Only four cases need GPU."""
from collect import N, read, iou
from pathlib import Path
import csv
import json
import numpy as np


def rows(name):
    with open('results/' + name + '.csv') as f:
        return list(csv.DictReader(f))


def verify():
    phase = [read(f, 2) for f in range(4)]
    tags = json.loads(Path('short.json').read_text())
    assert len(tags) == 23
    for f, z in enumerate(phase):
        assert z['names'].tolist() == tags and len(z['query']) == N[f]
        assert not z['repeat'].any() and not read(f, 1)['repeat'].any()
    speed = rows('latency_pairs')
    assert len(speed) == 1800 and len(set(r['tag'] for r in speed)) == 9
    differences = []
    for s in rows('latency'):
        tag = s['tag']
        samples = [r for r in speed if r['tag'] == tag]
        assert [int(r['index']) for r in samples] == list(range(200))
        for k in list(s)[2:13]:
            a = np.array([float(r[k]) for r in samples])
            assert np.isfinite(a).all() and a.min() >= 0
            assert abs(float(s[k]) - (a.max() if k.endswith('mib') else a.mean())) < 1e-7
        for i, r in enumerate(samples):
            assert abs(sum(float(r[k+'_ms']) for k in ('backbone','head','crf'))-float(r['total_ms'])) < 1e-5
            if tag in tags:
                for j, stage in enumerate(('pre','post')):
                    v = [int(r[stage+'_'+k]) for k in ('tp','fp','fn')]
                    expected = phase[0]['X'][i,tags.index(tag),j].tolist()
                    if v != expected:
                        differences.append(dict(tag=tag,index=i,stage=stage,observed=v,archive=expected))
    ids = np.unique(np.concatenate([z['query'] for z in phase]))
    assert len(ids) == 3523
    w = np.random.default_rng(811).multinomial(len(ids), np.full(len(ids),1/len(ids)), size=1000)
    w = np.vstack([np.ones(len(ids)),w])
    # Independent recalculation with paired resampling for component diagnostics.
    stats = []
    for z in phase:
        weight = w[:,np.searchsorted(ids,z['query'])]
        counts = z['X'][:,:,1].astype(float)
        per = []
        for p in np.unique(z['part']):
            sel = z['part'] == p
            per.append(iou((weight[:,sel] @ counts[sel].reshape(sel.sum(),-1)).reshape(len(w),len(tags),3)))
        stats.append(np.mean(per,0))
    c = np.mean(stats,0)
    for r in rows('contrasts_4fold'):
        a,b = [r[k].split('__')[0] for k in ('config','reference')]
        if r['config'].endswith('__crf') and a in tags and b in tags:
            v = c[:,tags.index(a)] - c[:,tags.index(b)]
            np.testing.assert_allclose([v[0],*np.percentile(v[1:],[2.5,97.5])],
                                       [float(r[k]) for k in ('delta','low','high')],atol=1e-9)
    size = np.concatenate([z['area'] for z in phase])/4096
    groups = np.concatenate([read(f,1)['parts'] for f in range(4)])
    count = np.concatenate([z['X'][:,:,1] for z in phase])
    hits = np.concatenate([z['hits'] for z in phase])
    weight = w[:,np.searchsorted(ids,np.concatenate([z['query'] for z in phase]))]
    def diagnostic(tag):
        j = tags.index(tag)
        small = size < .05
        tp,fp,fn = (weight[:,small] @ count[small,j]).T
        multi = groups >= 2
        wm = weight[:,multi]
        return np.array([100*tp/(tp+fp),100*tp/(tp+fn),
                         100*(wm @ hits[multi,j])/(wm @ groups[multi]),
                         100*(wm @ (hits[multi,j] == groups[multi]))/wm.sum(1)])
    extra = {}
    for ref in ['CB9_2_free','CB9_2_pix']:
        delta = diagnostic('CB9_2_core') - diagnostic(ref)
        extra[ref] = {k:[v[0],*np.percentile(v[1:],[2.5,97.5])] for k,v in
                      zip(['small_precision','small_recall','region_recall','all_covered'],delta)}
    return dict(timing_rows=len(speed),timing_differences=differences,core_minus_reference_pp=extra)


def render():
    import figures as fig
    import torch
    from controls import Prior, init, embed, sample, single, decode, refine
    tags = ['old','CB9_2_core','fixedUM9','fixedCM9']
    data = []
    with torch.no_grad():
        model,crf = init()
        canvas, axes = fig.plt.subplots(4,6,figsize=(12,8.8))
        for f,i in enumerate([800,428,1734,802]):
            s,q,m,packed = sample(model,f,i)
            p = Prior(model,embed(model,s,q),m,q)
            predictions = [refine(crf,q,decode(*single(p,k))[0]).cpu().numpy().astype(bool) for k in tags]
            gt = np.unpackbits(packed).reshape(1024,1024).astype(bool)
            img = fig.denormalize(q[0]).clamp(0,1).permute(1,2,0).cpu().numpy()
            z = read(f,2)
            row = dict(fold=f,index=i,query=str(z['query'][i]))
            axes[f,0].imshow(img)
            axes[f,0].set_ylabel(f'F{f}   /   {i}',weight='bold')
            axes[f,-1].imshow(np.where(gt[...,None],.4*img+.6*np.array([.2,.5,1]),img))
            for j,(tag,y) in enumerate(zip(tags,predictions),1):
                a,b,c = [int(x.sum()) for x in (y&gt,y&~gt,~y&gt)]
                assert [a,b,c] == z['X'][i,z['names'].tolist().index(tag),1].tolist()
                score = 100*a/(a+b+c)
                row[tag] = dict(iou=score,tp=a,fp=b,fn=c)
                v = img.copy()
                for mask,color in [(y&gt,[0,1,.65]),(y&~gt,[1,.32,.05]),(~y&gt,[.3,.55,1])]:
                    v[mask] = .4*img[mask]+.6*np.array(color)
                axes[f,j].imshow(v)
                axes[f,j].set_xlabel(f'{score:.2f}%')
            data.append(row)
        for ax in axes.flat:
            ax.set(xticks=[],yticks=[])
            for spine in ax.spines.values():
                spine.set_visible(False)
        for ax,t in zip(axes[0],['Query','EXP-012','Locked CB9','fixedUM9','fixedCM9','Ground truth']):
            ax.set_title(t,weight='bold')
        canvas.subplots_adjust(wspace=.04,hspace=.22)
        fig.save(canvas,'fixed_cases')
    return data


if __name__ == '__main__':
    report = verify()
    report['cases'] = render()
    Path('results/recheck.json').write_text(json.dumps(report,indent=2)+'\n')
