"""Summarize paired seed interventions. Input columns follow attribute.py."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd


path = Path(sys.argv[1])
data = pd.read_csv(path)
assert list(data['index']) == list(range(2500)) and data.part.nunique() == 31
assert (data.top3_gain >= 0).all()
switched = data.original_seed != data.top3_seed
assert (switched == (data.top3_gain > 0)).all() and switched.sum() == 626
eligible = data.candidates >= 2
conditions = ['original', 'center', 'weight', 'top3']


def counts(name):
    return data[[name + '_' + key for key in ['tp', 'fp', 'fn']]].set_axis(
        ['tp', 'fp', 'fn'], axis=1)


def ratio(num, den):
    return num / den.replace(0, np.nan)


def class_iou(frame):
    total = frame.groupby(data.part).sum()
    return 100 * total.tp / total.sum(axis=1)


classes = pd.DataFrame({name: class_iou(counts(name)) for name in conditions})
classes['interaction'] = classes.top3 - classes.center - classes.weight + classes.original
classes.loc['macro'] = classes.mean()
classes.to_csv(path.with_name('classes.csv'))
print(classes.tail(1))
assert np.allclose(classes.loc['macro', ['original', 'top3']], [45.10, 50.14], atol=.005)
for name in ['seed0', 'seed1', 'original', 'top3']:
    c = counts(name)
    data[name + '_purity'] = ratio(c.tp, c.tp + c.fp)
    data[name + '_recall'] = ratio(c.tp, c.tp + c.fn)
    data[name + '_iou'] = ratio(c.tp, c.sum(axis=1))
    data[name + '_false_share'] = 1 - data[name + '_purity']

data[['index', 'part'] + [key for key in data if key.endswith(
    ('_purity', '_recall', '_iou', '_false_share'))]].to_csv(path.with_name('metrics.csv'), index=False)
print('Missing purity', data.filter(regex='_purity$').isna().sum().to_dict())
outside0, outside1 = counts('outside0'), counts('outside1')
assert (outside0.tp + outside0.fn).loc[switched].equals(
    (outside1.tp + outside1.fn).loc[switched])


def summarize(label, mask, threshold):
    selected = switched & mask
    only = counts('original')
    only.loc[selected] = counts('top3').loc[selected]
    a, b = outside0[selected], outside1[selected]
    # Changes in TP or FP count exclude both seed regions.
    return dict(group=label, threshold=threshold, n=int(mask.sum()),
                improved=int(selected.sum()), over5=int((data.top3_gain[mask] > .05).sum()),
                mean_gain=100 * data.top3_gain[mask].mean(),
                macro_gain=class_iou(only).mean() - classes.loc['macro', 'original'],
                no_remaining_gt=int(((a.tp+a.fn) == 0).sum()),
                more_outside_tp=int((b.tp > a.tp).sum()),
                fewer_outside_fp=int((b.fp < a.fp).sum()),
                outside_counts_changed=int(((b.tp != a.tp) | (b.fp != a.fp)).sum()),
                outside_net_gain=int(((b.tp >= a.tp) & (b.fp <= a.fp)
                                      & ((b.tp > a.tp) | (b.fp < a.fp))).sum()))


rows = []
for threshold in [.7, .8, .9]:
    purity = data.seed0_purity
    groups = {
        'eligible': eligible,
        'zero': eligible & (purity == 0),
        'mixed': eligible & (purity > 0) & (purity < threshold),
        'high': eligible & (purity >= threshold),
        'both_high': eligible & (purity >= threshold) & (data.seed1_purity >= threshold),
        'zero_to_hit': eligible & (purity == 0) & (data.seed1_purity > 0),
    }
    for name, mask in groups.items():
        rows.append(summarize(name, mask, threshold))
groups = pd.DataFrame(rows)
groups.to_csv(path.with_name('groups.csv'), index=False)
print(groups[groups.threshold == .8].to_string(index=False))
