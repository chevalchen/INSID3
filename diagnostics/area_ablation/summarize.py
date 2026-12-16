"""Recompute EXP-001 area ablation tables from paired counts (standard library)."""
import csv
import sys
from collections import defaultdict
from pathlib import Path

GROUPS = [f'E{i}' for i in range(7)]
KEYS = ('tp', 'fp', 'fn')
REF = Path(__file__).resolve().parents[1] / 'results'


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def save(path, rows):
    with path.open('x', newline='') as out:
        writer = csv.DictWriter(out, rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def counts(row, name):
    return tuple(int(row[f'{name}_{key}']) for key in KEYS)


def iou(values):
    return values[0] / max(1, sum(values))


def compare(a, b):
    diff = a[0] * max(1, sum(b)) - b[0] * max(1, sum(a))
    return (diff > 0) - (diff < 0)


def summarize(src):
    rows, baseline = read(src), read(REF / 'paired.csv')
    assert len(rows) == len(baseline) == 2500
    parts = defaultdict(list)
    for i, (row, old) in enumerate(zip(rows, baseline)):
        assert int(row['index']) == i and row['part'] == old['part']
        c = [counts(row, g) for g in GROUPS]
        assert c[0] == counts(old, 'C')
        assert all(min(x) >= 0 and x[0]+x[2] == c[0][0]+c[0][2] for x in c)
        # Relaxing weights cannot remove predicted pixels.
        for j, k in zip([1, 0, 3, 4, 5, 6], [0, 3, 4, 5, 6, 2]):
            assert c[j][0] <= c[k][0] and c[j][1] <= c[k][1]
        n = int(row['candidates'])
        if n == 0:
            assert len(set(c)) == 1
        for j, limit in [(0, 1), (3, 2), (4, 3), (5, 5)]:
            if n <= limit:
                assert c[j] == c[6]
        parts[row['part']].append(c)
    assert len(parts) == 31
    classes, summary = [], []
    for j, group in enumerate(GROUPS):
        totals, changes = [], []
        for part, pairs in sorted(parts.items()):
            total = tuple(map(sum, zip(*(c[j] for c in pairs))))
            orig = tuple(map(sum, zip(*(c[0] for c in pairs))))
            totals.append(total)
            changes.append(compare(total, orig))
            classes.append(dict(group=group, part=part, n=len(pairs),
                                **dict(zip(KEYS, total)), iou_pct=round(100*iou(total), 6),
                                delta_pp=round(100*(iou(total)-iou(orig)), 6)))
        tp, fp, fn = map(sum, zip(*totals))
        macro = 100 * sum(map(iou, totals)) / len(parts)
        if j == 0:
            reference = macro
        episodes = [compare(c[j], c[0]) for pairs in parts.values() for c in pairs]
        summary.append(dict(group=group, class_miou_pct=round(macro, 6),
                            delta_pp=round(macro-reference, 6),
                            micro_precision_pct=round(100*tp/(tp+fp), 6),
                            micro_recall_pct=round(100*tp/(tp+fn), 6),
                            classes_up=changes.count(1), classes_down=changes.count(-1),
                            pairs_up=episodes.count(1), pairs_equal=episodes.count(0),
                            pairs_down=episodes.count(-1)))
    save(src.with_name('classes.csv'), classes)
    save(src.with_name('summary.csv'), summary)


if __name__ == '__main__':
    summarize(Path(sys.argv[1]))
