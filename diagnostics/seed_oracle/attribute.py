"""Separate seed localization, center choice and area overrides on frozen EXP-001."""
import argparse
import csv
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

repo = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo))
from datasets.pascal_part import DatasetPASCALPart
from models.insid3 import INSID3
from utils.refinement import upsample_mask


def counts(mask, truth):
    tp = int((mask & truth).sum())
    return tp, int(mask.sum()) - tp, int(truth.sum()) - tp


def measure_seed(labels, hits, seed):
    region = labels == seed
    tp = int(hits[region].sum())
    return tp, int(region.sum()) * 256 - tp, int(hits.sum()) - tp


def seed_only(cache, rows, output):
    hashes = dict(line.split()[::-1] for line in
                  (repo / 'diagnostics/results/arrays.sha256').read_text().splitlines())
    with output.open('x', newline='') as out:
        for i, row in enumerate(rows):
            path = cache / f'{i:04}.npz'
            assert int(row['index']) == i
            assert hashlib.sha256(path.read_bytes()).hexdigest() == hashes[path.name]
            with np.load(path) as old:
                hits = np.unpackbits(old['gt']).reshape(64,16,64,16).sum((1,3), dtype=np.int64)
                assert int(old['seed']) == int(row['original_seed'])
                assert hits.sum() == int(row['original_tp']) + int(row['original_fn'])
                for j, key in enumerate(('original_seed','top3_seed')):
                    record(row, f'seed{j}', measure_seed(old['labels'], hits, int(row[key])))
            if i == 0:
                writer = csv.DictWriter(out, row.keys())
                writer.writeheader()
            writer.writerow(row)
    print('verified cache', len(rows))


def record(row, name, values):
    for key, value in zip(('tp', 'fp', 'fn'), values):
        row[f'{name}_{key}'] = value


def replay(model, batch, labels, old, seeds, row, hits):
    captured = {}

    def capture(frame, event, result):
        if event == 'return' and frame.f_code.co_name == '_seed_and_aggregate':
            captured.update(frame.f_locals)

    model.set_reference(batch['ref_imgs'][0], batch['ref_masks'][0])
    model.set_target(batch['tgt_img'])
    grid = torch.as_tensor(labels, device='cuda', dtype=torch.long)
    with patch('models.insid3.agglomerative_clustering', return_value=grid.flatten()):
        sys.setprofile(capture)
        try:
            original = model.segment()
        finally:
            sys.setprofile(None)
    assert np.array_equal(np.packbits(original.cpu().numpy()), old['pre'])
    assert np.array_equal(captured['matched_ids'].cpu().numpy(), old['candidates'])
    assert np.array_equal(captured['cross_sim_matched'].cpu().numpy(), old['scores'])
    assert captured['seed_id'] == seeds[0]
    truth = F.interpolate(batch['tgt_mask'][None, None], size=original.shape,
                          mode='nearest')[0, 0].bool().cuda()
    assert np.array_equal(np.packbits(truth.cpu().numpy()), old['gt'])
    area = torch.zeros_like(captured['area_weights'])
    area[captured['matched_ids']] = captured['n_pixels'].float()
    area /= captured['all_areas']
    protos = captured['orig_protos']
    outside = ~np.isin(labels, seeds)
    for i, center in enumerate(seeds):
        intra = torch.einsum('c,kc->k', protos[center], protos)
        for j, override in enumerate(seeds):
            weights = area.clone()
            weights[override] = 1
            score = captured['cross_sim'] * intra * weights
            raw = score[grid] > model.merge_threshold
            mask = upsample_mask(raw, *original.shape)
            values = counts(mask, truth)
            if i == j:
                expected = 'original' if i == 0 else 'top3'
                assert values == tuple(int(row[f'{expected}_{k}']) for k in ('tp','fp','fn'))
                selected = raw.cpu().numpy() & outside
                tp = int(hits[selected].sum())
                record(row, f'outside{i}', (tp, int(selected.sum())*256-tp,
                                            int(hits[outside].sum())-tp))
            else:
                record(row, 'center' if i else 'weight', values)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('workspace', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--seed-only', action='store_true')
    parser.add_argument('--weight', type=Path)
    args = parser.parse_args()
    base = args.workspace.resolve()
    cache = base / 'insid3_run01/full'
    manifest = repo / 'diagnostics/results/manifest.jsonl'
    assert manifest.read_bytes() == (cache / 'manifest.jsonl').read_bytes()
    pairs = [json.loads(line) for line in manifest.read_text().splitlines()]
    rows = list(csv.DictReader(Path(__file__).with_name('results').joinpath('episodes.csv').open()))
    if args.seed_only:
        return seed_only(cache, rows, args.output)
    torch.set_num_threads(2)
    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    ds = DatasetPASCALPart('/data6/chensq/datasets', 0, 1)
    assert len(ds) == len(rows) == len(pairs) == 2500
    torch.hub.set_dir(str(base / 'hub'))
    weight = str(args.weight or '/data6/chensq/INSID3/pretrain/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth')
    enc = torch.hub.load(str(base / 'dinov3'), 'dinov3_vitl16', source='local', weights=weight)
    model = INSID3(enc, resize_to_orig_size=False, mask_refiner='bilinear').cuda().eval()
    start = time.monotonic()
    changed = 0
    with args.output.open('x', newline='') as out:
        for i, row in enumerate(rows):
            assert i == int(row['index']) == pairs[i]['index']
            assert all(row[k] == pairs[i][k] for k in ('part','query','support'))
            batch = ds[i]  # Keep the original sampling stream even for identical seeds.
            seeds = int(row['original_seed']), int(row['top3_seed'])
            with np.load(cache / f'{i:04}.npz') as old:
                assert seeds[0] == int(old['seed'])
                labels = old['labels']
                hits = np.unpackbits(old['gt']).reshape(64,16,64,16).sum((1,3), dtype=np.int64)
                for j, seed in enumerate(seeds):
                    record(row, f'seed{j}', measure_seed(labels, hits, seed))
                if seeds[0] != seeds[1]:
                    replay(model, batch, labels, old, seeds, row, hits)
                    changed += 1
                else:
                    for name in ('center','weight'):
                        record(row, name, [row['original_'+k] for k in ('tp','fp','fn')])
                    # Outside counts are needed for the switched pairs only.
                    for name in ('outside0','outside1'):
                        record(row, name, [None]*3)
            if i == 0:
                writer = csv.DictWriter(out, row.keys())
                writer.writeheader()
            writer.writerow(row)
            if i == 7 or (i+1) % 100 == 0:
                out.flush()
                print(i+1, changed, round(time.monotonic()-start, 1), flush=True)
    assert changed == 626
    print('verified', changed, 'peak bytes', torch.cuda.max_memory_allocated())


if __name__ == '__main__':
    main()
