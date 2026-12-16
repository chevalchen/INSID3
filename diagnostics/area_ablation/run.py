"""EXP-001: replay each original clustering once for all fixed-center rules."""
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


def masks(model, dataset, old, pair):
    captured = {}

    def capture(frame, event, result):
        if event != 'return':
            return
        v = frame.f_locals
        if frame.f_code.co_name == 'sample_episode':
            assert pair['query'] == str(v['query_img_id'])
            assert pair['support'] == str(v['support_img_ids'][0])
            assert pair['query_box'] == v['query_obj_box']
            assert pair['support_box'] == v['support_boxes'][0]
        if frame.f_code.co_name == '_seed_and_aggregate':
            captured.update(v)

    grid = torch.as_tensor(old['labels'], device='cuda', dtype=torch.long)
    with patch('models.insid3.agglomerative_clustering', return_value=grid.flatten()):
        sys.setprofile(capture)
        try:
            b = dataset[pair['index']]
            model.set_reference(b['ref_imgs'][0], b['ref_masks'][0])
            model.set_target(b['tgt_img'])
            original = model.segment()
        finally:
            sys.setprofile(None)
    assert np.array_equal(np.packbits(original.cpu().numpy()), old['pre'])
    v = captured
    ids = old['candidates']
    if not len(ids):
        assert 'matched_ids' not in v
        return b, [original] * 7
    assert np.array_equal(v['matched_ids'].cpu().numpy(), ids)
    scores = v['cross_sim_matched'].float().cpu().numpy()
    assert np.array_equal(scores, old['scores'])
    order = v['matched_ids'][torch.argsort(v['cross_sim_matched'], descending=True, stable=True)]
    assert int(order[0]) == int(old['seed']) == v['seed_id']
    area = torch.zeros_like(v['area_weights'])
    area[v['matched_ids']] = v['n_pixels'].float()
    area /= v['all_areas']
    product = v['cross_sim'] * v['intra_sim']
    valid = grid >= 0
    predictions = []
    for k in (1, 0, None, 2, 3, 5, len(ids)):
        weight = area.clone()
        if k is None:
            weight.fill_(1)
        else:
            weight[order[:k]] = 1
        score = product.clone()
        score *= weight
        raw = torch.zeros_like(valid)
        raw[valid] = score[grid[valid]] > model.merge_threshold
        predictions.append(upsample_mask(raw, *original.shape))
    assert torch.equal(original, predictions[0])
    return b, predictions


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('workspace', type=Path)
    parser.add_argument('weight', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    base = args.workspace.resolve()
    ref = repo / 'diagnostics/results'
    cache = base / 'insid3_run01/full'
    manifest = (ref / 'manifest.jsonl').read_text()
    assert manifest == (cache / 'manifest.jsonl').read_text()
    pairs = [json.loads(s) for s in manifest.splitlines()]
    previous = list(csv.DictReader((ref / 'paired.csv').open()))
    hashes = dict(line.split()[::-1] for line in (ref / 'arrays.sha256').read_text().splitlines())
    with args.weight.open('rb') as f:
        digest = hashlib.sha256()
        for chunk in iter(lambda: f.read(2**20), b''):
            digest.update(chunk)
    assert digest.hexdigest() in (repo / 'diagnostics/environment.md').read_text()
    torch.set_num_threads(2)
    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    ds = DatasetPASCALPart('/data6/chensq/datasets', 0, 1)
    assert len(ds) == len(pairs) == len(previous) == 2500
    torch.hub.set_dir(str(base / 'hub'))
    enc = torch.hub.load(str(base / 'dinov3'), 'dinov3_vitl16', source='local',
                         weights=str(args.weight.resolve()))
    model = INSID3(enc, resize_to_orig_size=False, mask_refiner='bilinear').cuda().eval()
    assert model.merge_threshold == 0.2
    start = time.monotonic()
    with args.output.open('x', newline='') as out:
        for i, pair in enumerate(pairs):
            assert i == pair['index'] == int(previous[i]['index'])
            path = cache / f'{i:04}.npz'
            assert hashlib.sha256(path.read_bytes()).hexdigest() == hashes[path.name]
            with np.load(path) as old:
                row = dict(index=i, part=pair['part'], candidates=len(old['candidates']))
                batch, preds = masks(model, ds, old, pair)
                y = F.interpolate(batch['tgt_mask'][None, None], size=preds[0].shape,
                                  mode='nearest')[0, 0].bool().cuda()
                assert np.array_equal(np.packbits(y.cpu().numpy()), old['gt'])
            target = int(y.sum())
            for j, pred in enumerate(preds):
                tp = int((pred & y).sum())
                counts = tp, int(pred.sum()) - tp, target - tp
                for key, value in zip(('tp', 'fp', 'fn'), counts):
                    if j == 0:
                        assert value == int(previous[i]['C_' + key])
                    row[f'E{j}_{key}'] = value
            if i == 0:
                writer = csv.DictWriter(out, row.keys(), lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
            if i in (0, 7) or (i+1) % 100 == 0:
                out.flush()
                print(i+1, round(time.monotonic()-start, 1), flush=True)
    print('verified', len(pairs), 'peak bytes', torch.cuda.max_memory_allocated())


if __name__ == '__main__':
    main()
