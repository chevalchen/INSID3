#!/usr/bin/env python3
"""Materialize PASCAL-Part fold 2 or 3, 2500 episodes each, 1-shot, seed 0."""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold",type=int,choices=[2,3],required=True)
    parser.add_argument("--data-root", type=str, default="/data6/chensq/datasets")
    parser.add_argument("--repo", type=Path, default=Path("/data6/chensq/INSID3"))
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    sys.path.insert(0, str(args.repo))
    from datasets.pascal_part import DatasetPASCALPart

    snap_dir = args.out_dir / f"fold{args.fold}_snaps"
    manifest_path = args.out_dir / f"fold{args.fold}_manifest.jsonl"
    if manifest_path.exists() and len(list(snap_dir.glob("*.npz"))) == 2500:
        print("PASCAL-Part snapshots already materialized (2500/2500).", flush=True)
        return

    snap_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)

    ds = DatasetPASCALPart(args.data_root, fold=args.fold, shot=1, box_crop=True)
    assert len(ds) == 2500, len(ds)
    assert ds.nclass == {2:5,3:16}[args.fold], ds.nclass

    meta_capture: dict = {}

    def tracer(frame, event, result):
        if event == "return" and frame.f_code.co_name == "sample_episode":
            v = frame.f_locals
            if "query_img_id" in v and "support_img_ids" in v:
                meta_capture["query"] = str(v["query_img_id"])
                meta_capture["support"] = str(v["support_img_ids"][0])
                meta_capture["query_box"] = [int(x) for x in v["query_obj_box"]]
                meta_capture["support_box"] = [int(x) for x in v["support_boxes"][0]]

    lines = []
    for i in range(len(ds)):
        meta_capture.clear()
        sys.setprofile(tracer)
        try:
            batch = ds[i]
        finally:
            sys.setprofile(None)

        cid = int(batch["class_id"])
        part = ds.cat_part_name[cid]
        q_img = np.asarray(batch["tgt_img"], dtype=np.uint8)
        s_img = np.asarray(batch["ref_imgs"][0], dtype=np.uint8)
        s_mask = (batch["ref_masks"][0].numpy() > 0.5).astype(np.uint8)
        gt_1024 = (
            F.interpolate(batch["tgt_mask"][None, None].float(), size=(1024, 1024), mode="nearest")[0, 0] > 0.5
        ).numpy()

        tmp = snap_dir / f"{i:04}.tmp"
        with tmp.open("wb") as f:
            np.savez_compressed(
                f,
                index=np.int32(i),
                class_id=np.int32(cid),
                query=q_img,
                support=s_img,
                supmask=s_mask,
                gt=np.packbits(gt_1024.ravel()),
            )
        tmp.replace(snap_dir / f"{i:04}.npz")

        rec = dict(index=i, seed=0, fold=args.fold, class_id=cid, part=part, **meta_capture)
        lines.append(json.dumps(rec))

    manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Materialized PASCAL-Part: {len(lines)} episodes, classes={ds.cat_part_name}", flush=True)


if __name__ == "__main__":
    main()
