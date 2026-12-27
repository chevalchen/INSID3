#!/usr/bin/env python3
"""EXP-007c: Full Fold 0 (animals, 2500) & Fold 1 (indoor, 959) evaluation (Pre-CRF & Official Post-CRF).

Evaluates the locked 8-method Direction 2 ablation ladder under exact official INSID3 protocol
(1024x1024, frozen DINOv3 ViT-L/16, seed=0, 1-shot, official GPU Frank-Wolfe CRF at 640x640).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform
from sklearn.cluster._agglomerative import _hc_cut
import torch
import torch.nn.functional as F

METHODS = (
    "insid3_orig",
    "deb_tau80_ident",
    "deb_tau80_ident_m12",
    "deb_tau80_nocent_ww015_rel30",
    "deb_tau80_bgc05_ww015_rel30",
    "deb_tau80_qbg10_ww015_cm_only",
    "deb_tau80_qbg05_ww015_m12",
    "deb_tau80_qbg05_ww040_m12",
)

CONFIG_NAMES = [f"{m}__pre" for m in METHODS] + [f"{m}__crf" for m in METHODS]
assert len(CONFIG_NAMES) == 16


def cluster_prototypes_tensor(feats_gpu: torch.Tensor, lbl_t: torch.Tensor, k: int) -> torch.Tensor:
    out = torch.zeros((k, feats_gpu.shape[1]), device=feats_gpu.device, dtype=torch.float32)
    out.index_add_(0, lbl_t, feats_gpu)
    counts = torch.bincount(lbl_t, minlength=k).clamp_min(1).float().unsqueeze(1)
    return F.normalize(out / counts, p=2, dim=1)


def agglom_cut_tau(feats_gpu: torch.Tensor, tau: float) -> tuple[np.ndarray, int]:
    sim = (feats_gpu @ feats_gpu.T).clamp(-1.0, 1.0)
    dist_mat = (1.0 - sim).cpu().numpy()
    np.fill_diagonal(dist_mat, 0.0)
    condensed = np.clip(squareform(dist_mat, checks=False), 0.0, 2.0)
    z = linkage(condensed, method="average")
    ch = z[:, :2].astype(np.int64)
    dists = z[:, 2].astype(np.float64)
    k = int(np.count_nonzero(dists >= (1.0 - tau))) + 1
    k = min(max(k, 1), feats_gpu.shape[0])
    labels = np.zeros(feats_gpu.shape[0], dtype=np.int64) if k <= 1 else _hc_cut(k, ch, feats_gpu.shape[0]).astype(np.int64)
    return labels, k


def zca_matrix(evals: torch.Tensor, evecs: torch.Tensor, alpha: float) -> torch.Tensor:
    ev = evals.clamp_min(0.0)
    s1 = ev[-1].clamp_min(1e-6)
    return (evecs * (ev + alpha * s1).rsqrt().unsqueeze(0)) @ evecs.T


def prepare_signals(sup_f: torch.Tensor, qry_f: torch.Tensor, mask_s_flat: torch.Tensor) -> dict:
    if int(mask_s_flat.sum().item()) == 0:
        empty = torch.zeros(4096, device=qry_f.device, dtype=torch.bool)
        return {"empty": True, "ref_proto": None, "fg_sim": torch.zeros(4096, device=qry_f.device), "cm_flat": empty}
    ref_proto = F.normalize(sup_f[mask_s_flat].mean(dim=0, keepdim=True), p=2, dim=1).squeeze(0)
    fg_sim = qry_f @ ref_proto
    fwd = fg_sim > 0.0
    if not fwd.any():
        fwd = fg_sim > torch.quantile(fg_sim, 0.9)
    best_idx = (qry_f @ sup_f.T).argmax(dim=1)
    bwd = mask_s_flat[best_idx]
    return {"empty": False, "ref_proto": ref_proto, "fg_sim": fg_sim, "cm_flat": fwd & bwd}


def seed_and_aggregate(
    sig: dict,
    qry_f: torch.Tensor,
    intra_f: torch.Tensor,
    lbl_t: torch.Tensor,
    k: int,
    mth: float = 0.2,
    relative: bool = False,
    cm_override: torch.Tensor | None = None,
) -> torch.Tensor:
    cm_flat = sig["cm_flat"] if cm_override is None else cm_override
    if sig["empty"] or not cm_flat.any():
        return cm_flat.reshape(64, 64)
    counts_all = torch.bincount(lbl_t, minlength=k).float().clamp_min(1.0)
    counts_cand = torch.bincount(lbl_t[cm_flat], minlength=k).float()
    matched = counts_cand > 0
    if not matched.any():
        return cm_flat.reshape(64, 64)

    area_weights = counts_cand / counts_all
    cluster_protos = cluster_prototypes_tensor(qry_f, lbl_t, k)
    cross_proto = cluster_protos @ sig["ref_proto"]
    seed_id = int(torch.where(matched, cross_proto, torch.full_like(cross_proto, -1e9)).argmax().item())

    intra_protos = cluster_prototypes_tensor(intra_f, lbl_t, k)
    intra_sim = intra_protos @ intra_protos[seed_id]

    cross_sum = torch.zeros(k, device=qry_f.device, dtype=torch.float32)
    cross_sum.index_add_(0, lbl_t, sig["fg_sim"])
    cross_sim = cross_sum / counts_all

    if relative:
        sv = float(cross_sim[seed_id].item())
        cross_eff = cross_sim / sv if sv > 1e-4 else torch.zeros_like(cross_sim)
    else:
        cross_eff = cross_sim

    combined = cross_eff * intra_sim
    area_weights[seed_id] = 1.0
    combined = combined * area_weights
    return (combined > mth)[lbl_t].reshape(64, 64)


def run_8_methods(
    sup_deb: torch.Tensor,
    qry_raw: torch.Tensor,
    qry_deb: torch.Tensor,
    mask_s_flat: torch.Tensor,
    lbl_tau60: torch.Tensor,
    k_tau60: int,
    lbl_deb80: torch.Tensor,
    k_deb80: int,
) -> list[torch.Tensor]:
    """Compute all 8 binary 64x64 prediction grids for one episode."""
    n_fg = int(mask_s_flat.sum().item())
    n_bg = int((~mask_s_flat).sum().item())
    degenerate = (n_fg == 0) or (n_bg == 0)

    sig_id = prepare_signals(sup_deb, qry_deb, mask_s_flat)
    if degenerate:
        ops = {k: (sup_deb, qry_deb) for k in ("nocent_ww015", "bgc05_ww015", "qbg10_ww015", "qbg05_ww015", "qbg05_ww040")}
        sigs = {k: sig_id for k in ops}
    else:
        fg = sup_deb[mask_s_flat]
        bg = sup_deb[~mask_s_flat]
        fg_c = fg - fg.mean(dim=0, keepdim=True)
        bg_c = bg - bg.mean(dim=0, keepdim=True)
        cov_w = (fg_c.T @ fg_c + bg_c.T @ bg_c) / float(sup_deb.shape[0])
        evals_w, evecs_w = torch.linalg.eigh(cov_w)
        W015 = zca_matrix(evals_w, evecs_w, 0.15)
        W040 = zca_matrix(evals_w, evecs_w, 0.40)

        mu_r_bg = bg.mean(dim=0, keepdim=True)
        q_bg_mask = ~sig_id["cm_flat"]
        mu_t_bg = qry_deb[q_bg_mask].mean(dim=0, keepdim=True) if q_bg_mask.any() else mu_r_bg

        ops = {
            "nocent_ww015": (F.normalize(sup_deb @ W015, p=2, dim=1), F.normalize(qry_deb @ W015, p=2, dim=1)),
            "bgc05_ww015": (
                F.normalize((sup_deb - 0.5 * mu_r_bg) @ W015, p=2, dim=1),
                F.normalize((qry_deb - 0.5 * mu_r_bg) @ W015, p=2, dim=1),
            ),
            "qbg10_ww015": (
                F.normalize((sup_deb - mu_r_bg) @ W015, p=2, dim=1),
                F.normalize((qry_deb - mu_t_bg) @ W015, p=2, dim=1),
            ),
            "qbg05_ww015": (
                F.normalize((sup_deb - 0.5 * mu_r_bg) @ W015, p=2, dim=1),
                F.normalize((qry_deb - 0.5 * mu_t_bg) @ W015, p=2, dim=1),
            ),
            "qbg05_ww040": (
                F.normalize((sup_deb - 0.5 * mu_r_bg) @ W040, p=2, dim=1),
                F.normalize((qry_deb - 0.5 * mu_t_bg) @ W040, p=2, dim=1),
            ),
        }
        sigs = {k: prepare_signals(v[0], v[1], mask_s_flat) for k, v in ops.items()}

    return [
        seed_and_aggregate(sig_id, qry_deb, qry_raw, lbl_tau60, k_tau60, 0.20, False),
        seed_and_aggregate(sig_id, qry_deb, qry_raw, lbl_deb80, k_deb80, 0.20, False),
        seed_and_aggregate(sig_id, qry_deb, qry_raw, lbl_deb80, k_deb80, 0.12, False),
        seed_and_aggregate(sigs["nocent_ww015"], ops["nocent_ww015"][1], qry_raw, lbl_deb80, k_deb80, 0.30, True),
        seed_and_aggregate(sigs["bgc05_ww015"], ops["bgc05_ww015"][1], qry_raw, lbl_deb80, k_deb80, 0.30, True),
        seed_and_aggregate(sig_id, qry_deb, qry_raw, lbl_deb80, k_deb80, 0.20, False, cm_override=sigs["qbg10_ww015"]["cm_flat"]),
        seed_and_aggregate(sigs["qbg05_ww015"], ops["qbg05_ww015"][1], qry_raw, lbl_deb80, k_deb80, 0.12, False),
        seed_and_aggregate(sigs["qbg05_ww040"], ops["qbg05_ww040"][1], qry_raw, lbl_deb80, k_deb80, 0.12, False),
    ]


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, required=True, choices=[0, 1])
    parser.add_argument("--exp-root", type=Path, default=Path("/data6/chensq/UFSAM2/insid3_round1"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--lo", type=int, default=0)
    parser.add_argument("--hi", type=int, default=2500)
    args = parser.parse_args()

    exp_root = args.exp_root.resolve()
    out_dir = args.out_dir.resolve()
    rows_dir = out_dir / f"rows_fold{args.fold}"
    rows_dir.mkdir(parents=True, exist_ok=True)

    repo = exp_root / "area_e08b4be_01"
    sys.path.insert(0, str(repo))
    from models.insid3 import INSID3
    from utils.data import downsample_mask, load_image, load_mask
    from utils.refinement import crf_refine, init_crf, upsample_mask

    # Deterministic/TF32 flags matching official INSID3 BEFORE building positional basis
    weight = exp_root / "attribution_3bba82b_01/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"
    assert weight.is_file() and weight.stat().st_size > 1_000_000_000
    torch.set_num_threads(2)
    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.hub.set_dir(str(exp_root / "hub"))
    enc = torch.hub.load(str(exp_root / "dinov3"), "dinov3_vitl16", source="local", weights=str(weight))
    model = INSID3(enc, resize_to_orig_size=False, mask_refiner="bilinear").cuda().eval()
    crf_mod, band_px, p_core = init_crf(640, "cuda")

    if args.fold == 0:
        manifest_bytes = (exp_root / "insid3_run01/full/manifest.jsonl").read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(manifest_bytes).hexdigest() == "a2e8b06d999bf007ce2660d77cd36f528a278c7676a2e3b38bd693ffb7908456"
        n_total = 2500
        snap003 = {int(f.stem): f for f in (exp_root / "exp003_tree_01").glob("*/snap/*.npz")}
        exp005_dir = exp_root / "exp005_deep_01"
        with np.load(exp005_dir / "counts2500.zip", allow_pickle=False) as c5:
            groups5 = list(c5["groups"])
        idx5_tau60 = groups5.index("tau60")
        idx5_deb80 = groups5.index("deb_tau80")
    else:
        n_total = 959
        fold1_snaps = out_dir / "fold1_snaps"

    hi = min(args.hi, n_total)
    start = time.time()
    done = 0
    for i in range(args.lo, hi):
        row_path = rows_dir / f"{i:04}.npz"
        if row_path.exists():
            done += 1
            continue

        if args.fold == 0:
            feat5 = torch.load(exp005_dir / f"features/{i:04}.pt", map_location="cpu", weights_only=False)
            qry_raw = F.normalize(feat5["raw"].cuda()[0].flatten(1).T.float(), p=2, dim=1)
            qry_deb = F.normalize(feat5["deb"].cuda()[0].flatten(1).T.float(), p=2, dim=1)
            ref5 = feat5["ref"].cuda().float()
            with np.load(exp005_dir / f"rows/{i:04}.npz") as r5:
                z_tau60 = r5["z"][idx5_tau60]
                z_deb80 = r5["z"][idx5_deb80]
            with np.load(snap003[i]) as s3:
                sup_img = Image.fromarray(s3["support"])
                qry_img = Image.fromarray(s3["query"])
                sup_mask_np = s3["supmask"].astype(np.uint8)
                gt_packed = s3["gt"]

            sup_tensor, _ = load_image(sup_img, model._transform, "cuda")
            qry_tensor, _ = load_image(qry_img, model._transform, "cuda")
            sup_fmap = model._extract_features(sup_tensor.unsqueeze(0))
            sup_fmap_norm = F.normalize(sup_fmap, p=2, dim=2)
            sup_deb_map = model._debias_features(sup_fmap_norm)[:, 0]
            sup_deb = F.normalize(sup_deb_map[0].flatten(1).T.float(), p=2, dim=1)

            sup_mask_t = load_mask(torch.from_numpy(sup_mask_np).float(), 1024, "cuda").unsqueeze(1)
            mask_s = downsample_mask(sup_mask_t, 64, 64).squeeze()
            mask_s_flat = mask_s.reshape(-1).bool()
            if int(mask_s_flat.sum().item()) > 0:
                p_chk = F.normalize(sup_deb[mask_s_flat].mean(dim=0, keepdim=True), p=2, dim=1).squeeze(0)
                assert float((p_chk * ref5.squeeze(1)).sum().item()) > 0.9999

            lbl_tau60 = torch.as_tensor(z_tau60, device="cuda", dtype=torch.long)
            k_tau60 = int(z_tau60.max()) + 1
            lbl_deb80 = torch.as_tensor(z_deb80, device="cuda", dtype=torch.long)
            k_deb80 = int(z_deb80.max()) + 1
        else:
            with np.load(fold1_snaps / f"{i:04}.npz") as s1:
                sup_img = Image.fromarray(s1["support"])
                qry_img = Image.fromarray(s1["query"])
                sup_mask_np = s1["supmask"].astype(np.uint8)
                gt_packed = s1["gt"]

            sup_tensor, _ = load_image(sup_img, model._transform, "cuda")
            qry_tensor, _ = load_image(qry_img, model._transform, "cuda")
            imgs = torch.cat([sup_tensor, qry_tensor], dim=0).unsqueeze(0)  # (1, 2, 3, 1024, 1024)
            fmaps = model._extract_features(imgs)
            fmaps_norm = F.normalize(fmaps, p=2, dim=2)
            fmaps_deb = model._debias_features(fmaps_norm)

            qry_raw = F.normalize(fmaps_norm[0, 1].flatten(1).T.float(), p=2, dim=1)
            sup_deb = F.normalize(fmaps_deb[0, 0].flatten(1).T.float(), p=2, dim=1)
            qry_deb = F.normalize(fmaps_deb[0, 1].flatten(1).T.float(), p=2, dim=1)

            sup_mask_t = load_mask(torch.from_numpy(sup_mask_np).float(), 1024, "cuda").unsqueeze(1)
            mask_s = downsample_mask(sup_mask_t, 64, 64).squeeze()
            mask_s_flat = mask_s.reshape(-1).bool()

            z_tau60, k_tau60 = agglom_cut_tau(qry_raw, 0.60)
            z_deb80, k_deb80 = agglom_cut_tau(qry_deb, 0.80)
            lbl_tau60 = torch.as_tensor(z_tau60, device="cuda", dtype=torch.long)
            lbl_deb80 = torch.as_tensor(z_deb80, device="cuda", dtype=torch.long)

        gt_1024 = torch.as_tensor(np.unpackbits(gt_packed).reshape(1024, 1024), device="cuda").bool()

        grids_64 = run_8_methods(sup_deb, qry_raw, qry_deb, mask_s_flat, lbl_tau60, k_tau60, lbl_deb80, k_deb80)

        # Pre-CRF 1024x1024 & Official GPU CRF (640x640 -> 1024x1024)
        tgt_image_crf = F.interpolate(qry_tensor, size=(640, 640), mode="bilinear", align_corners=False)
        preds_pre = [upsample_mask(g, 1024, 1024) for g in grids_64]
        preds_crf = []
        for g in grids_64:
            if not g.any():
                preds_crf.append(torch.zeros((1024, 1024), device="cuda", dtype=torch.bool))
            elif g.all():
                preds_crf.append(torch.ones((1024, 1024), device="cuda", dtype=torch.bool))
            else:
                m640 = upsample_mask(g, 640, 640)
                m640_crf = crf_refine(crf_mod, band_px, p_core, tgt_image_crf, m640)
                preds_crf.append(upsample_mask(m640_crf, 1024, 1024))

        all_preds = torch.stack(preds_pre + preds_crf)  # (16, 1024, 1024)
        tp = (all_preds & gt_1024).sum((1, 2), dtype=torch.int32)
        fp = (all_preds & ~gt_1024).sum((1, 2), dtype=torch.int32)
        fn = (~all_preds & gt_1024).sum((1, 2), dtype=torch.int32)
        counts = torch.stack([tp, fp, fn], dim=1).cpu().numpy()

        tmp = row_path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(
                f,
                index=np.int32(i),
                counts=counts.astype(np.int32),
                k_tau60=np.int16(k_tau60),
                k_deb80=np.int16(k_deb80),
            )
        tmp.replace(row_path)

        done += 1
        if done <= 3 or done % 50 == 0 or i == hi - 1:
            elapsed = time.time() - start
            rate = done / max(elapsed, 1e-6)
            print(
                f"[fold{args.fold} {args.lo}:{hi}] i={i:04d} done={done}/{hi - args.lo} "
                f"elapsed={elapsed:.1f}s ({rate:.2f} ep/s) K=({k_tau60},{k_deb80})",
                flush=True,
            )


if __name__ == "__main__":
    main()
