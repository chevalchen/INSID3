#!/usr/bin/env python3
"""EXP-007: Support-Conditioned Dynamic Contextual Debiasing (full 2500 pairs).

Evaluates 16 closed-form contextual debiasing operators across:
  - Block 1A: fixed partitions (deb_tau80, tau60) + patch candidate & nn_top5 (64 configs)
  - Block 1B: scale (mth=0.10) and intra-space (intra_ctx) controls on deb_tau80 (14 configs)
  - Block 2A/2B: 5 query trees (deb_tree + 4 rebuilt dynamic trees) at matched K={20,45,75}
                 measuring A_cluster oracle, C-only (E0_ident), and C+M (E0_self_m20/m10) (54 configs)
  - Block 2C: 4 rebuilt dynamic trees at fixed cosine thresholds tau={0.35,0.50,0.65} (24 configs)
Total: 156 configs, zero query label leakage, frozen DINOv3 ViT-L/16.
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

OPERATORS = (
    "ident",
    "sup_center",
    "img_center",
    "ctx_proj_1",
    "ctx_proj_4",
    "ctx_proj_16",
    "bg_proj_4",
    "prot_proj_4",
    "prot_proj_16",
    "w_sup_005",
    "w_sup_015",
    "w_sup_040",
    "w_sup_015_imgc",
    "w_within_015",
    "w_within_015_imgc",
    "w_self_015",
)

CTRL_OPS = (
    "ident",
    "img_center",
    "bg_proj_4",
    "prot_proj_4",
    "w_sup_015_imgc",
    "w_within_015_imgc",
    "w_self_015",
)

NEW_TREES = (
    ("T_prot4", "prot_proj_4"),
    ("T_wsup", "w_sup_015_imgc"),
    ("T_wwithin", "w_within_015_imgc"),
    ("T_wself", "w_self_015"),
)

MATCHED_KS = (20, 45, 75)
FIXED_TAUS = (0.35, 0.50, 0.65)


def build_config_names() -> list[str]:
    names: list[str] = []
    # Block 1A: 16 * 4 = 64
    for op in OPERATORS:
        names.append(f"op__{op}__deb80_e0")
        names.append(f"op__{op}__tau60_e0")
        names.append(f"op__{op}__patch_cand")
        names.append(f"op__{op}__patch_nn5")
    # Block 1B: 7 * 2 = 14
    for op in CTRL_OPS:
        names.append(f"ctrl__{op}__deb80_m10")
        names.append(f"ctrl__{op}__deb80_intractx")
    # Block 2A: cached deb_tree matched-K = 3 * 2 = 6
    for k in MATCHED_KS:
        names.append(f"tree__deb_tree__K{k}__oracle")
        names.append(f"tree__deb_tree__K{k}__E0_ident")
    # Block 2B: 4 new trees * 3 K * 4 = 48
    for tname, _ in NEW_TREES:
        for k in MATCHED_KS:
            names.append(f"tree__{tname}__K{k}__oracle")
            names.append(f"tree__{tname}__K{k}__E0_ident")
            names.append(f"tree__{tname}__K{k}__E0_self_m20")
            names.append(f"tree__{tname}__K{k}__E0_self_m10")
    # Block 2C: 4 new trees * 3 tau * 2 = 24
    for tname, _ in NEW_TREES:
        for tau in FIXED_TAUS:
            ts = f"tau{int(round(tau * 100)):02d}"
            names.append(f"tree__{tname}__{ts}__E0_ident")
            names.append(f"tree__{tname}__{ts}__E0_self_m20")
    return names


CONFIG_NAMES = build_config_names()
assert len(CONFIG_NAMES) == 156, len(CONFIG_NAMES)


def cluster_prototypes_tensor(feats_gpu: torch.Tensor, lbl_t: torch.Tensor, k: int) -> torch.Tensor:
    out = torch.zeros((k, feats_gpu.shape[1]), device=feats_gpu.device, dtype=torch.float32)
    out.index_add_(0, lbl_t, feats_gpu)
    counts = torch.bincount(lbl_t, minlength=k).clamp_min(1).float().unsqueeze(1)
    return F.normalize(out / counts, p=2, dim=1)


def build_agglom_tree(feats_gpu: torch.Tensor):
    n = feats_gpu.shape[0]
    sim = (feats_gpu @ feats_gpu.T).clamp(-1.0, 1.0)
    dist_mat = (1.0 - sim).cpu().numpy()
    np.fill_diagonal(dist_mat, 0.0)
    condensed = np.clip(squareform(dist_mat, checks=False), 0.0, 2.0)
    z = linkage(condensed, method="average")
    ch = z[:, :2].astype(np.int64)
    dists = z[:, 2].astype(np.float64)
    return ch, dists


def cut_k(ch: np.ndarray, n: int, k: int) -> np.ndarray:
    k = min(max(int(k), 1), n)
    if k <= 1:
        return np.zeros(n, dtype=np.int64)
    return _hc_cut(k, ch, n).astype(np.int64)


def cut_tau(ch: np.ndarray, dists: np.ndarray, n: int, tau: float) -> tuple[np.ndarray, int]:
    k = int(np.count_nonzero(dists >= (1.0 - tau))) + 1
    k = min(max(k, 1), n)
    return _hc_cut(k, ch, n).astype(np.int64), k


def zca_whitening_matrix(evals: torch.Tensor, evecs: torch.Tensor, alpha: float) -> torch.Tensor:
    evals_pos = evals.clamp_min(0.0)
    s1 = evals_pos[-1].clamp_min(1e-6)
    inv_sqrt = (evals_pos + alpha * s1).rsqrt()
    return (evecs * inv_sqrt.unsqueeze(0)) @ evecs.T


def compute_all_operators(
    sup_deb: torch.Tensor,
    qry_deb: torch.Tensor,
    mask_s_flat: torch.Tensor,
) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], bool]:
    """Compute all 16 contextual debiasing (sup_hat, qry_hat) pairs on GPU."""
    n_fg = int(mask_s_flat.sum().item())
    n_bg = int((~mask_s_flat).sum().item())
    degenerate = (n_fg == 0) or (n_bg == 0)
    if degenerate:
        return {op: (sup_deb, qry_deb) for op in OPERATORS}, True

    fg = sup_deb[mask_s_flat]
    bg = sup_deb[~mask_s_flat]
    n_all = float(sup_deb.shape[0])

    mu_r = sup_deb.mean(dim=0, keepdim=True)
    mu_t = qry_deb.mean(dim=0, keepdim=True)
    sup_c = sup_deb - mu_r
    qry_c_sup = qry_deb - mu_r
    qry_c_img = qry_deb - mu_t

    ops: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    ops["ident"] = (sup_deb, qry_deb)
    ops["sup_center"] = (F.normalize(sup_c, p=2, dim=1), F.normalize(qry_c_sup, p=2, dim=1))
    ops["img_center"] = (F.normalize(sup_c, p=2, dim=1), F.normalize(qry_c_img, p=2, dim=1))

    # 1. Uncentered support Gram eigendecomposition -> top-r dynamic context subspace
    _, evecs_gram = torch.linalg.eigh(sup_deb.T @ sup_deb)
    for r in (1, 4, 16):
        B = evecs_gram[:, -r:]
        ops[f"ctx_proj_{r}"] = (
            F.normalize(sup_deb - (sup_deb @ B) @ B.T, p=2, dim=1),
            F.normalize(qry_deb - (qry_deb @ B) @ B.T, p=2, dim=1),
        )

    # 2. Support non-foreground top-4 subspace projection
    _, evecs_bg = torch.linalg.eigh(bg.T @ bg)
    B_bg = evecs_bg[:, -4:]
    ops["bg_proj_4"] = (
        F.normalize(sup_deb - (sup_deb @ B_bg) @ B_bg.T, p=2, dim=1),
        F.normalize(qry_deb - (qry_deb @ B_bg) @ B_bg.T, p=2, dim=1),
    )

    # 3. Foreground-discriminant-protected dynamic context subspace projection
    delta = fg.mean(dim=0) - bg.mean(dim=0)
    delta_norm = delta.norm()
    if float(delta_norm.item()) > 1e-6:
        delta = delta / delta_norm
        sup_perp = sup_deb - (sup_deb @ delta).unsqueeze(1) * delta.unsqueeze(0)
        _, evecs_p = torch.linalg.eigh(sup_perp.T @ sup_perp)
        for r in (4, 16):
            B_p = evecs_p[:, -r:]
            # Explicit re-orthogonalization against delta for numerical exactness
            B_p = B_p - delta.unsqueeze(1) @ (delta.unsqueeze(0) @ B_p)
            B_p, _ = torch.linalg.qr(B_p, mode="reduced")
            ops[f"prot_proj_{r}"] = (
                F.normalize(sup_deb - (sup_deb @ B_p) @ B_p.T, p=2, dim=1),
                F.normalize(qry_deb - (qry_deb @ B_p) @ B_p.T, p=2, dim=1),
            )
    else:
        ops["prot_proj_4"] = ops["ctx_proj_4"]
        ops["prot_proj_16"] = ops["ctx_proj_16"]

    # 4. Support total covariance ZCA shrinkage whitening
    cov_r = (sup_c.T @ sup_c) / n_all
    evals_r, evecs_r = torch.linalg.eigh(cov_r)
    for alpha, tag in ((0.05, "005"), (0.15, "015"), (0.40, "040")):
        W_r = zca_whitening_matrix(evals_r, evecs_r, alpha)
        sup_w = F.normalize(sup_c @ W_r, p=2, dim=1)
        qry_w_sup = F.normalize(qry_c_sup @ W_r, p=2, dim=1)
        ops[f"w_sup_{tag}"] = (sup_w, qry_w_sup)
        if tag == "015":
            ops["w_sup_015_imgc"] = (sup_w, F.normalize(qry_c_img @ W_r, p=2, dim=1))

    # 5. Within-class support covariance ZCA shrinkage whitening (LDA metric)
    fg_c = fg - fg.mean(dim=0, keepdim=True)
    bg_c = bg - bg.mean(dim=0, keepdim=True)
    cov_w = (fg_c.T @ fg_c + bg_c.T @ bg_c) / n_all
    evals_w, evecs_w = torch.linalg.eigh(cov_w)
    W_w = zca_whitening_matrix(evals_w, evecs_w, 0.15)
    sup_ww = F.normalize(sup_c @ W_w, p=2, dim=1)
    ops["w_within_015"] = (sup_ww, F.normalize(qry_c_sup @ W_w, p=2, dim=1))
    ops["w_within_015_imgc"] = (sup_ww, F.normalize(qry_c_img @ W_w, p=2, dim=1))

    # 6. Per-image unsupervised self-ZCA whitening control
    cov_t = (qry_c_img.T @ qry_c_img) / n_all
    evals_t, evecs_t = torch.linalg.eigh(cov_t)
    W_t = zca_whitening_matrix(evals_t, evecs_t, 0.15)
    ops["w_self_015"] = (ops["w_sup_015"][0], F.normalize(qry_c_img @ W_t, p=2, dim=1))

    return ops, False


def prepare_op_signals(
    sup_f: torch.Tensor,
    qry_f: torch.Tensor,
    mask_s_flat: torch.Tensor,
    degenerate: bool,
) -> dict:
    """Precompute ref_proto, fg_sim, candidate_mask, and patch nn_top5 for one operator."""
    n_fg = int(mask_s_flat.sum().item())
    n_bg = int((~mask_s_flat).sum().item())
    if n_fg == 0:
        empty = torch.zeros(4096, device=qry_f.device, dtype=torch.bool)
        return {
            "empty": True,
            "ref_proto": None,
            "fg_sim": torch.zeros(4096, device=qry_f.device),
            "cm_flat": empty,
            "nn5_grid": empty.reshape(64, 64),
        }

    ref_proto = F.normalize(sup_f[mask_s_flat].mean(dim=0, keepdim=True), p=2, dim=1).squeeze(0)
    fg_sim = qry_f @ ref_proto
    fwd = fg_sim > 0.0
    if not fwd.any():
        fwd = fg_sim > torch.quantile(fg_sim, 0.9)

    sim_t2r = qry_f @ sup_f.T  # (4096, 4096)
    best_idx = sim_t2r.argmax(dim=1)
    bwd = mask_s_flat[best_idx]
    cm_flat = fwd & bwd

    if degenerate:
        nn5_grid = cm_flat.reshape(64, 64)
    else:
        k_fg = min(5, n_fg)
        k_bg = min(5, n_bg)
        s_fg = sim_t2r[:, mask_s_flat].topk(k_fg, dim=1).values.mean(dim=1)
        s_bg = sim_t2r[:, ~mask_s_flat].topk(k_bg, dim=1).values.mean(dim=1)
        delta_nn5 = s_fg - s_bg
        m_nn5 = delta_nn5 > 0.0
        if not m_nn5.any():
            m_nn5 = torch.zeros_like(m_nn5)
            m_nn5[int(delta_nn5.argmax().item())] = True
        nn5_grid = m_nn5.reshape(64, 64)

    return {
        "empty": False,
        "ref_proto": ref_proto,
        "fg_sim": fg_sim,
        "cm_flat": cm_flat,
        "nn5_grid": nn5_grid,
    }


def seed_and_aggregate(
    sig: dict,
    qry_f: torch.Tensor,
    intra_f: torch.Tensor,
    lbl_t: torch.Tensor,
    k: int,
    mth: float = 0.2,
    cm_override: torch.Tensor | None = None,
) -> torch.Tensor:
    """Vectorized exact INSID3 _seed_and_aggregate."""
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

    combined = cross_sim * intra_sim
    area_weights[seed_id] = 1.0
    combined = combined * area_weights

    sel = combined > mth
    return sel[lbl_t].reshape(64, 64)


def oracle_cluster_grid(lbl_t: torch.Tensor, k: int, gt_patch: torch.Tensor) -> torch.Tensor:
    """Exact optimal cluster subset maximizing patch-aggregated GT IoU (A_cluster)."""
    g_tot = float(gt_patch.sum().item())
    if g_tot <= 0.0:
        return torch.zeros((64, 64), device=lbl_t.device, dtype=torch.bool)
    counts = torch.bincount(lbl_t, minlength=k).float()
    area = counts * 256.0
    g_k = torch.zeros(k, device=lbl_t.device, dtype=torch.float32)
    g_k.index_add_(0, lbl_t, gt_patch)
    prec = g_k / area.clamp_min(1.0)
    order = torch.argsort(prec, descending=True)
    g_ord = g_k[order]
    fp_ord = (area - g_k)[order]
    tp_cum = torch.cumsum(g_ord, dim=0)
    fp_cum = torch.cumsum(fp_ord, dim=0)
    iou_cum = tp_cum / (g_tot + fp_cum).clamp_min(1.0)
    best_i = int(iou_cum.argmax().item())
    if float(iou_cum[best_i].item()) <= 0.0:
        return torch.zeros((64, 64), device=lbl_t.device, dtype=torch.bool)
    sel = torch.zeros(k, device=lbl_t.device, dtype=torch.bool)
    sel[order[: best_i + 1]] = True
    return sel[lbl_t].reshape(64, 64)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-root", type=Path, default=Path("/data6/chensq/UFSAM2/insid3_round1"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--lo", type=int, default=0)
    parser.add_argument("--hi", type=int, default=2500)
    parser.add_argument("--save-vis-indices", type=str, default="597,70,742,1703,810,779")
    args = parser.parse_args()

    exp_root = args.exp_root.resolve()
    out_dir = args.out_dir.resolve()
    rows_dir = out_dir / "rows"
    vis_dir = out_dir / "vis"
    rows_dir.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)
    vis_set = {int(x) for x in args.save_vis_indices.split(",") if x.strip()}

    repo = exp_root / "area_e08b4be_01"
    sys.path.insert(0, str(repo))
    from models.insid3 import INSID3
    from utils.data import downsample_mask, load_image, load_mask

    manifest_bytes = (exp_root / "insid3_run01/full/manifest.jsonl").read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(manifest_bytes).hexdigest() == "a2e8b06d999bf007ce2660d77cd36f528a278c7676a2e3b38bd693ffb7908456"
    pairs = [json.loads(line) for line in manifest_bytes.splitlines()]
    assert len(pairs) == 2500

    snap003 = {int(f.stem): f for f in (exp_root / "exp003_tree_01").glob("*/snap/*.npz")}
    assert len(snap003) == 2500
    exp005_dir = exp_root / "exp005_deep_01"
    with np.load(exp005_dir / "counts2500.zip", allow_pickle=False) as c5:
        groups5 = list(c5["groups"])
    idx5_tau60 = groups5.index("tau60")
    idx5_deb80 = groups5.index("deb_tau80")

    # Deterministic/TF32 flags matching EXP-005 BEFORE constructing INSID3 positional basis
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

    start = time.time()
    done = 0
    for i in range(args.lo, args.hi):
        row_path = rows_dir / f"{i:04}.npz"
        if row_path.exists():
            done += 1
            continue

        feat5 = torch.load(exp005_dir / f"features/{i:04}.pt", map_location="cpu", weights_only=False)
        assert feat5["index"] == i
        raw_flat = F.normalize(feat5["raw"].cuda()[0].flatten(1).T.float(), p=2, dim=1)
        deb_flat = F.normalize(feat5["deb"].cuda()[0].flatten(1).T.float(), p=2, dim=1)
        cm5_flat = torch.as_tensor(feat5["cm"].astype(bool).ravel(), device="cuda")
        ref5 = feat5["ref"].cuda().float()  # (1024, 1)
        deb_tree_ch = feat5["deb_tree"][0].astype(np.int64)

        with np.load(exp005_dir / f"rows/{i:04}.npz") as r5:
            z5_tau60 = r5["z"][idx5_tau60]
            z5_deb80 = r5["z"][idx5_deb80]
            x5 = r5["X"]

        with np.load(snap003[i]) as s3:
            sup_img = Image.fromarray(s3["support"])
            sup_mask_np = s3["supmask"].astype(np.uint8)
            gt_packed = s3["gt"]
            query_img_np = s3["query"] if i in vis_set else None

        # Single-image support forward matching exact INSID3 preprocessing
        sup_tensor, _ = load_image(sup_img, model._transform, "cuda")
        sup_fmap = model._extract_features(sup_tensor.unsqueeze(0))
        sup_fmap_norm = F.normalize(sup_fmap, p=2, dim=2)
        sup_deb = model._debias_features(sup_fmap_norm)[:, 0]  # (1, 1024, 64, 64)
        sup_deb_flat = F.normalize(sup_deb[0].flatten(1).T.float(), p=2, dim=1)

        sup_mask_t = load_mask(torch.from_numpy(sup_mask_np).float(), 1024, "cuda").unsqueeze(1)
        mask_s = downsample_mask(sup_mask_t, 64, 64).squeeze()
        assert mask_s.shape == (64, 64), mask_s.shape
        mask_s_flat = mask_s.reshape(-1).bool()

        # Verify support prototype matches EXP-005 cached ref_prototype
        fg_check = sup_deb_flat[mask_s_flat]
        if fg_check.shape[0] > 0:
            p_check = F.normalize(fg_check.mean(dim=0, keepdim=True), p=2, dim=1).squeeze(0)
            cos_err = float((p_check * ref5.squeeze(1)).sum().item())
            assert cos_err > 0.9999, (i, "ref_prototype mismatch", cos_err)

        gt_1024 = torch.as_tensor(np.unpackbits(gt_packed).reshape(1024, 1024), device="cuda").bool()
        gt_patch = gt_1024.view(64, 16, 64, 16).sum(dim=(1, 3)).reshape(-1).float()

        lbl_tau60 = torch.as_tensor(z5_tau60, device="cuda", dtype=torch.long)
        k_tau60 = int(z5_tau60.max()) + 1
        lbl_deb80 = torch.as_tensor(z5_deb80, device="cuda", dtype=torch.long)
        k_deb80 = int(z5_deb80.max()) + 1

        # Compute all 16 contextual debiasing operators & signals
        ops, degenerate = compute_all_operators(sup_deb_flat, deb_flat, mask_s_flat)
        sigs = {
            op: prepare_op_signals(ops[op][0], ops[op][1], mask_s_flat, degenerate)
            for op in OPERATORS
        }

        # Verify cached-cm E0 matches EXP-005 closely on tau60 & deb_tau80
        chk_tau60 = seed_and_aggregate(sigs["ident"], deb_flat, raw_flat, lbl_tau60, k_tau60, 0.2, cm_override=cm5_flat)
        chk_deb80 = seed_and_aggregate(sigs["ident"], deb_flat, raw_flat, lbl_deb80, k_deb80, 0.2, cm_override=cm5_flat)
        chk_up = F.interpolate(torch.stack([chk_tau60, chk_deb80])[:, None].float(), size=(1024, 1024), mode="bilinear", align_corners=False)[:, 0] > 0.5
        chk_tp = (chk_up & gt_1024).sum((1, 2), dtype=torch.int32)
        chk_fp = (chk_up & ~gt_1024).sum((1, 2), dtype=torch.int32)
        chk_fn = (~chk_up & gt_1024).sum((1, 2), dtype=torch.int32)
        chk_cnt = torch.stack([chk_tp, chk_fp, chk_fn], dim=1).cpu().numpy()
        exact_tau60 = bool(np.array_equal(chk_cnt[0], x5[idx5_tau60, 2]))
        exact_deb80 = bool(np.array_equal(chk_cnt[1], x5[idx5_deb80, 2]))

        grids: list[torch.Tensor] = []

        # Block 1A: 16 operators x 4
        for op in OPERATORS:
            _, qf = ops[op]
            sg = sigs[op]
            grids.append(seed_and_aggregate(sg, qf, raw_flat, lbl_deb80, k_deb80, 0.2))
            grids.append(seed_and_aggregate(sg, qf, raw_flat, lbl_tau60, k_tau60, 0.2))
            grids.append(sg["cm_flat"].reshape(64, 64))
            grids.append(sg["nn5_grid"])

        # Block 1B: 7 control operators x 2
        for op in CTRL_OPS:
            _, qf = ops[op]
            sg = sigs[op]
            grids.append(seed_and_aggregate(sg, qf, raw_flat, lbl_deb80, k_deb80, 0.1))
            grids.append(seed_and_aggregate(sg, qf, qf, lbl_deb80, k_deb80, 0.2))

        # Block 2A: cached deb_tree at matched K={20,45,75}
        for k in MATCHED_KS:
            z_k = cut_k(deb_tree_ch, 4096, k)
            lbl_k = torch.as_tensor(z_k, device="cuda", dtype=torch.long)
            grids.append(oracle_cluster_grid(lbl_k, k, gt_patch))
            grids.append(seed_and_aggregate(sigs["ident"], deb_flat, raw_flat, lbl_k, k, 0.2))

        # Build 4 new dynamic contextual query trees
        built_trees: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for tname, op_name in NEW_TREES:
            _, qf = ops[op_name]
            built_trees[tname] = build_agglom_tree(qf)

        vis_maps: dict[str, np.ndarray] = {}

        # Block 2B: 4 new trees x 3 K x 4
        for tname, op_name in NEW_TREES:
            ch_t, _ = built_trees[tname]
            _, qf = ops[op_name]
            sg = sigs[op_name]
            for k in MATCHED_KS:
                z_k = cut_k(ch_t, 4096, k)
                if i in vis_set and k == 45:
                    vis_maps[f"{tname}_K45"] = z_k.reshape(64, 64).astype(np.int16)
                lbl_k = torch.as_tensor(z_k, device="cuda", dtype=torch.long)
                grids.append(oracle_cluster_grid(lbl_k, k, gt_patch))
                grids.append(seed_and_aggregate(sigs["ident"], deb_flat, raw_flat, lbl_k, k, 0.2))
                grids.append(seed_and_aggregate(sg, qf, raw_flat, lbl_k, k, 0.2))
                grids.append(seed_and_aggregate(sg, qf, raw_flat, lbl_k, k, 0.1))

        # Block 2C: 4 new trees x 3 fixed tau x 2
        tau_ks: list[int] = []
        for tname, op_name in NEW_TREES:
            ch_t, dists_t = built_trees[tname]
            _, qf = ops[op_name]
            sg = sigs[op_name]
            for tau in FIXED_TAUS:
                z_tau, k_tau = cut_tau(ch_t, dists_t, 4096, tau)
                tau_ks.append(k_tau)
                lbl_tau = torch.as_tensor(z_tau, device="cuda", dtype=torch.long)
                grids.append(seed_and_aggregate(sigs["ident"], deb_flat, raw_flat, lbl_tau, k_tau, 0.2))
                grids.append(seed_and_aggregate(sg, qf, raw_flat, lbl_tau, k_tau, 0.2))

        assert len(grids) == len(CONFIG_NAMES), (len(grids), len(CONFIG_NAMES))
        grid_stack = torch.stack(grids)  # (156, 64, 64)
        tp_list, fp_list, fn_list = [], [], []
        for s0 in range(0, len(CONFIG_NAMES), 39):
            sub_g = grid_stack[s0 : s0 + 39]
            pred_sub = (
                F.interpolate(sub_g[:, None].float(), size=(1024, 1024), mode="bilinear", align_corners=False)[:, 0]
                > 0.5
            )
            tp_list.append((pred_sub & gt_1024).sum((1, 2), dtype=torch.int32))
            fp_list.append((pred_sub & ~gt_1024).sum((1, 2), dtype=torch.int32))
            fn_list.append((~pred_sub & gt_1024).sum((1, 2), dtype=torch.int32))
        tp = torch.cat(tp_list)
        fp = torch.cat(fp_list)
        fn = torch.cat(fn_list)
        counts = torch.stack([tp, fp, fn], dim=1).cpu().numpy()

        tmp = row_path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(
                f,
                index=np.int32(i),
                counts=counts.astype(np.int32),
                tau_ks=np.asarray(tau_ks, dtype=np.int16),
                degenerate=np.bool_(degenerate),
                exact_tau60=np.bool_(exact_tau60),
                exact_deb80=np.bool_(exact_deb80),
            )
        tmp.replace(row_path)

        if i in vis_set:
            vis_maps.update(
                index=np.int32(i),
                query=query_img_np,
                support=np.asarray(sup_img),
                supmask=sup_mask_np.astype(bool),
                gt=gt_packed,
                deb_K45=cut_k(deb_tree_ch, 4096, 45).reshape(64, 64).astype(np.int16),
                grids=np.packbits(grid_stack.cpu().numpy().reshape(len(CONFIG_NAMES), -1), axis=1),
            )
            np.savez_compressed(vis_dir / f"{i:04}.npz", **vis_maps)

        done += 1
        if done <= 3 or done % 50 == 0 or i == args.hi - 1:
            elapsed = time.time() - start
            rate = done / max(elapsed, 1e-6)
            print(
                f"[{args.lo}:{args.hi}] i={i:04d} done={done}/{args.hi - args.lo} "
                f"elapsed={elapsed:.1f}s ({rate:.2f} ep/s) exact=({exact_tau60},{exact_deb80}) "
                f"tauK={tau_ks[:3]}/{tau_ks[6:9]}",
                flush=True,
            )


if __name__ == "__main__":
    main()
