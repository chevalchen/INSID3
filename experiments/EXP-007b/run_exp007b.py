#!/usr/bin/env python3
"""EXP-007b: Foreground-Uncontaminated Contextual Debiasing & Scale-Invariant E0 (full 2500 pairs).

Fixes the two exact bottlenecks isolated in EXP-007:
  1. Foreground-contaminated global mean subtraction -> replaced by:
     - Uncentered within-class ZCA whitening (nocent_ww_{005,015,040})
     - Support background-only centering + within-class ZCA (bgc{05,10}_ww_015)
     - Query-background-only centering (via ~cm_ident, zero query labels!) + within-class ZCA (qbg*)
  2. Cosine scale shrinkage vs hardcoded mth=0.20 -> replaced by:
     - Seed-relative scale-invariant E0 (rel30 / rel38, applied fairly to ident too!)
     - Scale-aligned static+contextual complementary fusion (e0_blend)
     - Candidate-only decoupling control (cm_only)
  Plus gentle vs strong self-ZCA query trees (T_wself_015, T_wself_050) at matched K={20,45,75}.
Total: 144 configs on full 2500 pairs.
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
    "nocent_ww_005",
    "nocent_ww_015",
    "nocent_ww_040",
    "bgc05_ww_015",
    "bgc10_ww_015",
    "qbg05_ww_015",
    "qbg10_ww_015",
    "qbg10_center",
    "qbg05_ww_040",
)

KEY_OPS = (
    "ident",
    "nocent_ww_015",
    "bgc10_ww_015",
    "qbg05_ww_015",
    "qbg10_ww_015",
    "qbg05_ww_040",
)

SELF_TREES = (
    ("T_wself_015", 0.15),
    ("T_wself_050", 0.50),
)

MATCHED_KS = (20, 45, 75)


def build_config_names() -> list[str]:
    names: list[str] = []
    # Block A: 10 operators x 8 = 80
    for op in OPERATORS:
        names.append(f"A__{op}__patch_cand")
        names.append(f"A__{op}__patch_nn5")
        names.append(f"A__{op}__deb80_cm_only")
        names.append(f"A__{op}__deb80_m20")
        names.append(f"A__{op}__deb80_m12")
        names.append(f"A__{op}__deb80_rel30")
        names.append(f"A__{op}__deb80_rel38")
        names.append(f"A__{op}__deb80_blend")
    # Block B: 6 key ops x 4 = 24
    for op in KEY_OPS:
        names.append(f"B__{op}__tau60_rel38")
        names.append(f"B__{op}__debK45_rel38")
        names.append(f"B__{op}__debK75_rel38")
        names.append(f"B__{op}__debK75_blend")
    # Block C1: 2 self-ZCA trees x 3 K x 5 = 30
    for tname, _ in SELF_TREES:
        for k in MATCHED_KS:
            names.append(f"C__{tname}__K{k}__oracle")
            names.append(f"C__{tname}__K{k}__E0_ident")
            names.append(f"C__{tname}__K{k}__E0_ident_rel38")
            names.append(f"C__{tname}__K{k}__E0_qbg05_rel38")
            names.append(f"C__{tname}__K{k}__E0_qbg05_blend")
    # Block C2: deb_tree reference at K=20,45,75 x 2 = 6
    for k in MATCHED_KS:
        names.append(f"C__deb_tree__K{k}__E0_ident_rel38")
        names.append(f"C__deb_tree__K{k}__E0_qbg05_blend")
    # Block C3: T_wself_050 fixed tau in (0.50, 0.65) x 2 = 4
    for tau in (50, 65):
        names.append(f"C__T_wself_050__tau{tau}__E0_ident")
        names.append(f"C__T_wself_050__tau{tau}__E0_qbg05_blend")
    return names


CONFIG_NAMES = build_config_names()
assert len(CONFIG_NAMES) == 144, len(CONFIG_NAMES)


def cluster_prototypes_tensor(feats_gpu: torch.Tensor, lbl_t: torch.Tensor, k: int) -> torch.Tensor:
    out = torch.zeros((k, feats_gpu.shape[1]), device=feats_gpu.device, dtype=torch.float32)
    out.index_add_(0, lbl_t, feats_gpu)
    counts = torch.bincount(lbl_t, minlength=k).clamp_min(1).float().unsqueeze(1)
    return F.normalize(out / counts, p=2, dim=1)


def build_agglom_tree(feats_gpu: torch.Tensor):
    sim = (feats_gpu @ feats_gpu.T).clamp(-1.0, 1.0)
    dist_mat = (1.0 - sim).cpu().numpy()
    np.fill_diagonal(dist_mat, 0.0)
    condensed = np.clip(squareform(dist_mat, checks=False), 0.0, 2.0)
    z = linkage(condensed, method="average")
    return z[:, :2].astype(np.int64), z[:, 2].astype(np.float64)


def cut_k(ch: np.ndarray, n: int, k: int) -> np.ndarray:
    k = min(max(int(k), 1), n)
    if k <= 1:
        return np.zeros(n, dtype=np.int64)
    return _hc_cut(k, ch, n).astype(np.int64)


def cut_tau(ch: np.ndarray, dists: np.ndarray, n: int, tau: float) -> tuple[np.ndarray, int]:
    k = int(np.count_nonzero(dists >= (1.0 - tau))) + 1
    k = min(max(k, 1), n)
    return _hc_cut(k, ch, n).astype(np.int64), k


def zca_matrix(evals: torch.Tensor, evecs: torch.Tensor, alpha: float) -> torch.Tensor:
    ev = evals.clamp_min(0.0)
    s1 = ev[-1].clamp_min(1e-6)
    return (evecs * (ev + alpha * s1).rsqrt().unsqueeze(0)) @ evecs.T


def compute_operators(
    sup_deb: torch.Tensor,
    qry_deb: torch.Tensor,
    mask_s_flat: torch.Tensor,
    cm_ident_flat: torch.Tensor,
) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], dict[str, torch.Tensor], bool]:
    """Compute all 10 foreground-uncontaminated operators + 2 self-ZCA query spaces for clustering."""
    n_fg = int(mask_s_flat.sum().item())
    n_bg = int((~mask_s_flat).sum().item())
    degenerate = (n_fg == 0) or (n_bg == 0)

    # Query self-ZCA spaces (unsupervised, independent of mask_s)
    mu_t = qry_deb.mean(dim=0, keepdim=True)
    qry_c = qry_deb - mu_t
    cov_t = (qry_c.T @ qry_c) / float(qry_deb.shape[0])
    evals_t, evecs_t = torch.linalg.eigh(cov_t)
    self_spaces = {
        tname: F.normalize(qry_c @ zca_matrix(evals_t, evecs_t, alpha), p=2, dim=1)
        for tname, alpha in SELF_TREES
    }

    if degenerate:
        return {op: (sup_deb, qry_deb) for op in OPERATORS}, self_spaces, True

    fg = sup_deb[mask_s_flat]
    bg = sup_deb[~mask_s_flat]
    n_all = float(sup_deb.shape[0])

    # Pooled within-class support covariance
    fg_c = fg - fg.mean(dim=0, keepdim=True)
    bg_c = bg - bg.mean(dim=0, keepdim=True)
    cov_w = (fg_c.T @ fg_c + bg_c.T @ bg_c) / n_all
    evals_w, evecs_w = torch.linalg.eigh(cov_w)
    W005 = zca_matrix(evals_w, evecs_w, 0.05)
    W015 = zca_matrix(evals_w, evecs_w, 0.15)
    W040 = zca_matrix(evals_w, evecs_w, 0.40)

    # Support background-only mean (0% fg contamination!)
    mu_r_bg = bg.mean(dim=0, keepdim=True)

    # Query background-only mean estimated from ~cm_ident (zero query labels, 0% fg contamination!)
    q_bg_mask = ~cm_ident_flat
    mu_t_bg = qry_deb[q_bg_mask].mean(dim=0, keepdim=True) if q_bg_mask.any() else mu_r_bg

    ops: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    ops["ident"] = (sup_deb, qry_deb)

    # 1. Uncentered within-class ZCA whitening
    ops["nocent_ww_005"] = (F.normalize(sup_deb @ W005, p=2, dim=1), F.normalize(qry_deb @ W005, p=2, dim=1))
    ops["nocent_ww_015"] = (F.normalize(sup_deb @ W015, p=2, dim=1), F.normalize(qry_deb @ W015, p=2, dim=1))
    ops["nocent_ww_040"] = (F.normalize(sup_deb @ W040, p=2, dim=1), F.normalize(qry_deb @ W040, p=2, dim=1))

    # 2. Support background-only centering + within-class ZCA (strictly inductive)
    ops["bgc05_ww_015"] = (
        F.normalize((sup_deb - 0.5 * mu_r_bg) @ W015, p=2, dim=1),
        F.normalize((qry_deb - 0.5 * mu_r_bg) @ W015, p=2, dim=1),
    )
    ops["bgc10_ww_015"] = (
        F.normalize((sup_deb - mu_r_bg) @ W015, p=2, dim=1),
        F.normalize((qry_deb - mu_r_bg) @ W015, p=2, dim=1),
    )

    # 3. Query-background-only centering + within-class ZCA (removes cross-image bg shift, 0% fg contamination)
    ops["qbg05_ww_015"] = (
        F.normalize((sup_deb - 0.5 * mu_r_bg) @ W015, p=2, dim=1),
        F.normalize((qry_deb - 0.5 * mu_t_bg) @ W015, p=2, dim=1),
    )
    ops["qbg10_ww_015"] = (
        F.normalize((sup_deb - mu_r_bg) @ W015, p=2, dim=1),
        F.normalize((qry_deb - mu_t_bg) @ W015, p=2, dim=1),
    )
    ops["qbg10_center"] = (
        F.normalize(sup_deb - mu_r_bg, p=2, dim=1),
        F.normalize(qry_deb - mu_t_bg, p=2, dim=1),
    )
    ops["qbg05_ww_040"] = (
        F.normalize((sup_deb - 0.5 * mu_r_bg) @ W040, p=2, dim=1),
        F.normalize((qry_deb - 0.5 * mu_t_bg) @ W040, p=2, dim=1),
    )

    return ops, self_spaces, False


def prepare_op_signals(
    sup_f: torch.Tensor,
    qry_f: torch.Tensor,
    mask_s_flat: torch.Tensor,
    degenerate: bool,
) -> dict:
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

    sim_t2r = qry_f @ sup_f.T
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
        delta = s_fg - s_bg
        m = delta > 0.0
        if not m.any():
            m = torch.zeros_like(m)
            m[int(delta.argmax().item())] = True
        nn5_grid = m.reshape(64, 64)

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
    relative: bool = False,
    cm_override: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact INSID3 E0 (relative=False) or seed-relative scale-invariant E0 (relative=True)."""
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
        seed_val = float(cross_sim[seed_id].item())
        if seed_val > 1e-4:
            cross_eff = cross_sim / seed_val
        else:
            cross_eff = torch.zeros_like(cross_sim)
    else:
        cross_eff = cross_sim

    combined = cross_eff * intra_sim
    area_weights[seed_id] = 1.0
    combined = combined * area_weights

    sel = combined > mth
    return sel[lbl_t].reshape(64, 64)


def seed_and_aggregate_blend(
    sig_ident: dict,
    sig_op: dict,
    qry_ident: torch.Tensor,
    qry_op: torch.Tensor,
    intra_f: torch.Tensor,
    lbl_t: torch.Tensor,
    k: int,
    mth: float = 0.2,
) -> torch.Tensor:
    """Complementary fusion: op candidate mask + seed-scale-aligned 50/50 static+contextual cross_sim."""
    cm_flat = sig_op["cm_flat"]
    if sig_ident["empty"] or sig_op["empty"] or not cm_flat.any():
        return cm_flat.reshape(64, 64)

    counts_all = torch.bincount(lbl_t, minlength=k).float().clamp_min(1.0)
    counts_cand = torch.bincount(lbl_t[cm_flat], minlength=k).float()
    matched = counts_cand > 0
    if not matched.any():
        return cm_flat.reshape(64, 64)

    area_weights = counts_cand / counts_all

    # Seed chosen by scale-aligned blended prototype similarity over candidate-overlapping clusters
    p_id = cluster_prototypes_tensor(qry_ident, lbl_t, k) @ sig_ident["ref_proto"]
    p_op = cluster_prototypes_tensor(qry_op, lbl_t, k) @ sig_op["ref_proto"]
    max_id = float(p_id[matched].max().item())
    max_op = float(p_op[matched].max().item())
    p_op_sc = p_op * (max_id / max_op) if (max_id > 1e-4 and max_op > 1e-4) else p_id
    p_blend = 0.5 * p_id + 0.5 * p_op_sc
    seed_id = int(torch.where(matched, p_blend, torch.full_like(p_blend, -1e9)).argmax().item())

    intra_protos = cluster_prototypes_tensor(intra_f, lbl_t, k)
    intra_sim = intra_protos @ intra_protos[seed_id]

    c_id = torch.zeros(k, device=qry_ident.device, dtype=torch.float32)
    c_id.index_add_(0, lbl_t, sig_ident["fg_sim"])
    c_id = c_id / counts_all

    c_op = torch.zeros(k, device=qry_op.device, dtype=torch.float32)
    c_op.index_add_(0, lbl_t, sig_op["fg_sim"])
    c_op = c_op / counts_all

    s_id = float(c_id[seed_id].item())
    s_op = float(c_op[seed_id].item())
    c_op_sc = c_op * (s_id / s_op) if (s_id > 1e-4 and s_op > 1e-4) else c_id
    cross_sim = 0.5 * c_id + 0.5 * c_op_sc

    combined = cross_sim * intra_sim
    area_weights[seed_id] = 1.0
    combined = combined * area_weights
    sel = combined > mth
    return sel[lbl_t].reshape(64, 64)


def oracle_cluster_grid(lbl_t: torch.Tensor, k: int, gt_patch: torch.Tensor) -> torch.Tensor:
    g_tot = float(gt_patch.sum().item())
    if g_tot <= 0.0:
        return torch.zeros((64, 64), device=lbl_t.device, dtype=torch.bool)
    counts = torch.bincount(lbl_t, minlength=k).float()
    area = counts * 256.0
    g_k = torch.zeros(k, device=lbl_t.device, dtype=torch.float32)
    g_k.index_add_(0, lbl_t, gt_patch)
    prec = g_k / area.clamp_min(1.0)
    order = torch.argsort(prec, descending=True)
    tp_cum = torch.cumsum(g_k[order], dim=0)
    fp_cum = torch.cumsum((area - g_k)[order], dim=0)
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
        ref5 = feat5["ref"].cuda().float()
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

        sup_tensor, _ = load_image(sup_img, model._transform, "cuda")
        sup_fmap = model._extract_features(sup_tensor.unsqueeze(0))
        sup_fmap_norm = F.normalize(sup_fmap, p=2, dim=2)
        sup_deb = model._debias_features(sup_fmap_norm)[:, 0]
        sup_deb_flat = F.normalize(sup_deb[0].flatten(1).T.float(), p=2, dim=1)

        sup_mask_t = load_mask(torch.from_numpy(sup_mask_np).float(), 1024, "cuda").unsqueeze(1)
        mask_s = downsample_mask(sup_mask_t, 64, 64).squeeze()
        assert mask_s.shape == (64, 64)
        mask_s_flat = mask_s.reshape(-1).bool()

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

        # Compute ident candidate_mask first (zero query labels) for qbg background estimation
        sig_ident_init = prepare_op_signals(sup_deb_flat, deb_flat, mask_s_flat, int(mask_s_flat.sum().item()) == 0 or int((~mask_s_flat).sum().item()) == 0)
        ops, self_spaces, degenerate = compute_operators(sup_deb_flat, deb_flat, mask_s_flat, sig_ident_init["cm_flat"])
        sigs = {"ident": sig_ident_init}
        for op in OPERATORS[1:]:
            sigs[op] = prepare_op_signals(ops[op][0], ops[op][1], mask_s_flat, degenerate)

        # Verify exact cached E0 reproduction against EXP-005
        chk_deb80 = seed_and_aggregate(sigs["ident"], deb_flat, raw_flat, lbl_deb80, k_deb80, 0.2, False, cm_override=cm5_flat)
        chk_up = F.interpolate(chk_deb80[None, None].float(), size=(1024, 1024), mode="bilinear", align_corners=False)[0, 0] > 0.5
        chk_cnt = np.array([
            int((chk_up & gt_1024).sum().item()),
            int((chk_up & ~gt_1024).sum().item()),
            int((~chk_up & gt_1024).sum().item()),
        ], dtype=np.int32)
        assert np.array_equal(chk_cnt, x5[idx5_deb80, 2]), (i, chk_cnt.tolist(), x5[idx5_deb80, 2].tolist())

        # Pre-cut deb_tree at K=20, 45, 75
        deb_lbls = {k: torch.as_tensor(cut_k(deb_tree_ch, 4096, k), device="cuda", dtype=torch.long) for k in MATCHED_KS}

        grids: list[torch.Tensor] = []

        # Block A: 10 operators x 8 = 80
        for op in OPERATORS:
            _, qf = ops[op]
            sg = sigs[op]
            grids.append(sg["cm_flat"].reshape(64, 64))
            grids.append(sg["nn5_grid"])
            grids.append(seed_and_aggregate(sigs["ident"], deb_flat, raw_flat, lbl_deb80, k_deb80, 0.2, False, cm_override=sg["cm_flat"]))
            grids.append(seed_and_aggregate(sg, qf, raw_flat, lbl_deb80, k_deb80, 0.20, False))
            grids.append(seed_and_aggregate(sg, qf, raw_flat, lbl_deb80, k_deb80, 0.12, False))
            grids.append(seed_and_aggregate(sg, qf, raw_flat, lbl_deb80, k_deb80, 0.30, True))
            grids.append(seed_and_aggregate(sg, qf, raw_flat, lbl_deb80, k_deb80, 0.38, True))
            grids.append(seed_and_aggregate_blend(sigs["ident"], sg, deb_flat, qf, raw_flat, lbl_deb80, k_deb80, 0.20))

        # Block B: 6 key ops x 4 = 24
        for op in KEY_OPS:
            _, qf = ops[op]
            sg = sigs[op]
            grids.append(seed_and_aggregate(sg, qf, raw_flat, lbl_tau60, k_tau60, 0.38, True))
            grids.append(seed_and_aggregate(sg, qf, raw_flat, deb_lbls[45], 45, 0.38, True))
            grids.append(seed_and_aggregate(sg, qf, raw_flat, deb_lbls[75], 75, 0.38, True))
            grids.append(seed_and_aggregate_blend(sigs["ident"], sg, deb_flat, qf, raw_flat, deb_lbls[75], 75, 0.20))

        # Block C1: 2 self-ZCA trees x 3 K x 5 = 30
        built_self = {tname: build_agglom_tree(self_spaces[tname]) for tname, _ in SELF_TREES}
        qbg05_qf = ops["qbg05_ww_015"][1]
        qbg05_sg = sigs["qbg05_ww_015"]
        for tname, _ in SELF_TREES:
            ch_t, _ = built_self[tname]
            for k in MATCHED_KS:
                lbl_k = torch.as_tensor(cut_k(ch_t, 4096, k), device="cuda", dtype=torch.long)
                grids.append(oracle_cluster_grid(lbl_k, k, gt_patch))
                grids.append(seed_and_aggregate(sigs["ident"], deb_flat, raw_flat, lbl_k, k, 0.20, False))
                grids.append(seed_and_aggregate(sigs["ident"], deb_flat, raw_flat, lbl_k, k, 0.38, True))
                grids.append(seed_and_aggregate(qbg05_sg, qbg05_qf, raw_flat, lbl_k, k, 0.38, True))
                grids.append(seed_and_aggregate_blend(sigs["ident"], qbg05_sg, deb_flat, qbg05_qf, raw_flat, lbl_k, k, 0.20))

        # Block C2: deb_tree reference at K=20,45,75 x 2 = 6
        for k in MATCHED_KS:
            lbl_k = deb_lbls[k]
            grids.append(seed_and_aggregate(sigs["ident"], deb_flat, raw_flat, lbl_k, k, 0.38, True))
            grids.append(seed_and_aggregate_blend(sigs["ident"], qbg05_sg, deb_flat, qbg05_qf, raw_flat, lbl_k, k, 0.20))

        # Block C3: T_wself_050 fixed tau in (0.50, 0.65) x 2 = 4
        ch50, dists50 = built_self["T_wself_050"]
        tau_ks = []
        for tau in (0.50, 0.65):
            z_t, k_t = cut_tau(ch50, dists50, 4096, tau)
            tau_ks.append(k_t)
            lbl_t = torch.as_tensor(z_t, device="cuda", dtype=torch.long)
            grids.append(seed_and_aggregate(sigs["ident"], deb_flat, raw_flat, lbl_t, k_t, 0.20, False))
            grids.append(seed_and_aggregate_blend(sigs["ident"], qbg05_sg, deb_flat, qbg05_qf, raw_flat, lbl_t, k_t, 0.20))

        assert len(grids) == len(CONFIG_NAMES), (len(grids), len(CONFIG_NAMES))
        grid_stack = torch.stack(grids)  # (144, 64, 64)
        tp_list, fp_list, fn_list = [], [], []
        for s0 in range(0, len(CONFIG_NAMES), 36):
            sub_g = grid_stack[s0 : s0 + 36]
            pred_sub = (
                F.interpolate(sub_g[:, None].float(), size=(1024, 1024), mode="bilinear", align_corners=False)[:, 0]
                > 0.5
            )
            tp_list.append((pred_sub & gt_1024).sum((1, 2), dtype=torch.int32))
            fp_list.append((pred_sub & ~gt_1024).sum((1, 2), dtype=torch.int32))
            fn_list.append((~pred_sub & gt_1024).sum((1, 2), dtype=torch.int32))
        counts = torch.stack([torch.cat(tp_list), torch.cat(fp_list), torch.cat(fn_list)], dim=1).cpu().numpy()

        tmp = row_path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(
                f,
                index=np.int32(i),
                counts=counts.astype(np.int32),
                tau_ks=np.asarray(tau_ks, dtype=np.int16),
                degenerate=np.bool_(degenerate),
            )
        tmp.replace(row_path)

        if i in vis_set:
            np.savez_compressed(
                vis_dir / f"{i:04}.npz",
                index=np.int32(i),
                query=query_img_np,
                support=np.asarray(sup_img),
                supmask=sup_mask_np.astype(bool),
                gt=gt_packed,
                grids=np.packbits(grid_stack.cpu().numpy().reshape(len(CONFIG_NAMES), -1), axis=1),
            )

        done += 1
        if done <= 3 or done % 50 == 0 or i == args.hi - 1:
            elapsed = time.time() - start
            rate = done / max(elapsed, 1e-6)
            print(
                f"[{args.lo}:{args.hi}] i={i:04d} done={done}/{args.hi - args.lo} "
                f"elapsed={elapsed:.1f}s ({rate:.2f} ep/s) tauK50={tau_ks}",
                flush=True,
            )


if __name__ == "__main__":
    main()
