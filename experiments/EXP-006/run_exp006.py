#!/usr/bin/env python3
"""EXP-006: Self-Induced Sibling-Part Competition on 4 carriers (tau60, gain_deep_15, deb_tau80, patch).

Streams support features from frozen DINOv3 ViT-L/16 (1 image per episode), reuses verified
EXP-005 query features/partitions and EXP-003 support crops/masks/GT, and evaluates all
sibling-competition methods & controls on GPU without disk bloat.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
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

CARRIERS = ("tau60", "gain_deep_15", "deb_tau80", "patch")

RULES = (
    "E0",
    "bg_1",
    "bg_1_m05",
    "bg_1_m10",
    "bg_1_cand",
    "nn_top5",
    "nn_top1",
    "sib_rand_8",
    "sib_4",
    "sib_8",
    "sib_16",
    "sib_auto70",
    "sib_auto75",
    "sib_8_cand",
    "sib_auto75_cand",
    "sib_8_fg3",
    "sib_auto75_fgauto",
    "sib_8_qcomp",
    "sib_auto75_qcomp",
    "sib_auto75_qcomp_deb",
)

# Expand non-E0 rules into (raw, guard) pairs -> 1 + 19*2 = 39 configs per carrier -> 156 total
def build_config_names() -> list[str]:
    names = []
    for c in CARRIERS:
        names.append(f"{c}__E0")
        for r in RULES[1:]:
            names.append(f"{c}__{r}__raw")
            names.append(f"{c}__{r}__guard")
    return names


CONFIG_NAMES = build_config_names()
assert len(CONFIG_NAMES) == len(CARRIERS) * (1 + 2 * (len(RULES) - 1)) == 156


def cluster_prototypes_from_tree(feats_gpu: torch.Tensor, labels: np.ndarray, k: int) -> torch.Tensor:
    """Compute L2-normalized cluster mean prototypes on GPU for integer labels in [0, k)."""
    lbl = torch.as_tensor(labels, device=feats_gpu.device, dtype=torch.long)
    out = torch.zeros((k, feats_gpu.shape[1]), device=feats_gpu.device, dtype=torch.float32)
    out.index_add_(0, lbl, feats_gpu.float())
    counts = torch.bincount(lbl, minlength=k).clamp_min(1).float().unsqueeze(1)
    return F.normalize(out / counts, p=2, dim=1)


def build_agglom_tree(feats_gpu: torch.Tensor):
    """Build average-linkage cosine distance tree for N x C unit features."""
    n = feats_gpu.shape[0]
    if n <= 1:
        return None, None
    sim = (feats_gpu.float() @ feats_gpu.float().T).clamp(-1.0, 1.0)
    dist_mat = (1.0 - sim).cpu().numpy()
    np.fill_diagonal(dist_mat, 0.0)
    condensed = squareform(dist_mat, checks=False)
    condensed = np.clip(condensed, 0.0, 2.0)
    z = linkage(condensed, method="average")
    ch = z[:, :2].astype(np.int64)
    dists = z[:, 2].astype(np.float64)
    return ch, dists


def cut_k(ch, n: int, k: int) -> np.ndarray:
    if n <= 1 or k <= 1:
        return np.zeros(n, dtype=np.int64)
    k = min(k, n)
    return _hc_cut(k, ch, n).astype(np.int64)


def cut_tau(ch, dists, n: int, tau: float) -> tuple[np.ndarray, int]:
    if n <= 1:
        return np.zeros(n, dtype=np.int64), n
    k = int(np.count_nonzero(dists >= (1.0 - tau))) + 1
    k = min(max(k, 1), n)
    return _hc_cut(k, ch, n).astype(np.int64), k


def build_support_prototypes(
    feat_ref_deb: torch.Tensor, mask_s: torch.Tensor, index: int
) -> dict:
    """Discover unsupervised sibling prototypes on support non-foreground and optional multi-fg."""
    flat_deb = feat_ref_deb[0].flatten(1).T.float()  # (4096, 1024)
    flat_deb = F.normalize(flat_deb, p=2, dim=1)
    fg_mask = mask_s.flatten().bool()
    bg_mask = ~fg_mask
    n_fg = int(fg_mask.sum().item())
    n_bg = int(bg_mask.sum().item())
    if n_fg == 0 or n_bg == 0:
        return {"degenerate": True, "n_fg": n_fg, "n_bg": n_bg}

    fg_feats = flat_deb[fg_mask]
    bg_feats = flat_deb[bg_mask]
    p1 = F.normalize(fg_feats.mean(0, keepdim=True), p=2, dim=1)
    s1 = F.normalize(bg_feats.mean(0, keepdim=True), p=2, dim=1)

    # Support non-foreground tree (computed ONCE)
    ch_bg, dist_bg = build_agglom_tree(bg_feats)
    lbl_4 = cut_k(ch_bg, n_bg, 4)
    lbl_8 = cut_k(ch_bg, n_bg, 8)
    lbl_16 = cut_k(ch_bg, n_bg, 16)
    lbl_auto70, m70 = cut_tau(ch_bg, dist_bg, n_bg, 0.70)
    lbl_auto75, m75 = cut_tau(ch_bg, dist_bg, n_bg, 0.75)

    s4 = cluster_prototypes_from_tree(bg_feats, lbl_4, int(lbl_4.max()) + 1)
    s8 = cluster_prototypes_from_tree(bg_feats, lbl_8, int(lbl_8.max()) + 1)
    s16 = cluster_prototypes_from_tree(bg_feats, lbl_16, int(lbl_16.max()) + 1)
    s_auto70 = cluster_prototypes_from_tree(bg_feats, lbl_auto70, m70)
    s_auto75 = cluster_prototypes_from_tree(bg_feats, lbl_auto75, m75)

    # Random-8 negative prototype control (rules out max-of-8 threshold inflation)
    rng = np.random.default_rng(60000 + index)
    perm = rng.permutation(n_bg)
    m_rand = min(8, n_bg)
    chunks = np.array_split(perm, m_rand)
    lbl_rand = np.empty(n_bg, dtype=np.int64)
    for j, chunk in enumerate(chunks):
        lbl_rand[chunk] = j
    s_rand8 = cluster_prototypes_from_tree(bg_feats, lbl_rand, m_rand)

    # Multi-prototype foreground (for multi-modal parts like wings/legs)
    ch_fg, dist_fg = build_agglom_tree(fg_feats)
    lbl_fg3 = cut_k(ch_fg, n_fg, 3)
    lbl_fg75, m_fg75 = cut_tau(ch_fg, dist_fg, n_fg, 0.75)
    p3 = cluster_prototypes_from_tree(fg_feats, lbl_fg3, int(lbl_fg3.max()) + 1)
    p_auto75 = cluster_prototypes_from_tree(fg_feats, lbl_fg75, m_fg75)

    # Full 64x64 support partition maps for visualization (0 = target fg, 1..M = siblings)
    sup_map_8 = np.zeros(4096, dtype=np.int16)
    sup_map_8[bg_mask.cpu().numpy()] = (lbl_8 + 1).astype(np.int16)
    sup_map_auto75 = np.zeros(4096, dtype=np.int16)
    sup_map_auto75[bg_mask.cpu().numpy()] = (lbl_auto75 + 1).astype(np.int16)

    return {
        "degenerate": False,
        "n_fg": n_fg,
        "n_bg": n_bg,
        "fg_feats": fg_feats,
        "bg_feats": bg_feats,
        "p1": p1,
        "p3": p3,
        "p_auto75": p_auto75,
        "s1": s1,
        "s4": s4,
        "s8": s8,
        "s16": s16,
        "s_auto70": s_auto70,
        "s_auto75": s_auto75,
        "s_rand8": s_rand8,
        "m70": m70,
        "m75": m75,
        "m_fg75": m_fg75,
        "sup_map_8": sup_map_8.reshape(64, 64),
        "sup_map_auto75": sup_map_auto75.reshape(64, 64),
    }


def query_competition_refine(
    delta_cross: torch.Tensor,
    best_sib_idx: torch.Tensor,
    num_sibs: int,
    z_space: torch.Tensor,
    areas: torch.Tensor,
) -> torch.Tensor:
    """1-step query-image multi-sibling competitive propagation.

    Uses cross-image competition winners (delta_cross > 0 for fg; sibling winner otherwise)
    to build area-weighted query fg & sibling prototypes in `z_space`, then fuses
    0.5 * (delta_cross + delta_intra).
    """
    fg_win = delta_cross > 0
    if not fg_win.any():
        return delta_cross

    w_fg = areas[fg_win].unsqueeze(1)
    q_fg = F.normalize((z_space[fg_win] * w_fg).sum(0, keepdim=True), p=2, dim=1)

    bg_win = ~fg_win
    q_sibs = []
    if bg_win.any():
        sib_ids = best_sib_idx[bg_win]
        z_bg = z_space[bg_win]
        a_bg = areas[bg_win]
        for j in range(num_sibs):
            m = sib_ids == j
            if m.any():
                wj = a_bg[m].unsqueeze(1)
                qj = F.normalize((z_bg[m] * wj).sum(0, keepdim=True), p=2, dim=1)
                q_sibs.append(qj)

    if not q_sibs:
        return delta_cross

    q_sib_mat = torch.cat(q_sibs, dim=0)  # (M', C)
    s_fg_intra = (z_space @ q_fg.T).squeeze(1)
    s_sib_intra = (z_space @ q_sib_mat.T).max(dim=1).values
    delta_intra = s_fg_intra - s_sib_intra
    return 0.5 * (delta_cross + delta_intra)


def eval_carrier(
    z_labels: np.ndarray | None,
    e0_grid: torch.Tensor,
    raw_flat: torch.Tensor,
    deb_flat: torch.Tensor,
    cm_flat: torch.Tensor,
    sup: dict,
    save_assign: bool = False,
) -> tuple[list[torch.Tensor], list[int], dict]:
    """Evaluate all 39 configs (1 E0 + 19 rules x raw/guard) on one carrier."""
    n_configs = 1 + 2 * (len(RULES) - 1)
    if sup["degenerate"] or not cm_flat.any():
        grids = [e0_grid] * n_configs
        n_sel = [int(e0_grid.sum().item())] * n_configs
        return grids, n_sel, {}

    if z_labels is None:
        # Patch-level carrier (4096 singletons)
        k = 4096
        z_deb = deb_flat
        z_raw = raw_flat
        areas = torch.ones(k, device=deb_flat.device, dtype=torch.float32)
        cand_k = cm_flat
        lbl_t = None
    else:
        k = int(z_labels.max()) + 1
        lbl_t = torch.as_tensor(z_labels, device=deb_flat.device, dtype=torch.long)
        z_deb = cluster_prototypes_from_tree(deb_flat, z_labels, k)
        z_raw = cluster_prototypes_from_tree(raw_flat, z_labels, k)
        areas = torch.bincount(lbl_t, minlength=k).float()
        cand_hits = torch.bincount(lbl_t[cm_flat], minlength=k)
        cand_k = cand_hits > 0

    def to_grid(unit_mask: torch.Tensor) -> torch.Tensor:
        if lbl_t is None:
            return unit_mask.reshape(64, 64)
        return unit_mask[lbl_t].reshape(64, 64)

    def emit_pair(score: torch.Tensor, restrict_cand: bool = False, margin: float = 0.0):
        active = cand_k if restrict_cand else torch.ones(k, device=score.device, dtype=torch.bool)
        raw_m = active & (score > margin)
        if raw_m.any():
            guard_m = raw_m
        else:
            # Guard: keep Top-1 candidate unit with highest competition score
            cand_scores = torch.where(cand_k, score, torch.full_like(score, -1e9))
            best_u = int(cand_scores.argmax().item())
            guard_m = torch.zeros(k, device=score.device, dtype=torch.bool)
            guard_m[best_u] = True
        return (
            to_grid(raw_m),
            int(raw_m.sum().item()),
            to_grid(guard_m),
            int(guard_m.sum().item()),
        )

    # Precompute similarities
    fg1 = (z_deb @ sup["p1"].T).squeeze(1)
    fg3 = (z_deb @ sup["p3"].T).max(dim=1).values
    fg_auto = (z_deb @ sup["p_auto75"].T).max(dim=1).values

    bg1 = (z_deb @ sup["s1"].T).squeeze(1)
    bg_rand8 = (z_deb @ sup["s_rand8"].T).max(dim=1).values
    bg4 = (z_deb @ sup["s4"].T).max(dim=1).values
    sib8_sim = z_deb @ sup["s8"].T
    bg8, bg8_idx = sib8_sim.max(dim=1)
    bg16 = (z_deb @ sup["s16"].T).max(dim=1).values
    bg_auto70 = (z_deb @ sup["s_auto70"].T).max(dim=1).values
    sib75_sim = z_deb @ sup["s_auto75"].T
    bg_auto75, bg75_idx = sib75_sim.max(dim=1)

    # Unstructured NN controls (top-5 and top-1 over all support patches)
    # Chunk if k=4096 to keep peak VRAM tiny
    def nn_scores(z_mat: torch.Tensor, ref_mat: torch.Tensor):
        top_k = min(5, ref_mat.shape[0])
        if z_mat.shape[0] <= 512:
            s = z_mat @ ref_mat.T
            vals = torch.topk(s, top_k, dim=1).values
            return vals[:, 0], vals.mean(dim=1)
        t1_list, t5_list = [], []
        for s0 in range(0, z_mat.shape[0], 512):
            s = z_mat[s0 : s0 + 512] @ ref_mat.T
            vals = torch.topk(s, top_k, dim=1).values
            t1_list.append(vals[:, 0])
            t5_list.append(vals.mean(dim=1))
        return torch.cat(t1_list), torch.cat(t5_list)

    nn_fg1, nn_fg5 = nn_scores(z_deb, sup["fg_feats"])
    nn_bg1, nn_bg5 = nn_scores(z_deb, sup["bg_feats"])

    delta_sib8 = fg1 - bg8
    delta_auto75 = fg1 - bg_auto75

    delta_sib8_qcomp = query_competition_refine(
        delta_sib8, bg8_idx, sup["s8"].shape[0], z_raw, areas
    )
    delta_auto75_qcomp = query_competition_refine(
        delta_auto75, bg75_idx, sup["s_auto75"].shape[0], z_raw, areas
    )
    delta_auto75_qcomp_deb = query_competition_refine(
        delta_auto75, bg75_idx, sup["s_auto75"].shape[0], z_deb, areas
    )

    rule_specs = [
        (fg1 - bg1, False, 0.0),          # bg_1
        (fg1 - bg1, False, 0.05),         # bg_1_m05
        (fg1 - bg1, False, 0.10),         # bg_1_m10
        (fg1 - bg1, True, 0.0),           # bg_1_cand
        (nn_fg5 - nn_bg5, False, 0.0),    # nn_top5
        (nn_fg1 - nn_bg1, False, 0.0),    # nn_top1
        (fg1 - bg_rand8, False, 0.0),     # sib_rand_8
        (fg1 - bg4, False, 0.0),          # sib_4
        (delta_sib8, False, 0.0),         # sib_8
        (fg1 - bg16, False, 0.0),         # sib_16
        (fg1 - bg_auto70, False, 0.0),    # sib_auto70
        (delta_auto75, False, 0.0),       # sib_auto75
        (delta_sib8, True, 0.0),          # sib_8_cand
        (delta_auto75, True, 0.0),        # sib_auto75_cand
        (fg3 - bg8, False, 0.0),          # sib_8_fg3
        (fg_auto - bg_auto75, False, 0.0),# sib_auto75_fgauto
        (delta_sib8_qcomp, False, 0.0),   # sib_8_qcomp
        (delta_auto75_qcomp, False, 0.0), # sib_auto75_qcomp
        (delta_auto75_qcomp_deb, False, 0.0),  # sib_auto75_qcomp_deb
    ]
    assert len(rule_specs) == len(RULES) - 1

    grids = [e0_grid]
    n_sel = [int(e0_grid.sum().item())] if z_labels is None else [int((torch.bincount(lbl_t[e0_grid.flatten()], minlength=k) > 0).sum().item())]
    for score, restrict_cand, margin in rule_specs:
        rg, rc, gg, gc = emit_pair(score, restrict_cand=restrict_cand, margin=margin)
        grids.extend([rg, gg])
        n_sel.extend([rc, gc])

    extra = {}
    if save_assign:
        # 0 = target fg winner, 1..M = winning sibling id
        q_assign_8 = torch.where(delta_sib8 > 0, torch.zeros_like(bg8_idx), bg8_idx + 1)
        q_assign_75 = torch.where(delta_auto75 > 0, torch.zeros_like(bg75_idx), bg75_idx + 1)
        extra["assign_8"] = (q_assign_8 if lbl_t is None else q_assign_8[lbl_t]).reshape(64, 64).cpu().numpy().astype(np.int16)
        extra["assign_auto75"] = (q_assign_75 if lbl_t is None else q_assign_75[lbl_t]).reshape(64, 64).cpu().numpy().astype(np.int16)

    return grids, n_sel, extra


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

    # Import INSID3 from verified repo snapshot
    repo = exp_root / "area_e08b4be_01"
    sys.path.insert(0, str(repo))
    from models.insid3 import INSID3
    from utils.data import downsample_mask, load_image, load_mask

    # Load manifest & verify SHA-256
    manifest_bytes = (exp_root / "insid3_run01/full/manifest.jsonl").read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(manifest_bytes).hexdigest() == "a2e8b06d999bf007ce2660d77cd36f528a278c7676a2e3b38bd693ffb7908456"
    pairs = [json.loads(line) for line in manifest_bytes.splitlines()]
    assert len(pairs) == 2500

    # Map EXP-003 snapshots and EXP-005 carrier group indices
    snap003 = {int(f.stem): f for f in (exp_root / "exp003_tree_01").glob("*/snap/*.npz")}
    assert len(snap003) == 2500
    exp005_dir = exp_root / "exp005_deep_01"
    with np.load(exp005_dir / "counts2500.zip", allow_pickle=False) as c5:
        groups5 = list(c5["groups"])
    carrier_idx5 = {c: groups5.index(c) for c in CARRIERS[:3]}

    # Exact deterministic/TF32 flags matching EXP-005 prepare.py BEFORE building INSID3 positional basis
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

        # Load cached EXP-005 query features & partitions + EXP-003 support image/mask/gt
        feat5 = torch.load(exp005_dir / f"features/{i:04}.pt", map_location="cpu", weights_only=False)
        assert feat5["index"] == i
        raw_flat = F.normalize(feat5["raw"].cuda()[0].flatten(1).T.float(), p=2, dim=1)
        deb_flat = F.normalize(feat5["deb"].cuda()[0].flatten(1).T.float(), p=2, dim=1)
        cm_flat = torch.as_tensor(feat5["cm"].astype(bool).ravel(), device="cuda")
        ref_cached = feat5["ref"].cuda().float()  # (1024, 1)

        with np.load(exp005_dir / f"rows/{i:04}.npz") as r5:
            z5 = r5["z"]
            grid5 = np.unpackbits(r5["grid"], axis=1).reshape(-1, 64, 64).astype(bool)
            x5 = r5["X"]

        with np.load(snap003[i]) as s3:
            sup_img = Image.fromarray(s3["support"])
            sup_mask_np = s3["supmask"].astype(np.uint8)
            gt_packed = s3["gt"]
            query_img_np = s3["query"] if i in vis_set else None

        # Extract support debiased features (1 image forward, exact INSID3 preprocessing!)
        sup_tensor, _ = load_image(sup_img, model._transform, "cuda")  # (1, 3, 1024, 1024)
        sup_fmap = model._extract_features(sup_tensor.unsqueeze(0))    # (1, 1, 1024, 64, 64)
        sup_fmap_norm = F.normalize(sup_fmap, p=2, dim=2)
        sup_deb = model._debias_features(sup_fmap_norm)[:, 0]          # (1, 1024, 64, 64)

        sup_mask_t = load_mask(torch.from_numpy(sup_mask_np).float(), 1024, "cuda").unsqueeze(1)  # (1, 1, 1024, 1024)
        mask_s = downsample_mask(sup_mask_t, 64, 64).squeeze()  # (64, 64) bool
        assert mask_s.shape == (64, 64), mask_s.shape

        # Verify support prototype matches EXP-005 cached ref_prototype!
        fg_check = sup_deb[0, :, mask_s]
        if fg_check.shape[1] > 0:
            p_check = F.normalize(fg_check.mean(dim=1, keepdim=True), p=2, dim=0)
            cos_err = float((p_check.float() * ref_cached).sum().item())
            assert cos_err > 0.9999, (i, "ref_prototype mismatch", cos_err)

        sup = build_support_prototypes(sup_deb, mask_s, i)

        all_grids = []
        all_nsel = []
        vis_payload = {}
        for c_name in CARRIERS:
            if c_name == "patch":
                z_lbl = None
                e0_g = cm_flat.reshape(64, 64)
            else:
                idx5 = carrier_idx5[c_name]
                z_lbl = z5[idx5]
                e0_g = torch.as_tensor(grid5[idx5], device="cuda", dtype=torch.bool)
            grids_c, nsel_c, extra_c = eval_carrier(
                z_lbl, e0_g, raw_flat, deb_flat, cm_flat, sup, save_assign=(i in vis_set)
            )
            all_grids.extend(grids_c)
            all_nsel.extend(nsel_c)
            if i in vis_set and extra_c:
                vis_payload[f"{c_name}_assign_8"] = extra_c["assign_8"]
                vis_payload[f"{c_name}_assign_auto75"] = extra_c["assign_auto75"]

        grid_stack = torch.stack(all_grids)  # (156, 64, 64)
        pred_1024 = (
            F.interpolate(grid_stack[:, None].float(), size=(1024, 1024), mode="bilinear", align_corners=False)[:, 0]
            > 0.5
        )
        gt_1024 = torch.as_tensor(np.unpackbits(gt_packed).reshape(1024, 1024), device="cuda").bool()
        tp = (pred_1024 & gt_1024).sum((1, 2), dtype=torch.int32)
        fp = (pred_1024 & ~gt_1024).sum((1, 2), dtype=torch.int32)
        fn = (~pred_1024 & gt_1024).sum((1, 2), dtype=torch.int32)
        counts = torch.stack([tp, fp, fn], dim=1).cpu().numpy()  # (156, 3)

        # Verify E0 exact reproduction against EXP-005!
        for c_pos, c_name in enumerate(CARRIERS[:3]):
            e0_pos = c_pos * (1 + 2 * (len(RULES) - 1))
            idx5 = carrier_idx5[c_name]
            assert np.array_equal(counts[e0_pos], x5[idx5, 2]), (
                i, c_name, "E0 count mismatch", counts[e0_pos].tolist(), x5[idx5, 2].tolist()
            )

        tmp = row_path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(
                f,
                index=np.int32(i),
                counts=counts.astype(np.int32),
                nsel=np.asarray(all_nsel, dtype=np.int16),
                degenerate=np.bool_(sup["degenerate"]),
                n_fg=np.int16(sup["n_fg"]),
                n_bg=np.int16(sup["n_bg"]),
                m70=np.int16(0 if sup["degenerate"] else sup["m70"]),
                m75=np.int16(0 if sup["degenerate"] else sup["m75"]),
                m_fg75=np.int16(0 if sup["degenerate"] else sup["m_fg75"]),
            )
        tmp.replace(row_path)

        if i in vis_set:
            vis_payload.update(
                index=np.int32(i),
                query=query_img_np,
                support=np.asarray(sup_img),
                supmask=sup_mask_np.astype(bool),
                gt=gt_packed,
                grids=np.packbits(grid_stack.cpu().numpy().reshape(len(CONFIG_NAMES), -1), axis=1),
                sup_map_8=np.zeros((64, 64), np.int16) if sup["degenerate"] else sup["sup_map_8"],
                sup_map_auto75=np.zeros((64, 64), np.int16) if sup["degenerate"] else sup["sup_map_auto75"],
            )
            np.savez_compressed(vis_dir / f"{i:04}.npz", **vis_payload)

        done += 1
        if done <= 3 or done % 50 == 0 or i == args.hi - 1:
            elapsed = time.time() - start
            rate = done / max(elapsed, 1e-6)
            print(
                f"[{args.lo}:{args.hi}] i={i:04d} done={done}/{args.hi - args.lo} "
                f"elapsed={elapsed:.1f}s ({rate:.2f} ep/s) m75={0 if sup['degenerate'] else sup['m75']} "
                f"deg={sup['degenerate']}",
                flush=True,
            )


if __name__ == "__main__":
    main()
