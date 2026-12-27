#!/usr/bin/env python3
"""Generate EXP-007 overview charts (M-only operators + 2x2 matched-K tree ablation) and case strips."""
from __future__ import annotations

import csv
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from run_exp007 import CONFIG_NAMES, MATCHED_KS, NEW_TREES, OPERATORS


@lru_cache(None)
def get_font(size: int, bold: bool = False):
    candidates = [
        os.getenv("CHART_FONT"),
        "msyhbd.ttc" if bold else "msyh.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "DejaVuSans.ttf",
    ]
    for name in candidates:
        if not name:
            continue
        try:
            return ImageFont.truetype(name, size * 2)
        except OSError:
            pass
    return ImageFont.load_default()


def draw_overview(results_dir: Path, fig_dir: Path) -> None:
    with (results_dir / "summary.csv").open(encoding="utf-8-sig") as f:
        rows = {r["config"]: r for r in csv.DictReader(f)}

    w, h = 1560, 760
    im = Image.new("RGB", (2 * w, 2 * h), "white")
    draw = ImageDraw.Draw(im)
    ink, muted, grid = "#142c43", "#51677d", "#dfe6eb"

    def text(x, y, s, c=ink, sz=15, anchor="lm", bold=False):
        draw.text((2 * x, 2 * y), s, fill=c, font=get_font(sz, bold), anchor=anchor)

    def line(x, y, u, v, c=grid, width=1):
        draw.line((2 * x, 2 * y, 2 * u, 2 * v), fill=c, width=round(2 * width))

    text(34, 28, "EXP-007  Support-Conditioned Dynamic Contextual Debiasing (2500 Pairs, Pre-CRF)", ink, 21, bold=True)

    # Panel A (Left): Block 1A M-only across selected operators on deb80_e0, tau60_e0, patch_nn5
    sel_ops = [
        ("ident", "ident (INSID3)"),
        ("sup_center", "sup_center"),
        ("img_center", "img_center"),
        ("ctx_proj_4", "ctx_proj_4"),
        ("bg_proj_4", "bg_proj_4"),
        ("prot_proj_4", "prot_proj_4"),
        ("w_sup_015", "w_sup_015"),
        ("w_sup_015_imgc", "w_sup+imgc"),
        ("w_within_015_imgc", "w_within+imgc"),
        ("w_self_015", "w_self_015"),
    ]
    series_a = [
        ("deb80_e0", "deb_tau80 E0", "#175f9c"),
        ("tau60_e0", "tau60 E0", "#008475"),
        ("patch_nn5", "patch nn_top5", "#c86d51"),
    ]
    left, right, top, bottom = 148, 760, 118, 690
    text(34, 72, "A   M-only: Contextual Debiasing on Fixed Partitions & Patch (Class-mIoU %)", ink, 16, bold=True)
    lx = 34
    for _, lbl, col in series_a:
        draw.rectangle((2 * lx, 2 * 90, 2 * (lx + 14), 2 * 104), fill=col)
        text(lx + 20, 97, lbl, ink, 13)
        lx += 165

    vals_a = [float(rows[f"op__{op}__{ep}"]["C"]) for op, _ in sel_ops for ep, _, _ in series_a]
    xmin = max(20, int(min(vals_a) // 5) * 5 - 2)
    xmax = int(max(vals_a) // 5 + 1) * 5 + 3

    def xval(v):
        return left + (v - xmin) / max(xmax - xmin, 1e-6) * (right - left)

    for xv in range(xmin, xmax + 1, 5):
        xp = xval(xv)
        line(xp, top, xp, bottom, grid, 1)
        text(xp, bottom + 18, f"{xv}", muted, 13, "mm")

    ref_deb80 = float(rows["op__ident__deb80_e0"]["C"])
    line(xval(ref_deb80), top, xval(ref_deb80), bottom, "#cc4444", 1.5)
    text(xval(ref_deb80) + 4, top - 8, f"ident deb80 ({ref_deb80:.2f})", "#cc4444", 12, "lm", True)

    row_h = (bottom - top) / len(sel_ops)
    bar_h = (row_h * 0.74) / len(series_a)
    for oi, (op, lbl) in enumerate(sel_ops):
        gy = top + oi * row_h + row_h * 0.13
        text(left - 10, gy + row_h * 0.37, lbl, ink, 13, "rm", oi == 0)
        for si, (ep, _, col) in enumerate(series_a):
            v = float(rows[f"op__{op}__{ep}"]["C"])
            y0 = gy + si * bar_h + 1
            y1 = y0 + bar_h - 2
            x1 = xval(v)
            draw.rectangle((2 * left, 2 * y0, 2 * x1, 2 * y1), fill=col)
            text(x1 + 5, (y0 + y1) / 2, f"{v:.2f}", ink, 11, "lm", si == 0)

    # Panel B (Right Top): Matched-K Oracle A_cluster (K=20, 45, 75)
    # Panel C (Right Bottom): Matched-K End-to-End E0 (C-only vs C+M)
    trees = [("deb_tree", "deb_tree (static)", "#51677d")] + [
        ("T_prot4", "T_prot4 (fg-prot)", "#008475"),
        ("T_wsup", "T_wsup (sup ZCA)", "#175f9c"),
        ("T_wwithin", "T_wwithin (LDA ZCA)", "#b68321"),
        ("T_wself", "T_wself (self ZCA)", "#6b3fa0"),
    ]
    rleft, rright = 860, 1525

    # Panel B: Oracle A_cluster vs K
    btop, bbot = 128, 370
    text(820, 72, "B   Clustering Geometry: Oracle A_cluster at Matched K", ink, 16, bold=True)
    lx = 820
    for _, lbl, col in trees:
        draw.rectangle((2 * lx, 2 * 90, 2 * (lx + 12), 2 * 102), fill=col)
        text(lx + 16, 96, lbl, ink, 11)
        lx += 142

    ovals = [float(rows[f"tree__{t}__K{k}__oracle"]["C"]) for t, _, _ in trees for k in MATCHED_KS]
    oymin = int(min(ovals) // 5) * 5 - 2
    oymax = int(max(ovals) // 5 + 1) * 5 + 2

    def oy(v):
        return bbot - (v - oymin) / max(oymax - oymin, 1e-6) * (bbot - btop)

    for yv in range(oymin, oymax + 1, 5):
        line(rleft, oy(yv), rright, oy(yv), grid, 1)
        text(rleft - 10, oy(yv), f"{yv}", muted, 12, "rm")

    gw = (rright - rleft) / len(MATCHED_KS)
    bw = (gw * 0.78) / len(trees)
    for ki, k in enumerate(MATCHED_KS):
        gx = rleft + ki * gw + gw * 0.11
        text(gx + gw * 0.39, bbot + 18, f"K = {k}", ink, 13, "mm", True)
        for ti, (t, _, col) in enumerate(trees):
            v = float(rows[f"tree__{t}__K{k}__oracle"]["C"])
            x0 = gx + ti * bw + 1
            x1 = x0 + bw - 2
            draw.rectangle((2 * x0, 2 * oy(v), 2 * x1, 2 * bbot), fill=col)
            text((x0 + x1) / 2, oy(v) - 8, f"{v:.1f}", ink, 10, "mm")

    # Panel C: Matched-K E0 (C-only ident vs C+M self_m20) at K=45 & K=75
    ctop, cbot = 450, 690
    text(820, 418, "C   2x2 Ablation: C-only (E0_ident) vs C+M (E0_self_m20) at K=45 & K=75", ink, 16, bold=True)
    c_items = []
    for k in (45, 75):
        c_items.append((f"K{k} deb", f"tree__deb_tree__K{k}__E0_ident", None, "#51677d"))
        for t, lbl, col in trees[1:]:
            short = t.replace("T_", "")
            c_items.append((f"K{k} {short}", f"tree__{t}__K{k}__E0_ident", f"tree__{t}__K{k}__E0_self_m20", col))

    cvals = []
    for _, c1, c2, _ in c_items:
        cvals.append(float(rows[c1]["C"]))
        if c2:
            cvals.append(float(rows[c2]["C"]))
    cymin = max(20, int(min(cvals) // 5) * 5 - 2)
    cymax = int(max(cvals) // 5 + 1) * 5 + 2

    def cy(v):
        return cbot - (v - cymin) / max(cymax - cymin, 1e-6) * (cbot - ctop)

    for yv in range(cymin, cymax + 1, 5):
        line(rleft, cy(yv), rright, cy(yv), grid, 1)
        text(rleft - 10, cy(yv), f"{yv}", muted, 12, "rm")
    if cymin <= ref_deb80 <= cymax:
        line(rleft, cy(ref_deb80), rright, cy(ref_deb80), "#cc4444", 1.5)

    step = (rright - rleft) / len(c_items)
    for ii, (lbl, c1, c2, col) in enumerate(c_items):
        gx = rleft + ii * step + 6
        v1 = float(rows[c1]["C"])
        w1 = (step - 14) / (2 if c2 else 1)
        draw.rectangle((2 * gx, 2 * cy(v1), 2 * (gx + w1 - 1), 2 * cbot), fill=col)
        text(gx + w1 / 2, cy(v1) - 8, f"{v1:.1f}", ink, 9, "mm")
        if c2:
            v2 = float(rows[c2]["C"])
            draw.rectangle((2 * (gx + w1 + 1), 2 * cy(v2), 2 * (gx + 2 * w1), 2 * cbot), fill="#e07a5f")
            text(gx + 1.5 * w1, cy(v2) - 8, f"{v2:.1f}", "#9b2226", 9, "mm", True)
        text(gx + (w1 if c2 else w1 / 2), cbot + 16, lbl, ink, 10, "mm")

    fig_dir.mkdir(parents=True, exist_ok=True)
    im.resize((w, h), Image.Resampling.LANCZOS).save(fig_dir / "overview.png", optimize=True)


def draw_cases(vis_dir: Path, results_dir: Path, fig_dir: Path) -> None:
    if not vis_dir.exists():
        return
    audit = json.loads((results_dir / "audit.json").read_text(encoding="utf-8"))
    best_cfg = audit["best_non_oracle"]["config"]
    ident_idx = CONFIG_NAMES.index("op__ident__deb80_e0")
    best_idx = CONFIG_NAMES.index(best_cfg)

    rng = np.random.default_rng(7)
    palette = rng.integers(40, 235, size=(64, 3), dtype=np.uint8)

    def colorize_clusters(img_np: np.ndarray, lbl_map: np.ndarray) -> Image.Image:
        im = Image.fromarray(img_np).convert("RGB")
        target = (round(240 * im.width / max(im.size)), round(240 * im.height / max(im.size)))
        im = im.resize(target, Image.Resampling.LANCZOS)
        rgb = palette[lbl_map % len(palette)]
        ov = Image.fromarray(rgb).resize(target, Image.Resampling.NEAREST)
        return Image.blend(im, ov, 0.45)

    def overlay_mask(img_np: np.ndarray, mask: np.ndarray, color: str) -> Image.Image:
        im = Image.fromarray(img_np).convert("RGB")
        target = (round(240 * im.width / max(im.size)), round(240 * im.height / max(im.size)))
        im = im.resize(target, Image.Resampling.LANCZOS)
        alpha = Image.fromarray(np.uint8(mask) * 255).resize(target, Image.Resampling.NEAREST)
        outer = alpha.filter(ImageFilter.MaxFilter(3))
        inner = alpha.filter(ImageFilter.MinFilter(3))
        blend = Image.blend(im, Image.new("RGB", target, color), 0.45)
        layer = Image.composite(blend, im, alpha)
        outline = Image.fromarray(np.asarray(outer) - np.asarray(inner))
        return Image.composite(Image.new("RGB", target, color), layer, outline)

    fig_dir.mkdir(parents=True, exist_ok=True)
    for f in sorted(vis_dir.glob("*.npz")):
        with np.load(f) as z:
            idx = int(z["index"])
            sup_img = z["support"]
            sup_mask = z["supmask"].astype(bool)
            qry_img = z["query"]
            gt = np.unpackbits(z["gt"]).reshape(1024, 1024).astype(bool)
            grids = np.unpackbits(z["grids"], axis=1).reshape(len(CONFIG_NAMES), 64, 64).astype(bool)
            deb_k45 = z["deb_K45"]
            ww_k45 = z["T_wwithin_K45"]

            id_m = np.asarray(Image.fromarray(grids[ident_idx].astype(np.uint8) * 255).resize((1024, 1024), Image.BILINEAR)) > 127
            best_m = np.asarray(Image.fromarray(grids[best_idx].astype(np.uint8) * 255).resize((1024, 1024), Image.BILINEAR)) > 127

            panels = [
                overlay_mask(sup_img, sup_mask, "#40edce"),
                overlay_mask(qry_img, gt, "#40edce"),
                colorize_clusters(qry_img, deb_k45),
                colorize_clusters(qry_img, ww_k45),
                overlay_mask(qry_img, id_m, "#ffbf44"),
                overlay_mask(qry_img, best_m, "#66baff"),
            ]
            height = max(p.height for p in panels)
            strip = Image.new("RGB", (sum(p.width for p in panels) + 20, height), "white")
            x = 0
            for p in panels:
                strip.paste(p, (x, (height - p.height) // 2))
                x += p.width + 4
            strip.save(fig_dir / f"case_{idx:04}.png", optimize=True)


def main():
    base = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parent
    draw_overview(base / "results", base / "figures")
    draw_cases(base / "vis", base / "results", base / "figures")
    print("figures saved to", base / "figures")


if __name__ == "__main__":
    main()
