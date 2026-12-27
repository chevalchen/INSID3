#!/usr/bin/env python3
"""Generate EXP-006 overview bar/dot chart and sibling-competition mechanism case strips."""
from __future__ import annotations

import csv
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from run_exp006 import CARRIERS, CONFIG_NAMES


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

    methods = [
        ("E0", "E0 (INSID3)", "#51677d"),
        ("bg_1__guard", "bg_1 (single neg)", "#a67c52"),
        ("sib_rand_8__guard", "sib_rand_8 (ctrl)", "#c86d51"),
        ("nn_top5__guard", "nn_top5 (unstruct)", "#b68321"),
        ("sib_8__guard", "sib_8 (siblings)", "#175f9c"),
        ("sib_auto75__guard", "sib_auto75 (auto)", "#008475"),
        ("sib_auto75_qcomp__guard", "auto75 + qcomp", "#6b3fa0"),
    ]

    w, h = 1480, 620
    im = Image.new("RGB", (2 * w, 2 * h), "white")
    draw = ImageDraw.Draw(im)
    ink, muted, grid = "#142c43", "#51677d", "#dfe6eb"

    def text(x, y, s, c=ink, sz=16, anchor="lm", bold=False):
        draw.text((2 * x, 2 * y), s, fill=c, font=get_font(sz, bold), anchor=anchor)

    def line(x, y, u, v, c=grid, width=1):
        draw.line((2 * x, 2 * y, 2 * u, 2 * v), fill=c, width=round(2 * width))

    text(36, 30, "EXP-006  Self-Induced Sibling-Part Competition across 4 Query Carriers (Guard Mode)", ink, 22, bold=True)

    # Legend
    lx = 36
    for _, lbl, col in methods:
        draw.rectangle((2 * lx, 2 * 64, 2 * (lx + 16), 2 * 80), fill=col)
        text(lx + 22, 72, lbl, ink, 14)
        lx += 205

    # Panel A: Class-mIoU (left), Panel B: Pair-Mean IoU (right)
    panels = [
        ("A   Class-mIoU (%)", "C", 82, 710),
        ("B   Per-Episode Mean IoU (%)", "pair_mean", 815, 1445),
    ]
    top, bottom = 128, 535

    for title, metric, left, right in panels:
        text(left, 102, title, ink, 18, bold=True)
        vals = [float(rows[f"{c}__{m}"][metric]) for c in CARRIERS for m, _, _ in methods]
        ymin = max(20, int(min(vals) // 5) * 5 - 2)
        ymax = int(max(vals) // 5 + 1) * 5 + 2

        def yval(v):
            return bottom - (v - ymin) / max(ymax - ymin, 1e-6) * (bottom - top)

        for yv in range(ymin, ymax + 1, 5):
            yp = yval(yv)
            line(left, yp, right, yp, grid, 1)
            text(left - 12, yp, f"{yv}", muted, 14, "rm")

        # Reference dashed-style line for EXP-005 best (51.61 / 52.06)
        ref_v = 51.61 if metric == "C" else 52.06
        if ymin <= ref_v <= ymax:
            yp = yval(ref_v)
            line(left, yp, right, yp, "#cc4444", 1.5)
            text(right - 4, yp - 10, f"EXP-005 best ({ref_v:.2f})", "#cc4444", 12, "rm", True)

        group_w = (right - left) / len(CARRIERS)
        bar_w = (group_w * 0.78) / len(methods)
        for ci, c in enumerate(CARRIERS):
            gx = left + ci * group_w + group_w * 0.11
            text(gx + group_w * 0.39, bottom + 28, c, ink, 15, "mm", True)
            for mi, (m, _, col) in enumerate(methods):
                v = float(rows[f"{c}__{m}"][metric])
                x0 = gx + mi * bar_w + 1
                x1 = x0 + bar_w - 2
                y0 = yval(v)
                draw.rectangle((2 * x0, 2 * y0, 2 * x1, 2 * bottom), fill=col)
                if mi in (0, 4, 5, 6):
                    text((x0 + x1) / 2, y0 - 9, f"{v:.1f}", ink, 11, "mm", mi >= 4)

    fig_dir.mkdir(parents=True, exist_ok=True)
    im.resize((w, h), Image.Resampling.LANCZOS).save(fig_dir / "overview.png", optimize=True)


def draw_cases(vis_dir: Path, results_dir: Path, fig_dir: Path) -> None:
    if not vis_dir.exists():
        return
    audit = json.loads((results_dir / "audit.json").read_text(encoding="utf-8"))
    best_cfg = audit["best_overall_guard"]["config"]
    best_carrier = best_cfg.split("__")[0]
    if best_carrier == "patch":
        best_carrier = "deb_tau80"
    e0_idx = CONFIG_NAMES.index(f"{best_carrier}__E0")
    best_idx = CONFIG_NAMES.index(best_cfg)

    palette = [
        (64, 237, 206),   # 0: target fg (cyan)
        (230, 97, 1),     # 1..8 siblings
        (94, 60, 153),
        (253, 184, 99),
        (178, 171, 210),
        (215, 25, 28),
        (44, 123, 182),
        (171, 217, 233),
        (166, 217, 106),
        (244, 109, 67),
        (102, 189, 99),
        (254, 224, 139),
        (50, 136, 189),
    ]

    def colorize_map(img_np: np.ndarray, label_map: np.ndarray) -> Image.Image:
        im = Image.fromarray(img_np).convert("RGB")
        target = (round(240 * im.width / max(im.size)), round(240 * im.height / max(im.size)))
        im = im.resize(target, Image.Resampling.LANCZOS)
        rgb = np.zeros((*label_map.shape, 3), dtype=np.uint8)
        for v in np.unique(label_map):
            rgb[label_map == v] = palette[int(v) % len(palette)]
        ov = Image.fromarray(rgb).resize(target, Image.Resampling.NEAREST)
        return Image.blend(im, ov, 0.48)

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
            qry_img = z["query"]
            gt = np.unpackbits(z["gt"]).reshape(1024, 1024).astype(bool)
            grids = np.unpackbits(z["grids"], axis=1).reshape(len(CONFIG_NAMES), 64, 64).astype(bool)
            sup_sib = z["sup_map_8"]
            qry_assign = z[f"{best_carrier}_assign_8"]

            e0_m = np.asarray(Image.fromarray(grids[e0_idx].astype(np.uint8) * 255).resize((1024, 1024), Image.BILINEAR)) > 127
            best_m = np.asarray(Image.fromarray(grids[best_idx].astype(np.uint8) * 255).resize((1024, 1024), Image.BILINEAR)) > 127

            panels = [
                colorize_map(sup_img, sup_sib),
                overlay_mask(qry_img, gt, "#40edce"),
                colorize_map(qry_img, qry_assign),
                overlay_mask(qry_img, e0_m, "#ffbf44"),
                overlay_mask(qry_img, best_m, "#66baff"),
            ]
            height = max(p.height for p in panels)
            strip = Image.new("RGB", (sum(p.width for p in panels) + 16, height), "white")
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
