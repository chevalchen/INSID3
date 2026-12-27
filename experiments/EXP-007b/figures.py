#!/usr/bin/env python3
"""Generate EXP-007b overview chart and case strips."""
from __future__ import annotations

import csv
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from run_exp007b import CONFIG_NAMES, OPERATORS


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

    w, h = 1520, 680
    im = Image.new("RGB", (2 * w, 2 * h), "white")
    draw = ImageDraw.Draw(im)
    ink, muted, grid = "#142c43", "#51677d", "#dfe6eb"

    def text(x, y, s, c=ink, sz=15, anchor="lm", bold=False):
        draw.text((2 * x, 2 * y), s, fill=c, font=get_font(sz, bold), anchor=anchor)

    def line(x, y, u, v, c=grid, width=1):
        draw.line((2 * x, 2 * y, 2 * u, 2 * v), fill=c, width=round(2 * width))

    text(34, 28, "EXP-007b  Foreground-Uncontaminated Debiasing & Scale-Invariant E0 (2500 Pairs)", ink, 20, bold=True)

    series = [
        ("deb80_m20", "E0 (mth=0.20)", "#8d99ae"),
        ("deb80_rel38", "E0 seed-rel (0.38)", "#175f9c"),
        ("deb80_blend", "E0 static+ctx blend", "#008475"),
        ("patch_nn5", "patch nn_top5", "#c86d51"),
    ]
    lx = 34
    for _, lbl, col in series:
        draw.rectangle((2 * lx, 2 * 60, 2 * (lx + 14), 2 * 74), fill=col)
        text(lx + 20, 67, lbl, ink, 13)
        lx += 205

    # Panel A: All 10 operators on deb_tau80 (Class-mIoU)
    left, right, top, bottom = 155, 860, 108, 635
    vals = [float(rows[f"A__{op}__{s}"]["C"]) for op in OPERATORS for s, _, _ in series]
    xmin = max(30, int(min(vals) // 5) * 5 - 2)
    xmax = int(max(vals) // 5 + 1) * 5 + 3

    def xval(v):
        return left + (v - xmin) / max(xmax - xmin, 1e-6) * (right - left)

    for xv in range(xmin, xmax + 1, 5):
        xp = xval(xv)
        line(xp, top, xp, bottom, grid, 1)
        text(xp, bottom + 18, f"{xv}", muted, 13, "mm")

    ref_v = float(rows["A__ident__deb80_m20"]["C"])
    line(xval(ref_v), top, xval(ref_v), bottom, "#cc4444", 1.5)
    text(xval(ref_v) + 4, top - 8, f"ident m20 ({ref_v:.2f})", "#cc4444", 12, "lm", True)

    row_h = (bottom - top) / len(OPERATORS)
    bar_h = (row_h * 0.78) / len(series)
    for oi, op in enumerate(OPERATORS):
        gy = top + oi * row_h + row_h * 0.11
        text(left - 10, gy + row_h * 0.39, op, ink, 12, "rm", oi == 0)
        for si, (ep, _, col) in enumerate(series):
            v = float(rows[f"A__{op}__{ep}"]["C"])
            y0 = gy + si * bar_h + 0.5
            y1 = y0 + bar_h - 1.5
            draw.rectangle((2 * left, 2 * y0, 2 * xval(v), 2 * y1), fill=col)
            if si in (1, 2):
                text(xval(v) + 4, (y0 + y1) / 2, f"{v:.2f}", ink, 10, "lm", True)

    # Panel B (Right): Size stratification (<5%, 5%-20%, >=20%) comparing ident_m20 vs best_C
    with (results_dir / "by_size_and_part.csv").open(encoding="utf-8-sig") as f:
        srows = {(r["axis"], r["level"], r["config"]): r for r in csv.DictReader(f)}
    audit = json.loads((results_dir / "audit.json").read_text(encoding="utf-8"))
    best_cfg = audit["best_non_oracle_C"]["config"]

    rleft, rright, rtop, rbot = 955, 1485, 130, 610
    text(920, 92, f"B   Part & Size Gain: ident m20 vs {best_cfg}", ink, 14, bold=True)
    slices = [
        ("size", "<5%"), ("size", "5%-20%"), ("size", ">=20%"),
        ("part", "NECK"), ("part", "TAIL"), ("part", "LEG"),
        ("part", "FACE"), ("part", "TORSO"), ("part", "WINGS"),
    ]
    bvals = [float(srows[(ax, lv, c)]["C"]) for ax, lv in slices for c in ("A__ident__deb80_m20", best_cfg)]
    bmin = max(20, int(min(bvals) // 5) * 5 - 2)
    bmax = int(max(bvals) // 5 + 1) * 5 + 3

    def bx(v):
        return rleft + (v - bmin) / max(bmax - bmin, 1e-6) * (rright - rleft)

    for xv in range(bmin, bmax + 1, 10):
        line(bx(xv), rtop, bx(xv), rbot, grid, 1)
        text(bx(xv), rbot + 18, f"{xv}", muted, 12, "mm")

    sh = (rbot - rtop) / len(slices)
    for si, (ax, lv) in enumerate(slices):
        gy = rtop + si * sh + sh * 0.16
        bh = sh * 0.32
        v0 = float(srows[(ax, lv, "A__ident__deb80_m20")]["C"])
        v1 = float(srows[(ax, lv, best_cfg)]["C"])
        text(rleft - 10, gy + bh, lv, ink, 12, "rm", True)
        draw.rectangle((2 * rleft, 2 * gy, 2 * bx(v0), 2 * (gy + bh - 1)), fill="#8d99ae")
        draw.rectangle((2 * rleft, 2 * (gy + bh + 1), 2 * bx(v1), 2 * (gy + 2 * bh)), fill="#008475")
        d = v1 - v0
        col = "#006d5b" if d >= 0 else "#b5171e"
        text(bx(max(v0, v1)) + 6, gy + bh, f"{v1:.1f} ({d:+.2f})", col, 11, "lm", True)

    fig_dir.mkdir(parents=True, exist_ok=True)
    im.resize((w, h), Image.Resampling.LANCZOS).save(fig_dir / "overview.png", optimize=True)


def draw_cases(vis_dir: Path, results_dir: Path, fig_dir: Path) -> None:
    if not vis_dir.exists():
        return
    audit = json.loads((results_dir / "audit.json").read_text(encoding="utf-8"))
    best_cfg = audit["best_non_oracle_C"]["config"]
    id_idx = CONFIG_NAMES.index("A__ident__deb80_m20")
    best_idx = CONFIG_NAMES.index(best_cfg)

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
            gt = np.unpackbits(z["gt"]).reshape(1024, 1024).astype(bool)
            grids = np.unpackbits(z["grids"], axis=1).reshape(len(CONFIG_NAMES), 64, 64).astype(bool)
            m0 = np.asarray(Image.fromarray(grids[id_idx].astype(np.uint8) * 255).resize((1024, 1024), Image.BILINEAR)) > 127
            m1 = np.asarray(Image.fromarray(grids[best_idx].astype(np.uint8) * 255).resize((1024, 1024), Image.BILINEAR)) > 127
            panels = [
                overlay_mask(z["support"], z["supmask"].astype(bool), "#40edce"),
                overlay_mask(z["query"], gt, "#40edce"),
                overlay_mask(z["query"], m0, "#ffbf44"),
                overlay_mask(z["query"], m1, "#66baff"),
            ]
            height = max(p.height for p in panels)
            strip = Image.new("RGB", (sum(p.width for p in panels) + 12, height), "white")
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
