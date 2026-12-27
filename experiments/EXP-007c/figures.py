#!/usr/bin/env python3
"""Generate EXP-007c Fold 0 + Fold 1 (Pre-CRF & Post-CRF) overview figure."""
from __future__ import annotations

import csv
import os
import sys
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from run_exp007c import METHODS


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
    with (results_dir / "summary_2fold.csv").open(encoding="utf-8-sig") as f:
        rows = {r["config"]: r for r in csv.DictReader(f)}

    labels = {
        "insid3_orig": "INSID3 orig (tau60)",
        "deb_tau80_ident": "EXP-005 deb_tau80",
        "deb_tau80_ident_m12": "deb_tau80 (mth=0.12 ctrl)",
        "deb_tau80_nocent_ww015_rel30": "Dir2 nocent ZCA (inductive)",
        "deb_tau80_bgc05_ww015_rel30": "Dir2 bgc05 ZCA (inductive)",
        "deb_tau80_qbg10_ww015_cm_only": "Dir2 cm_only (E0 unchanged)",
        "deb_tau80_qbg05_ww015_m12": "Dir2 qbg05 ZCA (a=0.15)",
        "deb_tau80_qbg05_ww040_m12": "Dir2 qbg05 ZCA (a=0.40)",
    }

    w, h = 1520, 620
    im = Image.new("RGB", (2 * w, 2 * h), "white")
    draw = ImageDraw.Draw(im)
    ink, muted, grid = "#142c43", "#51677d", "#dfe6eb"

    def text(x, y, s, c=ink, sz=14, anchor="lm", bold=False):
        draw.text((2 * x, 2 * y), s, fill=c, font=get_font(sz, bold), anchor=anchor)

    def line(x, y, u, v, c=grid, width=1):
        draw.line((2 * x, 2 * y, 2 * u, 2 * v), fill=c, width=round(2 * width))

    text(34, 28, "EXP-007c  Direction 2 Full Evaluation: PASCAL-Part Fold 0 (2500) & Fold 1 (959) — Pre-CRF & Official CRF", ink, 19, bold=True)
    draw.rectangle((2 * 34, 2 * 56, 2 * 50, 2 * 70), fill="#5b8fb9")
    text(58, 63, "Pre-CRF", ink, 13)
    draw.rectangle((2 * 145, 2 * 56, 2 * 161, 2 * 70), fill="#008475")
    text(169, 63, "Official Post-CRF", ink, 13)

    panels = [
        ("Fold 0: Animals (2500 pairs, 31 cls)", "fold0_C", 235, 635),
        ("Fold 1: Indoor (959 pairs, 4 cls)", "fold1_C", 685, 1085),
        ("2-Fold Unweighted Mean", "mean_2fold_C", 1135, 1495),
    ]
    top, bottom = 115, 565

    for pi, (title, col_key, left, right) in enumerate(panels):
        text((left + right) / 2, 92, title, ink, 15, "mm", True)
        vals = [float(rows[f"{m}__{st}"][col_key]) for m in METHODS for st in ("pre", "crf")]
        xmin = max(30, int(min(vals) // 5) * 5 - 2)
        xmax = int(max(vals) // 5 + 1) * 5 + 4

        def xv(v):
            return left + (v - xmin) / max(xmax - xmin, 1e-6) * (right - left)

        for xtick in range(xmin, xmax + 1, 5):
            xp = xv(xtick)
            line(xp, top, xp, bottom, grid, 1)
            text(xp, bottom + 18, f"{xtick}", muted, 12, "mm")

        ref_crf = float(rows["deb_tau80_ident__crf"][col_key])
        line(xv(ref_crf), top, xv(ref_crf), bottom, "#cc4444", 1.5)

        rh = (bottom - top) / len(METHODS)
        bh = rh * 0.34
        for mi, m in enumerate(METHODS):
            gy = top + mi * rh + rh * 0.14
            if pi == 0:
                text(left - 10, gy + bh, labels[m], ink, 12, "rm", mi in (0, 1, 7))
            v_pre = float(rows[f"{m}__pre"][col_key])
            v_crf = float(rows[f"{m}__crf"][col_key])
            draw.rectangle((2 * left, 2 * gy, 2 * xv(v_pre), 2 * (gy + bh - 1)), fill="#5b8fb9")
            draw.rectangle((2 * left, 2 * (gy + bh + 1), 2 * xv(v_crf), 2 * (gy + 2 * bh)), fill="#008475")
            text(xv(v_pre) + 4, gy + bh * 0.5, f"{v_pre:.2f}", muted, 10, "lm")
            text(xv(v_crf) + 4, gy + bh * 1.5, f"{v_crf:.2f}", ink, 10, "lm", True)

    fig_dir.mkdir(parents=True, exist_ok=True)
    im.resize((w, h), Image.Resampling.LANCZOS).save(fig_dir / "overview.png", optimize=True)


def main():
    base = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parent
    draw_overview(base / "results", base / "figures")
    print("figures saved to", base / "figures")


if __name__ == "__main__":
    main()
