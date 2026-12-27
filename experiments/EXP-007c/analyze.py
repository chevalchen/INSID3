#!/usr/bin/env python3
"""Collect Fold 0 (2500) & Fold 1 (959) counts and produce unified tables, per-class CSVs, and CIs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

from run_exp007c import CONFIG_NAMES, METHODS


def iou_pct(arr: np.ndarray) -> np.ndarray:
    return 100.0 * arr[..., 0] / np.clip(arr.sum(-1), 1, None)


def wdl(diff: np.ndarray) -> tuple[int, int, int]:
    return (
        int((diff > 1e-8).sum()),
        int((np.abs(diff) <= 1e-8).sum()),
        int((diff < -1e-8).sum()),
    )


def fmt(v):
    if isinstance(v, (float, np.floating)):
        return f"{v:.7f}" if np.isfinite(v) else ""
    return v


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: fmt(v) for k, v in r.items()})


def bootstrap_ci(counts: np.ndarray, parts: np.ndarray, queries: np.ndarray, seed: int, draws: int = 1000):
    u, idx = np.unique(queries, return_inverse=True)
    weights = np.random.default_rng(seed).multinomial(len(u), np.full(len(u), 1.0 / len(u)), size=draws)
    cls_list = np.unique(parts)
    macro = np.zeros((draws, counts.shape[1]), dtype=np.float64)
    for c in cls_list:
        m = parts == c
        w = weights[:, idx[m]].astype(np.float64)
        # Skip rare draw if a tiny class gets 0 weight (won't happen on n>=200/class)
        valid = w.sum(1) > 0
        agg = (w @ counts[m].reshape(m.sum(), -1)).reshape(draws, -1, 3)
        cls_v = iou_pct(agg)
        if not valid.all():
            cls_v[~valid] = cls_v[valid].mean(0)
        macro += cls_v
    macro /= len(cls_list)
    ep_iou = iou_pct(counts)
    w_all = weights[:, idx].astype(np.float64)
    pair_boot = (w_all @ ep_iou) / w_all.sum(1, keepdims=True)
    return macro, pair_boot


def collect_fold(fold: int, out_dir: Path, exp_root: Path) -> Path:
    if fold == 0:
        manifest_bytes = (exp_root / "insid3_run01/full/manifest.jsonl").read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(manifest_bytes).hexdigest() == "a2e8b06d999bf007ce2660d77cd36f528a278c7676a2e3b38bd693ffb7908456"
        pairs = [json.loads(line) for line in manifest_bytes.splitlines()]
        n_total = 2500
    else:
        pairs = [json.loads(line) for line in (out_dir / "fold1_manifest.jsonl").read_text(encoding="utf-8").splitlines()]
        n_total = 959
    assert len(pairs) == n_total

    counts_list, k60_list, k80_list = [], [], []
    rows_dir = out_dir / f"rows_fold{fold}"
    for i in range(n_total):
        p = rows_dir / f"{i:04}.npz"
        assert p.exists(), f"Missing fold{fold} row {i}"
        with np.load(p) as z:
            assert int(z["index"]) == i
            counts_list.append(z["counts"])
            k60_list.append(int(z["k_tau60"]))
            k80_list.append(int(z["k_deb80"]))

    dest = out_dir / f"counts_fold{fold}.zip"
    with dest.open("wb") as f:
        np.savez_compressed(
            f,
            index=np.arange(n_total, dtype=np.int32),
            part=np.array([r["part"] for r in pairs]),
            query=np.array([r["query"] for r in pairs]),
            support=np.array([r["support"] for r in pairs]),
            configs=np.array(CONFIG_NAMES),
            counts=np.stack(counts_list).astype(np.int32),
            k_tau60=np.array(k60_list, dtype=np.int16),
            k_deb80=np.array(k80_list, dtype=np.int16),
        )
    return dest


def analyze_fold(fold: int, archive: Path, results_dir: Path) -> tuple[list[dict], list[dict], dict]:
    with np.load(archive, allow_pickle=False) as d:
        configs = list(d["configs"])
        assert configs == CONFIG_NAMES
        parts = d["part"]
        queries = d["query"]
        X = d["counts"].astype(np.int64)
        k60 = d["k_tau60"].astype(np.float64)
        k80 = d["k_deb80"].astype(np.float64)

    ix = configs.index
    ep_iou = iou_pct(X)
    cls_list = np.unique(parts)
    cls_iou = iou_pct(np.stack([X[parts == c].sum(0) for c in cls_list]))
    C = cls_iou.mean(0)

    if fold == 0:
        assert round(float(C[ix("insid3_orig__pre")]), 2) == 45.10, C[ix("insid3_orig__pre")]
        assert round(float(C[ix("deb_tau80_ident__pre")]), 2) == 51.61, C[ix("deb_tau80_ident__pre")]

    summary_rows = []
    for j, cfg in enumerate(configs):
        method, stage = cfg.split("__")
        ref_orig = ix(f"insid3_orig__{stage}")
        ref_deb = ix(f"deb_tau80_ident__{stage}")
        tp, fp, fn = X[:, j].sum(0)
        summary_rows.append(
            dict(
                fold=fold,
                fold_name="animals" if fold == 0 else "indoor",
                config=cfg,
                method=method,
                stage=stage,
                n=int(len(parts)),
                n_query=int(len(np.unique(queries))),
                n_class=int(len(cls_list)),
                C=float(C[j]),
                vs_insid3=float(C[j] - C[ref_orig]),
                vs_deb80=float(C[j] - C[ref_deb]),
                pair_mean=float(ep_iou[:, j].mean()),
                precision=100.0 * tp / max(1, tp + fp),
                recall=100.0 * tp / max(1, tp + fn),
                empty=int((X[:, j, :2].sum(-1) == 0).sum()),
            )
        )

    cls_rows = []
    for ci, cname in enumerate(cls_list):
        m = parts == cname
        for j, cfg in enumerate(configs):
            method, stage = cfg.split("__")
            tp, fp, fn = X[m, j].sum(0)
            cls_rows.append(
                dict(
                    fold=fold,
                    part=cname,
                    n=int(m.sum()),
                    config=cfg,
                    method=method,
                    stage=stage,
                    iou=float(cls_iou[ci, j]),
                    pair_mean=float(ep_iou[m, j].mean()),
                    precision=100.0 * tp / max(1, tp + fp),
                    recall=100.0 * tp / max(1, tp + fn),
                    empty=int((X[m, j, :2].sum(-1) == 0).sum()),
                )
            )
    write_csv(results_dir / f"fold{fold}_classes.csv", cls_rows)

    boot, pboot = bootstrap_ci(X, parts, queries, seed=2073 + fold)
    contrasts = []

    def compare(q: str, m_cfg: str, r_cfg: str):
        j, k = ix(m_cfg), ix(r_cfg)
        diff = ep_iou[:, j] - ep_iou[:, k]
        lo, hi = np.quantile(boot[:, j] - boot[:, k], [0.025, 0.975])
        plo, phi = np.quantile(pboot[:, j] - pboot[:, k], [0.025, 0.975])
        w, t, l = wdl(diff)
        contrasts.append(
            dict(
                fold=fold,
                question=q,
                method=m_cfg,
                reference=r_cfg,
                delta=float(C[j] - C[k]),
                low=float(lo),
                high=float(hi),
                pair_delta=float(diff.mean()),
                pair_low=float(plo),
                pair_high=float(phi),
                empty_method=int((X[:, j, :2].sum(-1) == 0).sum()),
                empty_ref=int((X[:, k, :2].sum(-1) == 0).sum()),
                win=w,
                tie=t,
                loss=l,
            )
        )

    for stage in ("pre", "crf"):
        for m in METHODS[1:]:
            compare(f"vs_insid3__{stage}__{m}", f"{m}__{stage}", f"insid3_orig__{stage}")
        for m in METHODS[2:]:
            compare(f"vs_deb80__{stage}__{m}", f"{m}__{stage}", f"deb_tau80_ident__{stage}")
    for m in METHODS:
        compare(f"crf_gain__{m}", f"{m}__crf", f"{m}__pre")

    info = dict(
        n=int(len(parts)),
        n_query=int(len(np.unique(queries))),
        n_class=int(len(cls_list)),
        mean_k_tau60=float(k60.mean()),
        mean_k_deb80=float(k80.mean()),
        sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        scores={cfg: dict(C=float(C[ix(cfg)]), ep=float(ep_iou[:, ix(cfg)].mean()), empty=int((X[:, ix(cfg), :2].sum(-1) == 0).sum())) for cfg in CONFIG_NAMES},
    )
    return summary_rows, contrasts, info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--exp-root", type=Path, default=Path("/data6/chensq/UFSAM2/insid3_round1"))
    parser.add_argument("--skip-collect", action="store_true")
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    exp_root = args.exp_root.resolve()
    results_dir = out_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    all_summary, all_contrasts = [], []
    audit = {"folds": {}}
    for fold in (0, 1):
        arch = out_dir / f"counts_fold{fold}.zip" if args.skip_collect else collect_fold(fold, out_dir, exp_root)
        s_rows, c_rows, info = analyze_fold(fold, arch, results_dir)
        all_summary.extend(s_rows)
        all_contrasts.extend(c_rows)
        audit["folds"][f"fold{fold}"] = info

    # Add fold0+fold1 unweighted average across the two folds
    avg_rows = []
    f0_map = {r["config"]: r for r in all_summary if r["fold"] == 0}
    f1_map = {r["config"]: r for r in all_summary if r["fold"] == 1}
    for cfg in CONFIG_NAMES:
        r0, r1 = f0_map[cfg], f1_map[cfg]
        avg_rows.append(
            dict(
                config=cfg,
                method=r0["method"],
                stage=r0["stage"],
                fold0_C=r0["C"],
                fold1_C=r1["C"],
                mean_2fold_C=0.5 * (r0["C"] + r1["C"]),
                fold0_ep=r0["pair_mean"],
                fold1_ep=r1["pair_mean"],
                mean_2fold_ep=0.5 * (r0["pair_mean"] + r1["pair_mean"]),
                fold0_empty=r0["empty"],
                fold1_empty=r1["empty"],
            )
        )

    write_csv(results_dir / "summary_all.csv", all_summary)
    write_csv(results_dir / "summary_2fold.csv", avg_rows)
    write_csv(results_dir / "contrasts_all.csv", all_contrasts)
    (results_dir / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    print("=== EXP-007c PASCAL-PART FOLD 0 (2500) & FOLD 1 (959) SUMMARY ===")
    for stage in ("pre", "crf"):
        print(f"\n--- Stage: {stage.upper()} ---")
        print(f"  {'Method':<32} | {'Fold0(anim)':>11} | {'Fold1(indr)':>11} | {'2-Fold Mean':>11}")
        for r in [x for x in avg_rows if x["stage"] == stage]:
            print(f"  {r['method']:<32} | {r['fold0_C']:10.2f}% | {r['fold1_C']:10.2f}% | {r['mean_2fold_C']:10.2f}%")


if __name__ == "__main__":
    main()
