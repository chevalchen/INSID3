#!/usr/bin/env python3
"""Collect EXP-007b per-episode rows into counts2500.zip and produce all CSV tables & audit."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

from run_exp007b import CONFIG_NAMES, KEY_OPS, MATCHED_KS, OPERATORS, SELF_TREES

DOMAINS = ("NECK", "TAIL", "LEG", "FACE", "TORSO", "WINGS")
AREAS = ("<5%", "5%-20%", ">=20%")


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


def bootstrap_ci(counts: np.ndarray, parts: np.ndarray, queries: np.ndarray, seed: int = 2072, draws: int = 1000):
    u, idx = np.unique(queries, return_inverse=True)
    assert len(u) == 1192
    weights = np.random.default_rng(seed).multinomial(len(u), np.full(len(u), 1.0 / len(u)), size=draws)
    cls_list = np.unique(parts)
    macro = np.zeros((draws, counts.shape[1]), dtype=np.float64)
    for c in cls_list:
        m = parts == c
        w = weights[:, idx[m]].astype(np.float64)
        assert w.sum(1).min() > 0
        agg = (w @ counts[m].reshape(m.sum(), -1)).reshape(draws, -1, 3)
        macro += iou_pct(agg)
    macro /= len(cls_list)
    ep_iou = iou_pct(counts)
    w_all = weights[:, idx].astype(np.float64)
    pair_boot = (w_all @ ep_iou) / w_all.sum(1, keepdims=True)
    return macro, pair_boot


def collect_rows(out_dir: Path, exp_root: Path) -> Path:
    manifest_bytes = (exp_root / "insid3_run01/full/manifest.jsonl").read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(manifest_bytes).hexdigest() == "a2e8b06d999bf007ce2660d77cd36f528a278c7676a2e3b38bd693ffb7908456"
    pairs = [json.loads(line) for line in manifest_bytes.splitlines()]
    assert len(pairs) == 2500

    counts_list, tau_ks_list, deg_list = [], [], []
    for i in range(2500):
        p = out_dir / "rows" / f"{i:04}.npz"
        assert p.exists(), f"Missing row {i}"
        with np.load(p) as z:
            assert int(z["index"]) == i
            counts_list.append(z["counts"])
            tau_ks_list.append(z["tau_ks"])
            deg_list.append(bool(z["degenerate"]))

    dest = out_dir / "counts2500.zip"
    with dest.open("wb") as f:
        np.savez_compressed(
            f,
            index=np.arange(2500, dtype=np.int32),
            part=np.array([r["part"] for r in pairs]),
            query=np.array([r["query"] for r in pairs]),
            support=np.array([r["support"] for r in pairs]),
            configs=np.array(CONFIG_NAMES),
            counts=np.stack(counts_list).astype(np.int32),
            tau_ks=np.stack(tau_ks_list).astype(np.int16),
            degenerate=np.array(deg_list, dtype=bool),
        )
    return dest


def analyze(archive: Path, results_dir: Path) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    with np.load(archive, allow_pickle=False) as d:
        configs = list(d["configs"])
        assert configs == CONFIG_NAMES
        parts = d["part"]
        queries = d["query"]
        X = d["counts"].astype(np.int64)
        tau_ks = d["tau_ks"].astype(np.float64)
        degenerate = d["degenerate"].astype(bool)

    assert X.shape == (2500, len(CONFIG_NAMES), 3) and X.min() >= 0
    pixels = X[:, 0, 0] + X[:, 0, 2]
    assert np.all(X[:, :, 0] + X[:, :, 2] == pixels[:, None])

    ix = configs.index
    ep_iou = iou_pct(X)
    cls_list = np.unique(parts)
    assert len(cls_list) == 31
    part_types = np.array([p.split("+")[1] for p in parts])
    size_bins = np.array(AREAS)[np.digitize(pixels / (1024**2), [0.05, 0.20])]

    cls_iou = iou_pct(np.stack([X[parts == c].sum(0) for c in cls_list]))
    C = cls_iou.mean(0)
    ref_deb80 = ix("A__ident__deb80_m20")
    assert round(float(C[ref_deb80]), 2) == 51.61, C[ref_deb80]

    def make_rows(mask: np.ndarray) -> list[dict]:
        m = X[mask]
        y = parts[mask]
        labels = np.unique(y)
        vals = iou_pct(np.stack([m[y == c].sum(0) for c in labels])).mean(0)
        rows = []
        for j, name in enumerate(configs):
            toks = name.split("__")
            tp, fp, fn = m[:, j].sum(0)
            w_r, t_r, l_r = wdl(ep_iou[mask, j] - ep_iou[mask, ref_deb80])
            rows.append(
                dict(
                    config=name,
                    block=toks[0],
                    entity=toks[1],
                    sub="__".join(toks[2:]),
                    n=int(mask.sum()),
                    n_query=len(np.unique(queries[mask])),
                    n_class=len(labels),
                    C=float(vals[j]),
                    vs_ident_deb80=float(vals[j] - vals[ref_deb80]),
                    pair_mean=float(ep_iou[mask, j].mean()),
                    precision=100.0 * tp / max(1, tp + fp),
                    recall=100.0 * tp / max(1, tp + fn),
                    empty=int((m[:, j, :2].sum(-1) == 0).sum()),
                    win_vs_deb80=w_r,
                    tie_vs_deb80=t_r,
                    loss_vs_deb80=l_r,
                )
            )
        return rows

    full = np.ones(2500, dtype=bool)
    write_csv(results_dir / "summary.csv", make_rows(full))

    strata = [("part", t, part_types == t) for t in DOMAINS] + [("size", t, size_bins == t) for t in AREAS]
    write_csv(results_dir / "by_size_and_part.csv", [dict(axis=ax, level=lv, **r) for ax, lv, m in strata for r in make_rows(m)])
    write_csv(results_dir / "classes.csv", [dict(part=c, **r) for c in cls_list for r in make_rows(parts == c)])

    boot, pboot = bootstrap_ci(X, parts, queries)
    contrasts = []

    def compare(question: str, method: str, reference: str):
        j, k = ix(method), ix(reference)
        diff = ep_iou[:, j] - ep_iou[:, k]
        lo, hi = np.quantile(boot[:, j] - boot[:, k], [0.025, 0.975])
        plo, phi = np.quantile(pboot[:, j] - pboot[:, k], [0.025, 0.975])
        w, t, l = wdl(diff)
        contrasts.append(
            dict(
                question=question,
                method=method,
                reference=reference,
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

    # Fair head-to-head contrasts
    compare("ident_rel30_vs_m20", "A__ident__deb80_rel30", "A__ident__deb80_m20")
    compare("ident_rel38_vs_m20", "A__ident__deb80_rel38", "A__ident__deb80_m20")
    for op in OPERATORS[1:]:
        compare(f"cand__{op}", f"A__{op}__patch_cand", "A__ident__patch_cand")
        compare(f"nn5__{op}", f"A__{op}__patch_nn5", "A__ident__patch_nn5")
        compare(f"cm_only__{op}", f"A__{op}__deb80_cm_only", "A__ident__deb80_m20")
        compare(f"m20__{op}", f"A__{op}__deb80_m20", "A__ident__deb80_m20")
        compare(f"rel38_vs_ident_rel38__{op}", f"A__{op}__deb80_rel38", "A__ident__deb80_rel38")
        compare(f"rel38_vs_ident_m20__{op}", f"A__{op}__deb80_rel38", "A__ident__deb80_m20")
        compare(f"blend_vs_ident_m20__{op}", f"A__{op}__deb80_blend", "A__ident__deb80_m20")

    for op in KEY_OPS[1:]:
        compare(f"tau60_rel38__{op}", f"B__{op}__tau60_rel38", "B__ident__tau60_rel38")
        compare(f"debK75_rel38__{op}", f"B__{op}__debK75_rel38", "B__ident__debK75_rel38")
        compare(f"debK75_blend_vs_ident_m20__{op}", f"B__{op}__debK75_blend", "A__ident__deb80_m20")

    for tname, _ in SELF_TREES:
        for k in MATCHED_KS:
            compare(f"{tname}_K{k}_rel38_vs_deb_rel38", f"C__{tname}__K{k}__E0_qbg05_rel38", f"C__deb_tree__K{k}__E0_ident_rel38")
            compare(f"{tname}_K{k}_blend_vs_deb80", f"C__{tname}__K{k}__E0_qbg05_blend", "A__ident__deb80_m20")

    non_oracle = [g for g in configs if not g.endswith("__oracle")]
    best_c = max(non_oracle, key=lambda g: C[ix(g)])
    best_ep = max(non_oracle, key=lambda g: ep_iou[:, ix(g)].mean())
    compare("BEST_C_vs_ident_deb80", best_c, "A__ident__deb80_m20")
    compare("BEST_C_vs_ident_rel38", best_c, "A__ident__deb80_rel38")
    compare("BEST_EP_vs_ident_deb80", best_ep, "A__ident__deb80_m20")
    write_csv(results_dir / "contrasts.csv", contrasts)

    audit = dict(
        pairs=2500,
        configs=len(configs),
        queries=1192,
        classes=31,
        degenerate_episodes=int(degenerate.sum()),
        tau50_mean_K=float(tau_ks[:, 0].mean()),
        tau65_mean_K=float(tau_ks[:, 1].mean()),
        sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        ident_deb80_m20=dict(C=float(C[ref_deb80]), pair_mean=float(ep_iou[:, ref_deb80].mean())),
        ident_deb80_rel38=dict(C=float(C[ix("A__ident__deb80_rel38")]), pair_mean=float(ep_iou[:, ix("A__ident__deb80_rel38")].mean())),
        best_non_oracle_C=dict(config=best_c, C=float(C[ix(best_c)]), pair_mean=float(ep_iou[:, ix(best_c)].mean()), empty=int((X[:, ix(best_c), :2].sum(-1) == 0).sum())),
        best_non_oracle_EP=dict(config=best_ep, C=float(C[ix(best_ep)]), pair_mean=float(ep_iou[:, ix(best_ep)].mean()), empty=int((X[:, ix(best_ep), :2].sum(-1) == 0).sum())),
        seed=2072,
        draws=1000,
    )
    (results_dir / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    print("=== EXP-007b SUMMARY ===")
    print(f"  ident deb80 m20={C[ref_deb80]:.2f}% (ep={ep_iou[:, ref_deb80].mean():.2f}%) | ident deb80 rel38={C[ix('A__ident__deb80_rel38')]:.2f}% (ep={ep_iou[:, ix('A__ident__deb80_rel38')].mean():.2f}%)")
    print(f"  BEST NON-ORACLE C:  {best_c:<38} C={C[ix(best_c)]:.2f}% (ep={ep_iou[:, ix(best_c)].mean():.2f}%)")
    print(f"  BEST NON-ORACLE EP: {best_ep:<38} C={C[ix(best_ep)]:.2f}% (ep={ep_iou[:, ix(best_ep)].mean():.2f}%)")
    print("  Top-15 non-oracle configs by C:")
    for g in sorted(non_oracle, key=lambda x: C[ix(x)], reverse=True)[:15]:
        j = ix(g)
        tp, fp, fn = X[:, j].sum(0)
        p = 100.0 * tp / max(1, tp + fp)
        r = 100.0 * tp / max(1, tp + fn)
        print(f"    {g:<40} C={C[j]:5.2f}%  ep={ep_iou[:, j].mean():5.2f}%  P={p:4.1f} R={r:4.1f}  emp={int((X[:, j, :2].sum(-1)==0).sum())}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--exp-root", type=Path, default=Path("/data6/chensq/UFSAM2/insid3_round1"))
    parser.add_argument("--skip-collect", action="store_true")
    args = parser.parse_args()
    out_dir = args.out_dir.resolve()
    archive = out_dir / "counts2500.zip" if args.skip_collect else collect_rows(out_dir, args.exp_root.resolve())
    analyze(archive, out_dir / "results")


if __name__ == "__main__":
    main()
