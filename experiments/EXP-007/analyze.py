#!/usr/bin/env python3
"""Collect per-episode rows into counts2500.zip and produce all EXP-007 CSV tables & audit."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

from run_exp007 import CONFIG_NAMES, FIXED_TAUS, MATCHED_KS, NEW_TREES, OPERATORS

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


def bootstrap_ci(counts: np.ndarray, parts: np.ndarray, queries: np.ndarray, seed: int = 2007, draws: int = 1000):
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

    counts_list, tau_ks_list = [], []
    deg_list, ex60_list, ex80_list = [], [], []
    for i in range(2500):
        p = out_dir / "rows" / f"{i:04}.npz"
        assert p.exists(), f"Missing row {i}"
        with np.load(p) as z:
            assert int(z["index"]) == i
            counts_list.append(z["counts"])
            tau_ks_list.append(z["tau_ks"])
            deg_list.append(bool(z["degenerate"]))
            ex60_list.append(bool(z["exact_tau60"]))
            ex80_list.append(bool(z["exact_deb80"]))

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
            exact_tau60=np.array(ex60_list, dtype=bool),
            exact_deb80=np.array(ex80_list, dtype=bool),
        )
    return dest


def analyze(archive: Path, results_dir: Path) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    with np.load(archive, allow_pickle=False) as d:
        configs = list(d["configs"])
        assert configs == CONFIG_NAMES
        parts = d["part"]
        queries = d["query"]
        X = d["counts"].astype(np.int64)  # (2500, 156, 3)
        tau_ks = d["tau_ks"].astype(np.float64)  # (2500, 12)
        degenerate = d["degenerate"].astype(bool)
        exact_tau60 = d["exact_tau60"].astype(bool)
        exact_deb80 = d["exact_deb80"].astype(bool)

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

    ref_deb80 = ix("op__ident__deb80_e0")
    ref_tau60 = ix("op__ident__tau60_e0")

    def parse_meta(name: str):
        toks = name.split("__")
        block = toks[0]
        entity = toks[1]
        sub = "__".join(toks[2:])
        return block, entity, sub

    def make_rows(mask: np.ndarray) -> list[dict]:
        m = X[mask]
        y = parts[mask]
        labels = np.unique(y)
        vals = iou_pct(np.stack([m[y == c].sum(0) for c in labels])).mean(0)
        rows = []
        for j, name in enumerate(configs):
            block, entity, sub = parse_meta(name)
            tp, fp, fn = m[:, j].sum(0)
            w_r, t_r, l_r = wdl(ep_iou[mask, j] - ep_iou[mask, ref_deb80])
            rows.append(
                dict(
                    config=name,
                    block=block,
                    entity=entity,
                    sub=sub,
                    n=int(mask.sum()),
                    n_query=len(np.unique(queries[mask])),
                    n_class=len(labels),
                    C=float(vals[j]),
                    vs_ident_deb80=float(vals[j] - vals[ref_deb80]),
                    vs_ident_tau60=float(vals[j] - vals[ref_tau60]),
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
    strat_rows = [dict(axis=ax, level=lv, **r) for ax, lv, m in strata for r in make_rows(m)]
    write_csv(results_dir / "by_size_and_part.csv", strat_rows)

    cls_rows = [dict(part=c, **r) for c in cls_list for r in make_rows(parts == c)]
    write_csv(results_dir / "classes.csv", cls_rows)

    # Fixed-tau cluster count statistics
    tau_k_rows = []
    pos = 0
    for tname, _ in NEW_TREES:
        for tau in FIXED_TAUS:
            vals_k = tau_ks[:, pos]
            tau_k_rows.append(
                dict(
                    tree=tname,
                    tau=tau,
                    mean_K=float(vals_k.mean()),
                    p50_K=float(np.median(vals_k)),
                    p90_K=float(np.quantile(vals_k, 0.9)),
                    max_K=int(vals_k.max()),
                )
            )
            pos += 1
    write_csv(results_dir / "tree_tau_k.csv", tau_k_rows)

    # Bootstrap paired contrasts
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

    # 1. Every operator vs ident on deb80_e0, tau60_e0, patch_cand, patch_nn5
    for op in OPERATORS[1:]:
        compare(f"M_only_deb80__{op}", f"op__{op}__deb80_e0", "op__ident__deb80_e0")
        compare(f"M_only_tau60__{op}", f"op__{op}__tau60_e0", "op__ident__tau60_e0")
        compare(f"patch_cand__{op}", f"op__{op}__patch_cand", "op__ident__patch_cand")
        compare(f"patch_nn5__{op}", f"op__{op}__patch_nn5", "op__ident__patch_nn5")

    # 2. Matched-K tree comparisons vs deb_tree (oracle, C-only, C+M)
    for tname, _ in NEW_TREES:
        for k in MATCHED_KS:
            compare(f"oracle__{tname}_K{k}", f"tree__{tname}__K{k}__oracle", f"tree__deb_tree__K{k}__oracle")
            compare(f"C_only__{tname}_K{k}", f"tree__{tname}__K{k}__E0_ident", f"tree__deb_tree__K{k}__E0_ident")
            compare(f"CM_m20__{tname}_K{k}", f"tree__{tname}__K{k}__E0_self_m20", f"tree__deb_tree__K{k}__E0_ident")
            compare(f"CM_m10__{tname}_K{k}", f"tree__{tname}__K{k}__E0_self_m10", f"tree__deb_tree__K{k}__E0_ident")
            compare(f"CM_vs_deb80__{tname}_K{k}", f"tree__{tname}__K{k}__E0_self_m20", "op__ident__deb80_e0")

    # 3. Best non-oracle config overall vs op__ident__deb80_e0
    non_oracle = [g for g in configs if not g.endswith("__oracle")]
    best_non_oracle = max(non_oracle, key=lambda g: C[ix(g)])
    best_non_oracle_ep = max(non_oracle, key=lambda g: ep_iou[:, ix(g)].mean())
    compare("best_overall_C_vs_ident_deb80", best_non_oracle, "op__ident__deb80_e0")
    compare("best_overall_ep_vs_ident_deb80", best_non_oracle_ep, "op__ident__deb80_e0")

    best_patch = max([g for g in configs if "__patch_" in g], key=lambda g: C[ix(g)])
    compare("best_patch_vs_ident_nn5", best_patch, "op__ident__patch_nn5")
    compare("best_patch_vs_ident_deb80", best_patch, "op__ident__deb80_e0")
    write_csv(results_dir / "contrasts.csv", contrasts)

    audit = dict(
        pairs=2500,
        configs=len(configs),
        queries=1192,
        classes=31,
        degenerate_episodes=int(degenerate.sum()),
        exact_cached_tau60=int(exact_tau60.sum()),
        exact_cached_deb80=int(exact_deb80.sum()),
        sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        ident_tau60=dict(C=float(C[ref_tau60]), pair_mean=float(ep_iou[:, ref_tau60].mean())),
        ident_deb80=dict(C=float(C[ref_deb80]), pair_mean=float(ep_iou[:, ref_deb80].mean())),
        best_non_oracle=dict(
            config=best_non_oracle,
            C=float(C[ix(best_non_oracle)]),
            pair_mean=float(ep_iou[:, ix(best_non_oracle)].mean()),
            empty=int((X[:, ix(best_non_oracle), :2].sum(-1) == 0).sum()),
        ),
        best_non_oracle_ep=dict(
            config=best_non_oracle_ep,
            C=float(C[ix(best_non_oracle_ep)]),
            pair_mean=float(ep_iou[:, ix(best_non_oracle_ep)].mean()),
            empty=int((X[:, ix(best_non_oracle_ep), :2].sum(-1) == 0).sum()),
        ),
        best_patch=dict(
            config=best_patch,
            C=float(C[ix(best_patch)]),
            pair_mean=float(ep_iou[:, ix(best_patch)].mean()),
        ),
        seed=2007,
        draws=1000,
    )
    (results_dir / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    print("=== EXP-007 SUMMARY ===")
    print(f"  exact cached E0 vs EXP-005: tau60={int(exact_tau60.sum())}/2500, deb80={int(exact_deb80.sum())}/2500")
    print(f"  ident tau60={C[ref_tau60]:.2f}% (ep={ep_iou[:, ref_tau60].mean():.2f}%) | ident deb80={C[ref_deb80]:.2f}% (ep={ep_iou[:, ref_deb80].mean():.2f}%)")
    print(f"  BEST NON-ORACLE C:  {best_non_oracle:<40} C={C[ix(best_non_oracle)]:.2f}% (ep={ep_iou[:, ix(best_non_oracle)].mean():.2f}%)")
    print(f"  BEST NON-ORACLE EP: {best_non_oracle_ep:<40} C={C[ix(best_non_oracle_ep)]:.2f}% (ep={ep_iou[:, ix(best_non_oracle_ep)].mean():.2f}%)")
    print(f"  BEST PATCH:         {best_patch:<40} C={C[ix(best_patch)]:.2f}% (ep={ep_iou[:, ix(best_patch)].mean():.2f}%)")
    print("  Top-10 non-oracle configs by C:")
    for g in sorted(non_oracle, key=lambda x: C[ix(x)], reverse=True)[:10]:
        j = ix(g)
        print(f"    {g:<42} C={C[j]:5.2f}%  ep={ep_iou[:, j].mean():5.2f}%  empty={int((X[:, j, :2].sum(-1)==0).sum())}")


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
