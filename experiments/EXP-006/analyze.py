#!/usr/bin/env python3
"""Collect per-episode rows into counts2500.zip and produce all EXP-006 CSV tables & audit."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

from run_exp006 import CARRIERS, RULES, CONFIG_NAMES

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


def bootstrap_ci(counts: np.ndarray, parts: np.ndarray, queries: np.ndarray, seed: int = 2006, draws: int = 1000):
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

    counts_list, nsel_list = [], []
    deg_list, nfg_list, nbg_list, m70_list, m75_list, mfg75_list = [], [], [], [], [], []
    for i in range(2500):
        p = out_dir / "rows" / f"{i:04}.npz"
        assert p.exists(), f"Missing row {i}"
        with np.load(p) as z:
            assert int(z["index"]) == i
            counts_list.append(z["counts"])
            nsel_list.append(z["nsel"])
            deg_list.append(bool(z["degenerate"]))
            nfg_list.append(int(z["n_fg"]))
            nbg_list.append(int(z["n_bg"]))
            m70_list.append(int(z["m70"]))
            m75_list.append(int(z["m75"]))
            mfg75_list.append(int(z["m_fg75"]))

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
            nsel=np.stack(nsel_list).astype(np.int16),
            degenerate=np.array(deg_list, dtype=bool),
            n_fg=np.array(nfg_list, dtype=np.int16),
            n_bg=np.array(nbg_list, dtype=np.int16),
            m70=np.array(m70_list, dtype=np.int16),
            m75=np.array(m75_list, dtype=np.int16),
            m_fg75=np.array(mfg75_list, dtype=np.int16),
        )
    return dest


def analyze(archive: Path, results_dir: Path) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    with np.load(archive, allow_pickle=False) as d:
        configs = list(d["configs"])
        assert configs == CONFIG_NAMES
        parts = d["part"]
        queries = d["query"]
        supports = d["support"]
        X = d["counts"].astype(np.int64)  # (2500, 156, 3)
        nsel = d["nsel"].astype(np.float64)
        degenerate = d["degenerate"].astype(bool)
        m70 = d["m70"].astype(np.float64)
        m75 = d["m75"].astype(np.float64)
        m_fg75 = d["m_fg75"].astype(np.float64)

    assert X.shape == (2500, len(CONFIG_NAMES), 3) and X.min() >= 0
    pixels = X[:, 0, 0] + X[:, 0, 2]
    assert np.all(X[:, :, 0] + X[:, :, 2] == pixels[:, None])

    ix = configs.index
    ep_iou = iou_pct(X)  # (2500, 156)
    cls_list = np.unique(parts)
    assert len(cls_list) == 31
    part_types = np.array([p.split("+")[1] for p in parts])
    size_bins = np.array(AREAS)[np.digitize(pixels / (1024**2), [0.05, 0.20])]

    # Verify exact E0 reproduction against EXP-005
    cls_iou = iou_pct(np.stack([X[parts == c].sum(0) for c in cls_list]))  # (31, 156)
    C = cls_iou.mean(0)
    for cname, expected in [("tau60__E0", 45.10), ("gain_deep_15__E0", 51.19), ("deb_tau80__E0", 51.61)]:
        assert round(float(C[ix(cname)]), 2) == expected, (cname, C[ix(cname)])

    ref_exp005 = ix("deb_tau80__E0")

    def make_rows(mask: np.ndarray) -> list[dict]:
        m = X[mask]
        y = parts[mask]
        labels = np.unique(y)
        vals = iou_pct(np.stack([m[y == c].sum(0) for c in labels])).mean(0)
        rows = []
        for j, name in enumerate(configs):
            carrier = name.split("__")[0]
            rule = name.split("__")[1]
            mode = name.split("__")[2] if len(name.split("__")) == 3 else "base"
            e0_j = ix(f"{carrier}__E0")
            tp, fp, fn = m[:, j].sum(0)
            w_e0, t_e0, l_e0 = wdl(ep_iou[mask, j] - ep_iou[mask, e0_j])
            rows.append(
                dict(
                    config=name,
                    carrier=carrier,
                    rule=rule,
                    mode=mode,
                    n=int(mask.sum()),
                    n_query=len(np.unique(queries[mask])),
                    n_class=len(labels),
                    C=float(vals[j]),
                    vs_carrier_E0=float(vals[j] - vals[e0_j]),
                    vs_exp005_best=float(vals[j] - vals[ref_exp005]),
                    pair_mean=float(ep_iou[mask, j].mean()),
                    precision=100.0 * tp / max(1, tp + fp),
                    recall=100.0 * tp / max(1, tp + fn),
                    empty=int((m[:, j, :2].sum(-1) == 0).sum()),
                    mean_sel=float(nsel[mask, j].mean()),
                    win_vs_E0=w_e0,
                    tie_vs_E0=t_e0,
                    loss_vs_E0=l_e0,
                )
            )
        return rows

    full = np.ones(2500, dtype=bool)
    summary_rows = make_rows(full)
    write_csv(results_dir / "summary.csv", summary_rows)

    strata = [("part", t, part_types == t) for t in DOMAINS] + [("size", t, size_bins == t) for t in AREAS]
    strat_rows = [dict(axis=ax, level=lv, **r) for ax, lv, m in strata for r in make_rows(m)]
    write_csv(results_dir / "by_size_and_part.csv", strat_rows)

    cls_rows = [dict(part=c, **r) for c in cls_list for r in make_rows(parts == c)]
    write_csv(results_dir / "classes.csv", cls_rows)

    # Support sibling discovery stats
    sib_stats = []
    for ax, lv, m in [("all", "all", full)] + strata:
        valid = m & (~degenerate)
        sib_stats.append(
            dict(
                axis=ax,
                level=lv,
                n=int(m.sum()),
                degenerate=int((m & degenerate).sum()),
                mean_m70=float(m70[valid].mean()),
                p50_m70=float(np.median(m70[valid])),
                mean_m75=float(m75[valid].mean()),
                p50_m75=float(np.median(m75[valid])),
                mean_m_fg75=float(m_fg75[valid].mean()),
            )
        )
    write_csv(results_dir / "sibling_stats.csv", sib_stats)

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

    best_guard_by_carrier = {}
    for c in CARRIERS:
        guard_pool = [g for g in configs if g.startswith(f"{c}__") and g.endswith("__guard")]
        best_g = max(guard_pool, key=lambda g: C[ix(g)])
        best_guard_by_carrier[c] = best_g
        compare(f"best_guard_vs_E0_{c}", best_g, f"{c}__E0")
        compare(f"best_guard_vs_exp005_{c}", best_g, "deb_tau80__E0")
        compare(f"sib8_vs_bg1_{c}", f"{c}__sib_8__guard", f"{c}__bg_1__guard")
        compare(f"sib8_vs_bg1_m05_{c}", f"{c}__sib_8__guard", f"{c}__bg_1_m05__guard")
        compare(f"sib8_vs_bg1_m10_{c}", f"{c}__sib_8__guard", f"{c}__bg_1_m10__guard")
        compare(f"sib8_vs_rand8_{c}", f"{c}__sib_8__guard", f"{c}__sib_rand_8__guard")
        compare(f"sib8_vs_nn5_{c}", f"{c}__sib_8__guard", f"{c}__nn_top5__guard")
        compare(f"sib8_vs_nn1_{c}", f"{c}__sib_8__guard", f"{c}__nn_top1__guard")
        compare(f"auto75_vs_bg1_{c}", f"{c}__sib_auto75__guard", f"{c}__bg_1__guard")
        compare(f"auto75_vs_rand8_{c}", f"{c}__sib_auto75__guard", f"{c}__sib_rand_8__guard")
        compare(f"auto75_vs_nn5_{c}", f"{c}__sib_auto75__guard", f"{c}__nn_top5__guard")
        compare(f"qcomp8_vs_sib8_{c}", f"{c}__sib_8_qcomp__guard", f"{c}__sib_8__guard")
        compare(f"qcomp75_vs_auto75_{c}", f"{c}__sib_auto75_qcomp__guard", f"{c}__sib_auto75__guard")
        compare(f"qcomp75_deb_vs_raw_{c}", f"{c}__sib_auto75_qcomp_deb__guard", f"{c}__sib_auto75_qcomp__guard")
        compare(f"fg3_vs_fg1_{c}", f"{c}__sib_8_fg3__guard", f"{c}__sib_8__guard")
        compare(f"fgauto_vs_fg1_{c}", f"{c}__sib_auto75_fgauto__guard", f"{c}__sib_auto75__guard")

    best_overall_guard = max(best_guard_by_carrier.values(), key=lambda g: C[ix(g)])
    best_overall_raw = max([g for g in configs if g.endswith("__raw")], key=lambda g: C[ix(g)])
    compare("region_vs_patch_best", best_guard_by_carrier["deb_tau80"], best_guard_by_carrier["patch"])
    compare("gain15_vs_patch_best", best_guard_by_carrier["gain_deep_15"], best_guard_by_carrier["patch"])
    write_csv(results_dir / "contrasts.csv", contrasts)

    audit = dict(
        pairs=2500,
        configs=len(configs),
        queries=1192,
        classes=31,
        degenerate_episodes=int(degenerate.sum()),
        sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        best_guard_by_carrier={c: dict(config=g, C=float(C[ix(g)]), pair_mean=float(ep_iou[:, ix(g)].mean())) for c, g in best_guard_by_carrier.items()},
        best_overall_guard=dict(config=best_overall_guard, C=float(C[ix(best_overall_guard)]), pair_mean=float(ep_iou[:, ix(best_overall_guard)].mean())),
        best_overall_raw=dict(config=best_overall_raw, C=float(C[ix(best_overall_raw)]), pair_mean=float(ep_iou[:, ix(best_overall_raw)].mean())),
        seed=2006,
        draws=1000,
    )
    (results_dir / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    print("=== EXP-006 TOP RESULTS (GUARD) ===")
    for c in CARRIERS:
        e0_c = C[ix(f"{c}__E0")]
        bg = best_guard_by_carrier[c]
        print(f"  {c:<13} E0={e0_c:5.2f}%  |  best_guard={bg:<38} C={C[ix(bg)]:5.2f}% (ep={ep_iou[:, ix(bg)].mean():5.2f}%)")
    print(f"  OVERALL BEST RAW:   {best_overall_raw} C={C[ix(best_overall_raw)]:5.2f}% (empty={int((X[:, ix(best_overall_raw), :2].sum(-1)==0).sum())})")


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
