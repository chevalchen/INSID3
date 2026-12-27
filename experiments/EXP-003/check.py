"""Recompute exploratory EXP-002 diagnostics. Python 3 standard library only.
query_boxes.csv is the index,query,support,part,query_box projection (box
coordinates joined by _) of chevalchen/INSID3 diagnostics/results/paired.csv
at aae2da40df32f64e1e1cfb8a952f51c4a9008cf9. No mask arrays are available.
"""
import csv, gzip
from pathlib import Path
from collections import defaultdict
from statistics import mean

here = Path(__file__).resolve().parent
data = here.parent / "EXP-002" / "batch"
def read(path):
    stream = path.open(encoding='utf-8-sig', newline='') if path.exists() else gzip.open(str(path)+'.gz','rt',encoding='utf-8-sig',newline='')
    with stream as f:
        yield from csv.DictReader(f)

def iou(row, stage):
    tp, fp, fn = [int(row[f"{stage}_{k}"]) for k in ("tp","fp","fn")]
    return 100 * tp / (tp + fp + fn)

eps = 1e-7
box = {r["index"]: r for r in read(here / "query_boxes.csv")}
base, fine = {}, {}
for r in read(data / "episodes.csv"):
    i = r["index"]
    assert all(r[k] == box[i][k] for k in ("part", "query", "support"))
    if r["group"] == "base":
        base[i] = r
    if r["group"] == "tau70":
        fine[i] = r
assert len(base) == len(fine) == len(box) == 2500
delta = {k: [iou(fine[i], k) - iou(base[i], k) for i in base] for k in "AC"}
for name, cond in [("all",lambda a: True), ("unchanged A",lambda a: abs(a)<eps),
                   ("A gain >5",lambda a: a>5)]:
    ds = [c for a,c in zip(delta["A"],delta["C"]) if cond(a)]
    print(name, "n, mean C difference, improved, tied, worse, worse >5",
          len(ds), round(mean(ds),4), sum(x>eps for x in ds),
          sum(abs(x)<=eps for x in ds), sum(x< -eps for x in ds), sum(x< -5 for x in ds))

by_cut, by_target = defaultdict(list), defaultdict(list)
proposals = list(read(data / "candidates.csv"))
for r in proposals:
    i = r["index"]
    b = base[i]
    key = (b["query"],box[i]["box"],b["part"].split("+")[0],b["n_clusters"],
           r["parent"],r["n1"],r["n2"],r["cut"])
    r.update(part=b["part"], support=b["support"], gain=float(r["gain_A_pp"]))
    by_cut[key].append(r)
    by_target[key + (b["part"],)].append(r)
    if b["query"] == "2010_004420" and r["parent"] == "28":
        print("bird example", key, i, r["part"], r["support"], r["flip"], r["gain"])
for flag in ["1","0"]:
    sub = [r for r in proposals if r["flip"] == flag]
    print("flip",flag,"total, A gain >5", len(sub),sum(r["gain"]>5 for r in sub))

multi = [g for g in by_cut.values() if len({r["part"] for r in g})>1]
repeat = [g for g in by_target.values() if len(g)==2 and g[0]["support"]!=g[1]["support"]]
print("two distinct supports for same target+cut, flip changes, gain changes",
      len(repeat),sum(a["flip"]!=b["flip"] for a,b in repeat),
      sum(abs(a["gain"]-b["gain"])>eps for a,b in repeat))
for t in [2,5,10]:
    useful = [g for g in multi if any(r["gain"]>t for r in g)]
    mixed = [g for g in useful if any(a["part"]!=b["part"] and a["gain"]>t
             and abs(b["gain"])<eps for a in g for b in g)]
    print("threshold",t,"multi-part, useful, mixed, distinct images with mixed",
          len(multi),len(useful),len(mixed),len({base[g[0]["index"]]["query"] for g in mixed}))
    pairs = [(a,b) for a,b in repeat if min(a["gain"],b["gain"])>t]
    print("useful same-target pairs, flip changes, both miss",len(pairs),
          sum(a["flip"]!=b["flip"] for a,b in pairs),
          sum(a["flip"]==b["flip"]=="0" for a,b in pairs))
