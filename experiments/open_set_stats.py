"""
experiments/open_set_stats.py -- paired Wilcoxon tests (main split, 10 seeds) and LOFO seed wins.
Output: results/open_set_stats.json
"""
import json

import numpy as np

from experiments.robust_common import wilcoxon

main = json.load(open("results/open_set_main.json"))
rows = main["rows"]


def vals(det, key):
    rs = sorted([r for r in rows if r["det"] == det], key=lambda r: r["seed"])
    return [r[key] for r in rs]


out = {"main": {}, "lofo": {}}
for k in ("mlp", "rf", "gbt"):
    base = f"exact+{k}"
    for v in ("routed", "3stage"):
        for nk in ("iforest", "ae", "knn"):
            for b in (0.001, 0.005, 0.01, 0.02):
                d = f"{v}:{k}+{nk}@{b}"
                out["main"][f"{d} vs {base}"] = {key: wilcoxon(vals(d, key), vals(base, key))
                                                for key in ("f1", "rec_unknown", "fpr")}
    out["main"][f"sigfeat+{k} vs {base}"] = {key: wilcoxon(vals(f"sigfeat+{k}", key), vals(base, key))
                                            for key in ("f1", "rec_unknown", "fpr")}
lofo = json.load(open("results/open_set_lofo.json"))
for fam, v in lofo.items():
    rs = v["rows"]
    out["lofo"][fam] = {}
    for k in ("gbt",):
        for d in (f"routed:{k}+knn@0.01", f"3stage:{k}+knn@0.01"):
            a = sorted([r for r in rs if r["det"] == d], key=lambda r: r["seed"])
            b = sorted([r for r in rs if r["det"] == f"exact+{k}"], key=lambda r: r["seed"])
            out["lofo"][fam][d] = {key: {"wins": int(sum(x[key] > y[key] for x, y in zip(a, b))),
                                         "ties": int(sum(x[key] == y[key] for x, y in zip(a, b))),
                                         "n": len(a)} for key in ("f1", "rec_withheld")}
json.dump(out, open("results/open_set_stats.json", "w"), indent=1)
for k, v in out["main"].items():
    if "@0.01" in k or "sigfeat" in k:
        print(f"{k:42s} F1 {v['f1']['median_diff']:+.4f} p={v['f1']['p']:.3f} w{v['f1']['wins']}/l{v['f1']['losses']} | unk {v['rec_unknown']['median_diff']:+.4f} p={v['rec_unknown']['p']:.3f} | fpr {v['fpr']['median_diff']*100:+.3f}pp")
for fam, v in out["lofo"].items():
    print(fam, {d: (x['rec_withheld']['wins'], x['f1']['wins']) for d, x in v.items()})
