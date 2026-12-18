"""
experiments/open_set_percat.py -- per-category recall on the main CICIDS2017 split for the
GBT-based detectors (same seeds, splits and models as open_set.py main).

Output: results/open_set_percat.json
Usage: python3 -m experiments.open_set_percat
"""
from __future__ import annotations

import json

import numpy as np
from sklearn.preprocessing import StandardScaler

from experiments.open_set import NOV_CAL, NOV_FIT, P_LOW, SEEDS, Novelty, load, mine_by_cat
from experiments.robust_common import DEFAULT, capped, make_model
from experiments.run_cicids import BENIGN, REGISTERED, UNREGISTERED, make_split
from matchers.aho_corasick import AhoCorasick

BUDGET = 0.01


def main():
    labels, X, packets = load()
    tr, te = map(np.array, make_split(list(labels)))
    y = (labels != BENIGN).astype(int)
    lab_te = labels[te]
    sigs, _, _ = mine_by_cat(packets, labels, tr, REGISTERED)
    ac = AhoCorasick(sigs)
    ex = np.array([1 if ac.search(packets[i]) else 0 for i in te])
    sc = StandardScaler().fit(X[tr])
    Xte = sc.transform(X[te])
    ben_tr = tr[labels[tr] == BENIGN]
    cats = REGISTERED + UNREGISTERED
    rec = {d: {c: [] for c in cats} for d in ("exact", "gbt", "exact+gbt", "routed", "3stage", "knn")}
    for c in cats:
        rec["exact"][c].append(float(ex[lab_te == c].mean()))
    route = {"benign_p_below_low": [], "unknown_missed_by_casc": [], "unknown_missed_with_p_ge_low": [],
             "unknown_missed_novel": [], "unknown_missed_novel_and_routed": []}
    unk = np.isin(lab_te, UNREGISTERED)
    for seed in SEEDS["main"]:
        rng = np.random.default_rng(seed)
        sub = train_sub = tr[capped(labels[tr], rng)]
        pool = np.setdiff1d(ben_tr, sub)
        pick = rng.choice(pool, NOV_FIT + NOV_CAL, replace=False)
        nov = Novelty("knn", seed).fit(X[pick[:NOV_FIT]])
        thr = float(np.quantile(nov.score(X[pick[NOV_FIT:]]), 1 - BUDGET))
        s = nov.score(X[te]) > thr
        m = make_model("gbt", DEFAULT["gbt"], seed).fit(sc.transform(X[train_sub]), y[train_sub])
        pr = m.predict_proba(Xte)[:, 1]
        p = (pr > 0.5).astype(int)
        casc = np.maximum(ex, p)
        dets = {"gbt": p, "exact+gbt": casc, "knn": s.astype(int),
                "3stage": np.maximum(casc, s.astype(int)),
                "routed": np.maximum(casc, (s & (pr >= P_LOW)).astype(int))}
        miss = unk & (casc == 0)
        route["benign_p_below_low"].append(float((pr[lab_te == BENIGN] < P_LOW).mean()))
        route["unknown_missed_by_casc"].append(int(miss.sum()))
        route["unknown_missed_with_p_ge_low"].append(int((miss & (pr >= P_LOW)).sum()))
        route["unknown_missed_novel"].append(int((miss & s).sum()))
        route["unknown_missed_novel_and_routed"].append(int((miss & s & (pr >= P_LOW)).sum()))
        for d, v in dets.items():
            for c in cats:
                rec[d][c].append(float(v[lab_te == c].mean()))
        print("seed", seed, flush=True)
    out = {"routing": {k: float(np.mean(v)) for k, v in route.items()}, "n_test": {c: int((lab_te == c).sum()) for c in cats}, "registered": REGISTERED,
           "unregistered": UNREGISTERED,
           "recall_mean": {d: {c: float(np.mean(v)) for c, v in r.items()} for d, r in rec.items()}}
    json.dump(out, open("results/open_set_percat.json", "w"), indent=1)
    print(out["routing"])
    for c in UNREGISTERED:
        print(f"{c:28s} n={out['n_test'][c]:6d} " + " ".join(f"{d}={out['recall_mean'][d][c]:.3f}" for d in rec))


if __name__ == "__main__":
    main()
