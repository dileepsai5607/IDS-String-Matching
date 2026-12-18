"""
experiments/open_set_evasion.py -- feature-space mimicry attack (attacker A4) on CICIDS2017.

The attacker controls only the features of its own (forward) direction and the flow's
timing.  Every test attack flow is moved a fraction alpha towards the median benign
training flow on those features:  x' = (1 - alpha) x + alpha * median_benign,
rounded where the feature is integer-valued.  Pseudo-packets are rebuilt from the
modified features, so stage 1 sees the same change.  Benign test flows are untouched,
so every detector keeps its false-positive rate.

Detectors: exact, classifier, exact+classifier, three-stage and routed three-stage
(kNN novelty, 1% budget), for MLP / RF / GBT, 5 seeds, main split.
Output: results/open_set_evasion.json
Usage: python3 -m experiments.open_set_evasion [median|donor]
  median: towards the per-feature benign median; donor: towards the controllable
  features of a randomly drawn real benign training flow (one donor per attack flow)
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from experiments.open_set import NOV_CAL, NOV_FIT, P_LOW, Novelty, load, mine_by_cat
from experiments.robust_common import DEFAULT, capped, ci95, make_model
from experiments.run_cicids import BENIGN, REGISTERED, UNREGISTERED, build_packets, make_split
from matchers.aho_corasick import AhoCorasick

ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]
SEEDS = [42, 43, 44, 45, 46]
BUDGET = 0.01


def controllable(feats):
    keep = []
    for f in feats:
        fl = f.lower()
        if "bwd" in fl or "backward" in fl:
            continue
        if ("fwd" in fl or "forward" in fl or f in ("Flow Duration", "Total Fwd Packets") or fl.startswith("flow iat")):
            keep.append(f)
    return keep


def main():
    t0 = time.time()
    labels, X, packets = load()
    feats = json.load(open("processed/cic_feats.json"))
    ctrl = controllable(feats)
    cidx = np.array([feats.index(f) for f in ctrl])
    tr, te = map(np.array, make_split(list(labels)))
    y = (labels != BENIGN).astype(int)
    lab_te, y_te = labels[te], y[te]
    att = np.flatnonzero(y_te == 1)
    sigs, _, _ = mine_by_cat(packets, labels, tr, REGISTERED)
    ac = AhoCorasick(sigs)
    ben_tr = tr[labels[tr] == BENIGN]
    med = np.median(X[np.random.default_rng(0).choice(ben_tr, 200000, replace=False)][:, cidx], axis=0)
    is_int = np.array([np.all(np.mod(X[ben_tr[:200000], j], 1) == 0) for j in cidx])
    mode = sys.argv[1] if len(sys.argv) > 1 else "median"
    donors = X[np.random.default_rng(1).choice(ben_tr, len(att), replace=True)][:, cidx]
    variants = {}
    for a in ALPHAS:
        Xa = X[te].copy()
        target = med if mode == "median" else donors
        v = (1 - a) * Xa[att][:, cidx] + a * target
        v[:, is_int] = np.round(v[:, is_int])
        Xa[np.ix_(att, cidx)] = v
        df = pd.DataFrame(Xa, columns=feats)
        pk = build_packets(df)
        ex = np.array([1 if ac.search(t) else 0 for t in pk])
        variants[a] = (Xa, ex)
        print(f"alpha {a}: exact recall on attacks {ex[att].mean():.3f}", flush=True)
    sc = StandardScaler().fit(X[tr])
    groups = {"registered": REGISTERED, "unknown": UNREGISTERED}
    rows = []

    def add(seed, det, a, p):
        r = {"seed": seed, "det": det, "alpha": a, "fpr": float(p[y_te == 0].mean()),
             "recall": float(p[att].mean())}
        for g, cats in groups.items():
            r[f"rec_{g}"] = float(p[np.isin(lab_te, cats)].mean())
        rows.append(r)

    for a, (Xa, ex) in variants.items():
        add("-", "exact", a, ex)
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        sub = tr[capped(labels[tr], rng)]
        pool = np.setdiff1d(ben_tr, sub)
        pick = rng.choice(pool, NOV_FIT + NOV_CAL, replace=False)
        nov = Novelty("knn", seed).fit(X[pick[:NOV_FIT]])
        thr = float(np.quantile(nov.score(X[pick[NOV_FIT:]]), 1 - BUDGET))
        for kind in ("mlp", "rf", "gbt"):
            m = make_model(kind, DEFAULT[kind], seed).fit(sc.transform(X[sub]), y[sub])
            for a, (Xa, ex) in variants.items():
                pr = m.predict_proba(sc.transform(Xa))[:, 1]
                p = (pr > 0.5).astype(int)
                casc = np.maximum(ex, p)
                s = nov.score(Xa) > thr
                add(seed, kind, a, p)
                add(seed, f"exact+{kind}", a, casc)
                add(seed, f"3stage:{kind}+knn@{BUDGET}", a, np.maximum(casc, s.astype(int)))
                add(seed, f"routed:{kind}+knn@{BUDGET}", a, np.maximum(casc, (s & (pr >= P_LOW)).astype(int)))
        print(f"seed {seed} done {time.time()-t0:.0f}s", flush=True)
    summ = {}
    for d in sorted({r["det"] for r in rows}):
        summ[d] = {}
        for a in ALPHAS:
            rs = [r for r in rows if r["det"] == d and r["alpha"] == a]
            summ[d][str(a)] = {k: dict(zip(("mean", "ci95"), ci95([r[k] for r in rs])))
                               for k in ("fpr", "recall", "rec_registered", "rec_unknown")}
    json.dump({"mode": mode, "controllable_features": ctrl, "alphas": ALPHAS, "seeds": SEEDS, "budget": BUDGET,
               "rows": rows, "summary": summ}, open("results/open_set_evasion.json" if mode == "median" else f"results/open_set_evasion_{mode}.json", "w"), indent=1)
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()
