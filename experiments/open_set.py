"""
experiments/open_set.py -- three-stage open-set hybrid detector on CICIDS2017.

Stage 1  exact matching of learned signatures (unchanged from the MICA study)
Stage 2  supervised classifier (MLP / RF / GBT), optionally fed the per-category
         signature-hit vector as extra inputs ("sigfeat")
Stage 3  novelty detector fitted on BENIGN training flows only (isolation forest,
         autoencoder, k-nearest-neighbour distance); its threshold is the
         (1 - budget) quantile of its score on held-out benign TRAINING flows,
         so the false-alarm budget is fixed without looking at any attack.

Final rule (three-stage): attack if stage 1 matches, or the classifier says
attack, or the novelty score exceeds the threshold.  "routed" variant: stage 3
only sees flows whose classifier probability is >= P_LOW (not confidently benign).

Protocols
  main   the MICA split (7 registered / 7 unregistered categories), 10 seeds
  lofo   leave-one-family-out (8 families), 5 seeds per fold

Output: results/open_set_<protocol>.json   (one JSON per protocol, rows + summary)
Usage: python3 -m experiments.open_set main|lofo [family ...]
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from collections import defaultdict

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from experiments.robust_common import DEFAULT, capped, ci95, make_model, slog, wilcoxon
from experiments.robust_cic import FAMILIES
from experiments.run_cicids import BENIGN, mine
from matchers.aho_corasick import AhoCorasick

BUDGETS = [0.001, 0.005, 0.01, 0.02]
P_LOW = 0.01
NOV_FIT = 20000      # benign training flows used to fit each novelty model
NOV_CAL = 20000      # disjoint benign training flows used to set thresholds
SEEDS = {"main": list(range(42, 52)), "lofo": [42, 43, 44, 45, 46]}


def load():
    labels = np.load("processed/cic_labels.npy")
    X = np.load("processed/cic_X.npy")
    with open("processed/cic_packets.txt", encoding="utf8") as f:
        packets = f.read().split("\n")[:len(labels)]
    return labels, X, packets


def sig_hits(sigs_by_cat, texts):
    """Per-category hit matrix (n x categories) and any-hit vector."""
    cats = list(sigs_by_cat)
    acs = [AhoCorasick(sigs_by_cat[c]) if sigs_by_cat[c] else None for c in cats]
    H = np.zeros((len(texts), len(cats)), dtype=np.float32)
    for j, ac in enumerate(acs):
        if ac is None:
            continue
        H[:, j] = [1.0 if ac.search(t) else 0.0 for t in texts]
    return H, (H.max(axis=1) > 0).astype(int) if len(cats) else np.zeros(len(texts), int)


def mine_by_cat(packets, labels, train, cats):
    """Same procedure and parameters as run_cicids.mine(), but keeps the owner category of each signature."""
    from collections import Counter
    from experiments.run_cicids import MINE_BENIGN
    from experiments.signatures import CAND_SAMPLE, FP_BUDGET, MAX_SIGS_PER_CLASS, MIN_GAIN, TARGET, ngrams
    rng = random.Random(42)
    train_by = defaultdict(list)
    for i in train:
        train_by[labels[i]].append(i)
    cand_cover = {}
    for c in cats:
        ids = train_by[c][:]
        rng.shuffle(ids)
        ids = ids[:CAND_SAMPLE]
        cover = defaultdict(set)
        for j, i in enumerate(ids):
            for g in ngrams(packets[i]):
                cover[g].add(j)
        min_sup = 2 if len(ids) >= 4 else 1
        cand_cover[c] = ({g: s for g, s in cover.items() if len(s) >= min_sup}, len(ids))
    all_c = set().union(*[cv for cv, _ in cand_cover.values()])
    ben = train_by[BENIGN][:]
    rng.shuffle(ben)
    ben = ben[:MINE_BENIGN]
    hits = Counter()
    for i in ben:
        for g in ngrams(packets[i]):
            if g in all_c:
                hits[g] += 1
    budget = FP_BUDGET * len(ben)
    by, rep = {}, {}
    for c in cats:
        cov, n = cand_cover[c]
        adm = {g: s for g, s in cov.items() if hits[g] <= budget}
        covered, chosen = set(), []
        while len(chosen) < MAX_SIGS_PER_CLASS and adm:
            g = max(adm, key=lambda x: (len(adm[x] - covered), -len(x.split()), -len(x)))
            gain = len(adm[g] - covered)
            if gain == 0 or (chosen and gain < max(1, MIN_GAIN * n)):
                break
            chosen.append(g)
            covered |= adm[g]
            if len(covered) >= TARGET * n:
                break
        by[c] = chosen
        rep[c] = {"train_records": len(train_by[c]), "signatures": len(chosen)}
    seen, sigs = set(), []
    for c in cats:
        for s_ in by[c]:
            if s_ not in seen:
                seen.add(s_)
                sigs.append(s_)
    return sigs, by, rep


class Novelty:
    """Benign-only novelty scorers on sign-log + standardised features."""

    def __init__(self, kind, seed):
        self.kind, self.seed = kind, seed

    def fit(self, Xb):
        self.sc = StandardScaler().fit(slog(Xb))
        Z = self.sc.transform(slog(Xb)).astype(np.float32)
        if self.kind == "iforest":
            self.m = IsolationForest(n_estimators=200, random_state=self.seed, n_jobs=-1).fit(Z)
        elif self.kind == "ae":
            self.m = MLPRegressor(hidden_layer_sizes=(32, 8, 32), activation="relu", max_iter=200,
                                  early_stopping=True, n_iter_no_change=5, random_state=self.seed).fit(Z, Z)
        elif self.kind == "knn":
            self.m = NearestNeighbors(n_neighbors=5, n_jobs=-1).fit(Z)
        return self

    def score(self, X):
        Z = np.clip(self.sc.transform(slog(X)).astype(np.float32), -50, 50)
        if self.kind == "iforest":
            return -self.m.score_samples(Z)
        if self.kind == "ae":
            return ((self.m.predict(Z) - Z) ** 2).mean(axis=1)
        d, _ = self.m.kneighbors(Z)
        return d.mean(axis=1)


def metrics(y, p, lab, groups):
    tp = int(((p == 1) & (y == 1)).sum()); fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum()); tn = int(((p == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    m = {"f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0, "fpr": fp / (fp + tn) if fp + tn else 0.0,
         "precision": prec, "recall": rec}
    for g, cats in groups.items():
        sel = np.isin(lab, cats)
        m[f"rec_{g}"] = float(p[sel].mean()) if sel.any() else float("nan")
    return m


def run_fold(labels, X, packets, train, test, registered, groups, seeds, tag, log):
    y = (labels != BENIGN).astype(int)
    lab_te, y_te = labels[test], y[test]
    t0 = time.time()
    sigs, by_cat, rep = mine_by_cat(packets, labels, train, registered)
    texts_te = [packets[i] for i in test]
    ex = np.array([1 if AhoCorasick(sigs).search(t) else 0 for t in texts_te]) if sigs else np.zeros(len(test), int)
    H_te, _ = sig_hits(by_cat, texts_te)
    log(f"{tag}: {len(sigs)} signatures, mined in {time.time()-t0:.0f}s")
    sc = StandardScaler().fit(X[train])
    Xte = sc.transform(X[test])
    ben_tr = train[labels[train] == BENIGN]
    rows = [{"seed": "-", "det": "exact", **metrics(y_te, ex, lab_te, groups)}]
    for seed in seeds:
        rng = np.random.default_rng(seed)
        sub = train[capped(labels[train], rng)]
        Xs = sc.transform(X[sub])
        H_sub, _ = sig_hits(by_cat, [packets[i] for i in sub])
        # benign flows for novelty: fit and calibration sets disjoint from each other and from `sub`
        pool = np.setdiff1d(ben_tr, sub)
        pick = rng.choice(pool, min(NOV_FIT + NOV_CAL, len(pool)), replace=False)
        fit_b, cal_b = pick[:NOV_FIT], pick[NOV_FIT:]
        nov = {}
        for nk in ("iforest", "ae", "knn"):
            t1 = time.time()
            m = Novelty(nk, seed).fit(X[fit_b])
            cal = m.score(X[cal_b])
            nov[nk] = (m.score(X[test]), {b: float(np.quantile(cal, 1 - b)) for b in BUDGETS})
            log(f"  {tag} seed {seed} novelty {nk} {time.time()-t1:.0f}s")
            rows.append({"seed": seed, "det": f"nov:{nk}@0.01",
                         **metrics(y_te, (nov[nk][0] > nov[nk][1][0.01]).astype(int), lab_te, groups)})
        for kind in ("mlp", "rf", "gbt"):
            t1 = time.time()
            m = make_model(kind, DEFAULT[kind], seed).fit(Xs, y[sub])
            pr = m.predict_proba(Xte)[:, 1]
            p = (pr > 0.5).astype(int)
            casc = np.maximum(ex, p)
            rows.append({"seed": seed, "det": kind, **metrics(y_te, p, lab_te, groups)})
            rows.append({"seed": seed, "det": f"exact+{kind}", **metrics(y_te, casc, lab_te, groups)})
            # signature-hit vector as extra classifier inputs
            mf = make_model(kind, DEFAULT[kind], seed).fit(np.hstack([Xs, H_sub]), y[sub])
            pf = (mf.predict_proba(np.hstack([Xte, H_te]))[:, 1] > 0.5).astype(int)
            rows.append({"seed": seed, "det": f"sigfeat+{kind}", **metrics(y_te, np.maximum(ex, pf), lab_te, groups)})
            for nk, (s, thr) in nov.items():
                for b in BUDGETS:
                    three = np.maximum(casc, (s > thr[b]).astype(int))
                    rows.append({"seed": seed, "det": f"3stage:{kind}+{nk}@{b}", **metrics(y_te, three, lab_te, groups)})
                    routed = np.maximum(casc, ((s > thr[b]) & (pr >= P_LOW)).astype(int))
                    rows.append({"seed": seed, "det": f"routed:{kind}+{nk}@{b}", **metrics(y_te, routed, lab_te, groups)})
            log(f"  {tag} seed {seed} {kind} {time.time()-t1:.0f}s")
    return rows, {"n_signatures": len(sigs), "signature_report": rep}


def summarize(rows):
    out = {}
    for d in sorted({r["det"] for r in rows}):
        rs = [r for r in rows if r["det"] == d]
        out[d] = {k: dict(zip(("mean", "ci95"), ci95([r[k] for r in rs]))) for k in rs[0] if k not in ("seed", "det")}
    return out


def main():
    proto = sys.argv[1]
    only = sys.argv[2:]
    out_path = f"results/open_set_{proto}.json"
    res = json.load(open(out_path)) if os.path.exists(out_path) else {}
    logf = open(f"results/open_set_{proto}.log", "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n"); logf.flush()

    labels, X, packets = load()
    if proto == "main":
        from experiments.run_cicids import REGISTERED, UNREGISTERED, make_split
        tr, te = make_split(list(labels))
        tr, te = np.array(tr), np.array(te)
        groups = {"registered": REGISTERED, "unknown": UNREGISTERED}
        rows, info = run_fold(labels, X, packets, tr, te, REGISTERED, groups, SEEDS["main"], "main", log)
        res = {"info": info, "rows": rows, "summary": summarize(rows)}
        json.dump(res, open(out_path, "w"), indent=1)
    else:
        all_att = [c for c in sorted(set(labels)) if c != BENIGN]
        for fam, cats in FAMILIES.items():
            if only and fam not in only:
                continue
            reg = [c for c in all_att if c not in cats]
            rng = random.Random(42)
            by = defaultdict(list)
            for i, c in enumerate(labels):
                by[c].append(i)
            test, train = [], []
            for c, ids in by.items():
                ids = ids[:]
                rng.shuffle(ids)
                k = 20000 if c == BENIGN else (len(ids) if c in cats else min(1000, len(ids) // 2))
                test += ids[:k]
                train += ids[k:]
            tr, te = np.array(sorted(train)), np.array(sorted(test))
            groups = {"registered": reg, "withheld": cats}
            rows, info = run_fold(labels, X, packets, tr, te, reg, groups, SEEDS["lofo"], f"lofo {fam}", log)
            res[fam] = {"withheld": cats, "n_withheld": int(np.isin(labels[te], cats).sum()), "info": info,
                        "rows": rows, "summary": summarize(rows)}
            json.dump(res, open(out_path, "w"), indent=1)
            log(f"lofo {fam} saved")


if __name__ == "__main__":
    main()
