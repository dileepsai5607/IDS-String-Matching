"""
experiments/robust_cic.py -- leakage and hold-out robustness on CICIDS2017.

  dedup   the main split and models (10 seeds), scored on the full test set and
          on the test flows whose 77-feature vector never occurs in training
  block   per-category contiguous hold-out: the LAST min(1,000, n/2) flows of
          each registered category and, within every day file, the last benign
          flows (20,000 in total, proportional to each file's benign count), in
          file order; signatures re-learned on the new training set; 10 seeds
  lofo    leave-one-family-out: each attack family is withheld in turn from
          signature learning and training; all other categories are registered;
          3 seeds per fold

Output: results/robust_cic.json
Usage: python3 -m experiments.robust_cic [dedup|block|lofo ...]
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from collections import defaultdict

import numpy as np

from experiments.robust_common import (DEFAULT, capped, ci95, exact_flags, binmetrics, load_ds, make_model,
                                       make_transform, wilcoxon)
from experiments.run_cicids import BENIGN, mine

SEEDS10 = list(range(42, 52))
SEEDS3 = [42, 43, 44]
OUT = "results/robust_cic.json"
FAMILIES = {"DoS": ["DoS Hulk", "DoS GoldenEye", "DoS slowloris", "DoS Slowhttptest"],
            "DDoS": ["DDoS"], "PortScan": ["PortScan"], "Brute force": ["FTP-Patator", "SSH-Patator"],
            "Web": ["Web Attack Brute Force", "Web Attack XSS", "Web Attack Sql Injection"],
            "Bot": ["Bot"], "Infiltration": ["Infiltration"], "Heartbleed": ["Heartbleed"]}


def run(ds, train, test, sigs, seeds, groups, subsets=None):
    """Train default learners on capped subsamples of `train`, score cascades on `test`."""
    lab, y = ds["labels"], (ds["labels"] != BENIGN).astype(int)
    ex = exact_flags(sigs, [ds["packets"][i] for i in test])
    tf = make_transform(ds, train)
    Xte = tf(ds["X"][test])
    subsets = subsets or {"all": np.ones(len(test), bool)}
    rows = []
    for s in subsets:
        rows.append({"seed": "-", "det": "exact", "subset": s,
                     **binmetrics(y[test][subsets[s]], ex[subsets[s]], lab[test][subsets[s]], groups)})
    for seed in seeds:
        sub = train[capped(lab[train], np.random.default_rng(seed))]
        Xs = tf(ds["X"][sub])
        for kind in ("mlp", "rf", "gbt"):
            m = make_model(kind, DEFAULT[kind], seed).fit(Xs, y[sub])
            p = m.predict(Xte).astype(int)
            for det, pp in ((kind, p), (f"exact+{kind}", np.where(ex == 1, 1, p))):
                for s, msk in subsets.items():
                    rows.append({"seed": seed, "det": det, "subset": s,
                                 **binmetrics(y[test][msk], pp[msk], lab[test][msk], groups)})
        print("   seed", seed, "done", flush=True)
    return rows, ex


def summarize(rows, keys):
    out = {}
    for s in sorted({r["subset"] for r in rows}):
        out[s] = {}
        for d in sorted({r["det"] for r in rows}):
            rs = [r for r in rows if r["det"] == d and r["subset"] == s]
            out[s][d] = {k: dict(zip(("mean", "ci95"), ci95([r[k] for r in rs]))) for k in keys if k in rs[0]}
        tests = {}
        for b in ("mlp", "rf", "gbt"):
            a_ = [r["f1"] for r in rows if r["det"] == f"exact+{b}" and r["subset"] == s]
            b_ = [r["f1"] for r in rows if r["det"] == b and r["subset"] == s]
            if len(a_) > 1:
                tests[f"exact+{b} vs {b} (f1)"] = wilcoxon(a_, b_)
        out[s]["wilcoxon"] = tests
    return out


def block_split(ds, registered, unregistered):
    lab = ds["labels"]
    files = np.load("processed/cic_file.npy")
    test = []
    for c in registered:
        ids = np.flatnonzero(lab == c)
        test += list(ids[-min(1000, len(ids) // 2):])
    for c in unregistered:
        test += list(np.flatnonzero(lab == c))
    ben = np.flatnonzero(lab == BENIGN)
    fb = files[ben]
    total = len(ben)
    for f in sorted(set(fb)):
        ids = ben[fb == f]
        k = int(round(20000 * len(ids) / total))
        test += list(ids[-k:])
    test = np.array(sorted(test))
    mask = np.ones(len(lab), bool)
    mask[test] = False
    return np.flatnonzero(mask), test


def main():
    todo = sys.argv[1:] or ["dedup", "block", "lofo"]
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    t0 = time.time()
    ds = load_ds("cic")
    lab = ds["labels"]
    groups = {"registered": ds["registered"], "unregistered": ds["unknown"]}
    keys = ["f1", "macro_f1", "fpr", "precision", "rec_registered", "rec_unregistered"]
    print("loaded", round(time.time() - t0), "s", flush=True)

    if "dedup" in todo:
        tr, te = ds["train"], ds["test"]
        X = ds["X"]
        trh = {X[i].tobytes() for i in tr}
        dup = np.array([X[i].tobytes() in trh for i in te])
        del trh
        subsets = {"all": np.ones(len(te), bool), "dedup": ~dup}
        rows, _ = run(ds, tr, te, ds["sigs"], SEEDS10, groups, subsets)
        byc = {c: {"n": int((lab[te] == c).sum()), "dup": int(dup[lab[te] == c].sum())}
               for c in [BENIGN] + ds["registered"] + ds["unknown"]}
        res["dedup"] = {"test": int(len(te)), "test_with_train_duplicate": int(dup.sum()), "by_category": byc,
                        "summary": summarize(rows, keys)}
        json.dump(res, open(OUT, "w"), indent=1)
        print("dedup done", round(time.time() - t0), "s; duplicates", int(dup.sum()), flush=True)

    if "block" in todo:
        tr, te = block_split(ds, ds["registered"], ds["unknown"])
        sigs, rep, _ = mine(ds["packets"], list(lab), list(tr), ds["registered"])
        rows, ex = run(ds, tr, te, sigs, SEEDS10, groups)
        trs = set(ds["train"].tolist())
        res["block"] = {"test": int(len(te)), "n_signatures": len(sigs), "signature_report": rep,
                        "overlap_with_main_train": int(sum(1 for i in te if i in trs)),
                        "summary": summarize(rows, keys)}
        json.dump(res, open(OUT, "w"), indent=1)
        print("block done", round(time.time() - t0), "s", flush=True)

    if "lofo" in todo:
        res["lofo"] = {}
        all_att = [c for c in sorted(set(lab)) if c != BENIGN]
        for fam, cats in FAMILIES.items():
            reg = [c for c in all_att if c not in cats]
            rng = random.Random(42)
            by = defaultdict(list)
            for i, c in enumerate(lab):
                by[c].append(i)
            test, train = [], []
            for c, ids in by.items():
                ids = ids[:]
                rng.shuffle(ids)
                k = 20000 if c == BENIGN else (len(ids) if c in cats else min(1000, len(ids) // 2))
                test += ids[:k]
                train += ids[k:]
            tr, te = np.array(sorted(train)), np.array(sorted(test))
            sigs, rep, _ = mine(ds["packets"], list(lab), list(tr), reg)
            g = {"registered": reg, "withheld": cats}
            rows, ex = run(ds, tr, te, sigs, SEEDS3, g)
            summ = summarize(rows, ["f1", "fpr", "rec_registered", "rec_withheld"])["all"]
            res["lofo"][fam] = {"withheld": cats, "n_withheld": int(np.isin(lab[te], cats).sum()),
                                "n_signatures": len(sigs), "summary": summ}
            json.dump(res, open(OUT, "w"), indent=1)
            print(f"lofo {fam}: n={res['lofo'][fam]['n_withheld']} " + " ".join(
                f"{d}={summ[d]['rec_withheld']['mean']:.3f}" for d in
                ("exact", "mlp", "rf", "gbt", "exact+mlp", "exact+rf", "exact+gbt")), round(time.time() - t0), "s",
                flush=True)


if __name__ == "__main__":
    main()
