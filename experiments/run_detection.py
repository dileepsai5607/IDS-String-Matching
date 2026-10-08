"""
experiments/run_detection.py -- detection experiments on the label-free setup.

Detectors (all scored on the same 7,906-record test set of experiments/data.py):
  exact            stage 1 only: learned signatures, Aho-Corasick (all four
                   matchers give identical decisions; verified in run_cost.py)
  mlp, rf, gbt     learned classifiers alone (MLP 64/32; random forest, 100
                   trees; histogram gradient-boosted trees)
  exact+mlp, exact+rf, exact+gbt
                   hybrid cascades: exact match first, classifier only on a non-match

Each of 10 seeds (42-51) draws its own class-capped training subsample
(<= 20,000 records per category from the training split) and model
initialization; the split and signatures stay fixed. Unregistered categories
are absent from training by construction.

Outputs: results/detection_runs.csv, results/detection_summary.json,
         results/per_category_recall.csv
Usage: python3 -m experiments.run_detection
"""
from __future__ import annotations

import csv
import json
import math
import random
import time
from collections import defaultdict

import numpy as np
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from experiments.data import CATEGORICAL, FEATURES, REGISTERED, UNREGISTERED, load_raw, make_split
from experiments.signatures import load_or_build_packets
from matchers.aho_corasick import AhoCorasick

SEEDS = list(range(42, 52))
CAP_PER_CLASS = 20000
ATTACKS = REGISTERED + UNREGISTERED


def load_signatures(path="signatures/signatures_v2.txt"):
    return [" " + s.strip() + " " for s in open(path, encoding="utf8") if s.strip()]


def metrics(y, pred, lab):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    reg = np.isin(lab, REGISTERED)
    unreg = np.isin(lab, UNREGISTERED)
    m = {
        "accuracy": (tp + tn) / len(y),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": f1_score(y, pred, zero_division=0),
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "fpr": fp / (fp + tn),
        "recall_registered": pred[reg].mean(),
        "recall_unregistered": pred[unreg].mean(),
        "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
    }
    for c in ATTACKS:
        m[f"rec_{c}"] = pred[lab == c].mean()
    return m


def ci95(vals):
    vals = np.asarray(vals, dtype=float)
    if len(vals) < 2 or np.all(vals == vals[0]):
        return float(vals.mean()), 0.0, 0.0
    h = stats.t.ppf(0.975, len(vals) - 1) * vals.std(ddof=1) / math.sqrt(len(vals))
    return float(vals.mean()), float(vals.std(ddof=1)), float(h)


def main():
    t_start = time.time()
    df = load_raw()
    labels = df["label"].tolist()
    packets = load_or_build_packets(df)
    split = make_split(labels)
    sigs = load_signatures()
    lab_all = np.array(labels)
    y_all = (lab_all != "normal").astype(int)

    test = np.array(split["test"])
    train = np.array(split["train"])
    lab_test, y_test = lab_all[test], y_all[test]

    ac = AhoCorasick(sigs)
    exact = np.array([1 if ac.search(packets[i]) else 0 for i in test])

    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("num", StandardScaler(), [c for c in FEATURES if c not in CATEGORICAL]),
    ])
    X_all = df[FEATURES]
    pre.fit(X_all.iloc[train])
    X_test = pre.transform(X_all.iloc[test])
    X_train_full = pre.transform(X_all.iloc[train])
    lab_train = lab_all[train]

    rows = []
    rows.append({"seed": "-", "detector": "exact", **metrics(y_test, exact, lab_test)})
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        sub = []
        for c in np.unique(lab_train):
            ids = np.flatnonzero(lab_train == c)
            if len(ids) > CAP_PER_CLASS:
                ids = rng.choice(ids, CAP_PER_CLASS, replace=False)
            sub.append(ids)
        sub = np.sort(np.concatenate(sub))
        Xs, ys = X_train_full[sub], y_all[train][sub]
        models = {
            "mlp": MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu", solver="adam",
                                 max_iter=200, early_stopping=True, n_iter_no_change=5,
                                 random_state=seed),
            "rf": RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=seed),
            "gbt": HistGradientBoostingClassifier(random_state=seed),
        }
        for name, model in models.items():
            t0 = time.time()
            Xfit = Xs.toarray() if name == "gbt" and hasattr(Xs, "toarray") else Xs
            model.fit(Xfit, ys)
            Xt = X_test.toarray() if name == "gbt" and hasattr(X_test, "toarray") else X_test
            p = model.predict(Xt).astype(int)
            fit_s = time.time() - t0
            rows.append({"seed": seed, "detector": name, "fit_s": round(fit_s, 1),
                         "n_train": len(sub), **metrics(y_test, p, lab_test)})
            casc = np.where(exact == 1, 1, p)
            rows.append({"seed": seed, "detector": f"exact+{name}",
                         "n_train": len(sub), **metrics(y_test, casc, lab_test)})
        last = [r for r in rows if r["seed"] == seed]
        print(f"seed {seed}: " + "  ".join(f"{r['detector']} F1={r['f1']:.4f} FP={r['FP']} "
                                             f"unreg={r['recall_unregistered']:.3f}" for r in last),
              flush=True)

    keys = sorted({k for r in rows for k in r})
    with open("results/detection_runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["seed", "detector"] + [k for k in keys if k not in ("seed", "detector")])
        w.writeheader()
        for r in rows:
            w.writerow(r)

    dets = ["exact", "mlp", "rf", "gbt", "exact+mlp", "exact+rf", "exact+gbt"]
    summary = {"n_seeds": len(SEEDS), "seeds": SEEDS, "test_size": int(len(test)),
               "test_normal": int((lab_test == "normal").sum()),
               "test_registered": int(np.isin(lab_test, REGISTERED).sum()),
               "test_unregistered": int(np.isin(lab_test, UNREGISTERED).sum()),
               "n_signatures": len(sigs), "detectors": {}}
    metric_keys = ["accuracy", "precision", "recall", "f1", "macro_f1", "fpr",
                   "recall_registered", "recall_unregistered", "FP", "FN", "TP", "TN"]
    for d in dets:
        rs = [r for r in rows if r["detector"] == d]
        summary["detectors"][d] = {k: dict(zip(("mean", "sd", "ci95"), ci95([r[k] for r in rs])))
                                   for k in metric_keys}
    # paired Wilcoxon signed-rank tests (two-sided) on F1 across seeds
    tests = {}
    def paired(a, b, key="f1"):
        xa = [r[key] for r in rows if r["detector"] == a]
        xb = [r[key] for r in rows if r["detector"] == b]
        diff = np.array(xa) - np.array(xb)
        if np.all(diff == 0):
            return {"median_diff": 0.0, "p": 1.0, "wins": 0}
        res = stats.wilcoxon(xa, xb, zero_method="wilcox", alternative="two-sided")
        return {"median_diff": float(np.median(diff)), "p": float(res.pvalue),
                "wins": int((diff > 0).sum()), "n": len(diff)}
    for base in ("mlp", "rf", "gbt"):
        tests[f"exact+{base} vs {base} (F1)"] = paired(f"exact+{base}", base)
        tests[f"exact+{base} vs {base} (recall_registered)"] = paired(f"exact+{base}", base, "recall_registered")
    ex_f1 = rows[0]["f1"]
    for d in ("exact+mlp", "exact+rf", "exact+gbt"):
        vals = np.array([r["f1"] for r in rows if r["detector"] == d])
        res = stats.wilcoxon(vals - ex_f1, alternative="two-sided") if np.any(vals != ex_f1) else None
        tests[f"{d} vs exact (F1, one-sample)"] = {"median_diff": float(np.median(vals - ex_f1)),
                                                  "p": float(res.pvalue) if res else 1.0}
    summary["wilcoxon"] = tests
    summary["runtime_s"] = round(time.time() - t_start, 1)
    with open("results/detection_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # per-category recall (mean over seeds)
    with open("results/per_category_recall.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["category", "registered", "n_test"] + dets)
        for c in ATTACKS:
            w.writerow([c, c in REGISTERED, int((lab_test == c).sum())] +
                       [f"{np.mean([r[f'rec_{c}'] for r in rows if r['detector'] == d]):.4f}" for d in dets])

    print("\n=== summary (mean ± 95% CI half-width) ===")
    for d in dets:
        s = summary["detectors"][d]
        print(f"{d:10s} F1={s['f1']['mean']:.4f}±{s['f1']['ci95']:.4f}  acc={s['accuracy']['mean']:.4f}  "
              f"prec={s['precision']['mean']:.4f}  rec={s['recall']['mean']:.4f}  macroF1={s['macro_f1']['mean']:.4f}  "
              f"FP={s['FP']['mean']:.1f}  FPR={s['fpr']['mean']:.4f}  reg={s['recall_registered']['mean']:.4f}  "
              f"unreg={s['recall_unregistered']['mean']:.4f}±{s['recall_unregistered']['ci95']:.4f}")
    for k, v in tests.items():
        print(f"  {k}: {v}")
    print(f"runtime {summary['runtime_s']} s")


if __name__ == "__main__":
    main()
