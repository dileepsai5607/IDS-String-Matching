"""
ml_multiseed.py

Repeats the MLP and hybrid-cascade evaluation of ml_baseline.py over several
MLP training seeds, to quantify run-to-run variability (the paper previously
reported a single run with seed 42).

Held fixed across seeds (identical to ml_baseline.py / benchmark.py):
  - class-balanced test set (<=300/class, sampling seed 42) -> 3,374 records
  - uniform timing sample (20,000 records, sampling seed 7), excluded from training
  - training pool: the remaining 470,786 records
  - preprocessing (one-hot + standardization, fitted on the training pool)
  - stage-1 exact matching (Aho-Corasick; identical for all four matchers)
Varied: only the MLP's random_state (weight init, shuffling, validation split).

Also reports a Wilson 95% interval for the unregistered-category recall of the
seed-42 run, reflecting the finite number (340) of unregistered test records.

Outputs: results/ml_multiseed.csv (one row per seed + mean/sd rows) and
         results/ml_multiseed.json
"""
import csv
import json
import math
import statistics
import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from matchers.aho_corasick import AhoCorasick
from legacy.ml_baseline import (CATEGORICAL, COLUMN_NAMES, RAW_PATH, REGISTERED, UNREGISTERED,
                         stratified_sample_indices, uniform_sample_indices)

SEEDS = [42, 43, 44, 45, 46]


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def metrics(y, pred, reg_mask, unreg_mask):
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "recall_reg": recall_score(y[reg_mask], pred[reg_mask], zero_division=0),
        "recall_unreg": recall_score(y[unreg_mask], pred[unreg_mask], zero_division=0),
        "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
    }


def main():
    df = pd.read_csv(RAW_PATH, header=None, names=COLUMN_NAMES)
    df["label"] = df["label"].str.rstrip(".")
    labels = df["label"].tolist()
    y_all = (df["label"] != "normal").astype(int).to_numpy()

    test_idx = stratified_sample_indices(labels, per_class=300, seed=42)
    timing_idx = uniform_sample_indices(labels, n=20000, seed=7)
    held = set(test_idx) | set(timing_idx)
    train_idx = [i for i in range(len(df)) if i not in held]

    feats = [c for c in COLUMN_NAMES if c != "label"]
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("num", StandardScaler(), [c for c in feats if c not in CATEGORICAL]),
    ])
    X = df[feats]
    X_train = pre.fit_transform(X.iloc[train_idx])
    X_test = pre.transform(X.iloc[test_idx])
    y_train, y_test = y_all[train_idx], y_all[test_idx]
    lab_test = [labels[i] for i in test_idx]
    reg = np.array([l in REGISTERED for l in lab_test])
    unreg = np.array([l in UNREGISTERED for l in lab_test])

    sigs = [s.strip() for s in open("signatures/signatures.txt") if s.strip()]
    with open("processed/kdd_payloads.txt", encoding="utf8") as f:
        payloads = [line.rstrip("\n") for line in f]
    ac = AhoCorasick(sigs)
    exact = np.array([1 if ac.search(payloads[i]) else 0 for i in test_idx])

    rows = []
    for seed in SEEDS:
        t0 = time.time()
        clf = MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu", solver="adam",
                            max_iter=60, early_stopping=True, n_iter_no_change=5,
                            random_state=seed)
        clf.fit(X_train, y_train)
        ann = clf.predict(X_test)
        cas = np.where(exact == 1, 1, ann)
        m_ann = metrics(y_test, ann, reg, unreg)
        m_cas = metrics(y_test, cas, reg, unreg)
        row = {"seed": seed, "epochs": int(clf.n_iter_), "train_s": round(time.time() - t0, 1)}
        row.update({f"mlp_{k}": v for k, v in m_ann.items()})
        row.update({f"cascade_{k}": v for k, v in m_cas.items()})
        rows.append(row)
        print(f"seed {seed}: epochs={row['epochs']} MLP acc={m_ann['accuracy']:.4f} "
              f"F1={m_ann['f1']:.4f} unreg={m_ann['recall_unreg']:.4f} FP={m_ann['FP']} | "
              f"cascade acc={m_cas['accuracy']:.4f} F1={m_cas['f1']:.4f} "
              f"unreg={m_cas['recall_unreg']:.4f} FP={m_cas['FP']} FN={m_cas['FN']}")

    keys = [k for k in rows[0] if k != "seed"]
    mean = {"seed": "mean", **{k: statistics.mean(r[k] for r in rows) for k in keys}}
    sd = {"seed": "sd", **{k: statistics.stdev(r[k] for r in rows) for k in keys}}
    seed42 = rows[0]
    k_unreg = round(seed42["mlp_recall_unreg"] * unreg.sum())
    lo, hi = wilson(k_unreg, int(unreg.sum()))

    with open("results/legacy/ml_multiseed.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows + [mean, sd]:
            w.writerow(r)
    with open("results/legacy/ml_multiseed.json", "w") as f:
        json.dump({"seeds": SEEDS, "runs": rows, "mean": mean, "sd": sd,
                   "n_unregistered_test": int(unreg.sum()),
                   "seed42_unreg_recall_wilson95": [lo, hi]}, f, indent=2)

    print("\nmean +- sd over seeds", SEEDS)
    for k in ["mlp_accuracy", "mlp_precision", "mlp_recall", "mlp_f1", "mlp_recall_reg",
              "mlp_recall_unreg", "mlp_FP", "mlp_FN", "cascade_accuracy", "cascade_precision",
              "cascade_recall", "cascade_f1", "cascade_recall_unreg", "cascade_FP", "cascade_FN", "epochs"]:
        print(f"  {k:22s} {mean[k]:.4f} +- {sd[k]:.4f}")
    print(f"seed-42 unregistered recall {k_unreg}/{int(unreg.sum())}, Wilson 95% CI [{lo:.3f}, {hi:.3f}]")


if __name__ == "__main__":
    main()
