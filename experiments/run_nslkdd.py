"""
experiments/run_nslkdd.py -- second dataset: NSL-KDD, official split.

NSL-KDD (Tavallaee et al., 2009) removes KDD Cup 99 duplicates and ships a fixed
train/test split. KDDTest+ contains 17 attack types that never occur in
KDDTrain+; these are "novel" to every detector here. Same label-free
pseudo-packets, same signature-learning parameters (experiments/signatures.py)
and same learners, seeds and class cap (experiments/run_detection.py).

  signatures   mined from KDDTrain+ only, for the 12 registered categories;
               FP budget 1e-4 of the 67,343 KDDTrain+ normal records
  learners     trained on KDDTrain+ (all its categories), <= 20,000 per class
  test         KDDTest+ (22,544) and its hard subset KDDTest-21 (difficulty < 21)
  groups       registered (12), other known (seen in KDDTrain+, no signature),
               novel (only in KDDTest+)
  transfer     the KDD Cup 99 signatures (signatures/signatures_v2.txt) applied
               unchanged to KDDTest+

Outputs: results/nsl_detection_runs.csv, results/nsl_summary.json,
         results/nsl_per_category_recall.csv, signatures/signatures_nsl.txt
Usage: python3 -m experiments.run_nslkdd
"""
from __future__ import annotations

import csv
import json
import time

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from experiments.data import CATEGORICAL, COLUMN_NAMES, FEATURES, REGISTERED, build_pseudo_packets
from experiments.run_detection import CAP_PER_CLASS, SEEDS, ci95, load_signatures
from experiments.signatures import mine
from matchers.aho_corasick import AhoCorasick

TRAIN, TEST = "NSL_KDD/KDDTrain+.txt", "NSL_KDD/KDDTest+.txt"


def load(path):
    df = pd.read_csv(path, header=None, names=COLUMN_NAMES + ["difficulty"])
    df["label"] = df["label"].str.rstrip(".")
    return df


def metrics(y, pred, lab, groups, subset=None):
    if subset is not None:
        y, pred, lab = y[subset], pred[subset], lab[subset]
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    m = {"accuracy": (tp + tn) / len(y), "precision": tp / (tp + fp) if tp + fp else 0.0,
         "recall": tp / (tp + fn), "f1": f1_score(y, pred, zero_division=0),
         "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
         "fpr": fp / (fp + tn), "FP": int(fp), "FN": int(fn), "TP": int(tp), "TN": int(tn)}
    for g, cats in groups.items():
        m[f"recall_{g}"] = pred[np.isin(lab, cats)].mean()
    return m


def main():
    t0 = time.time()
    tr, te = load(TRAIN), load(TEST)
    lab_tr, lab_te = tr["label"].to_numpy(), te["label"].to_numpy()
    pk_tr, pk_te = build_pseudo_packets(tr), build_pseudo_packets(te)
    train_cats = set(lab_tr) - {"normal"}
    test_cats = set(lab_te) - {"normal"}
    groups = {"registered": sorted(set(REGISTERED) & test_cats),
              "other_known": sorted((train_cats - set(REGISTERED)) & test_cats),
              "novel": sorted(test_cats - train_cats)}
    hard = te["difficulty"].to_numpy() < 21

    sigs, report, n_norm = mine(pk_tr, list(lab_tr), list(range(len(tr))))
    with open("signatures/signatures_nsl.txt", "w", encoding="utf8") as f:
        f.write("".join(s.strip() + "\n" for s in sigs))
    ac = AhoCorasick(sigs)
    exact = np.array([1 if ac.search(p) else 0 for p in pk_te])
    ac99 = AhoCorasick(load_signatures())
    exact99 = np.array([1 if ac99.search(p) else 0 for p in pk_te])
    tr_hits99 = np.array([1 if ac99.search(p) else 0 for p in pk_tr])

    y_tr, y_te = (lab_tr != "normal").astype(int), (lab_te != "normal").astype(int)
    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
                             ("num", StandardScaler(), [c for c in FEATURES if c not in CATEGORICAL])])
    Xtr = pre.fit_transform(tr[FEATURES])
    Xte = pre.transform(te[FEATURES])

    rows = []
    for name, p in (("exact", exact), ("exact_kdd99_sigs", exact99)):
        rows.append({"seed": "-", "detector": name, "subset": "test+", **metrics(y_te, p, lab_te, groups)})
        rows.append({"seed": "-", "detector": name, "subset": "test-21", **metrics(y_te, p, lab_te, groups, hard)})
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        sub = []
        for c in np.unique(lab_tr):
            ids = np.flatnonzero(lab_tr == c)
            if len(ids) > CAP_PER_CLASS:
                ids = rng.choice(ids, CAP_PER_CLASS, replace=False)
            sub.append(ids)
        sub = np.sort(np.concatenate(sub))
        models = {
            "mlp": MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu", solver="adam",
                                 max_iter=200, early_stopping=True, n_iter_no_change=5, random_state=seed),
            "rf": RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=seed),
            "gbt": HistGradientBoostingClassifier(random_state=seed),
        }
        for name, model in models.items():
            dense = name == "gbt"
            dn_ = lambda X: X.toarray() if dense and hasattr(X, "toarray") else X
            model.fit(dn_(Xtr[sub]), y_tr[sub])
            p = model.predict(dn_(Xte)).astype(int)
            casc = np.where(exact == 1, 1, p)
            for dn, pp in ((name, p), (f"exact+{name}", casc)):
                rows.append({"seed": seed, "detector": dn, "subset": "test+", **metrics(y_te, pp, lab_te, groups)})
                rows.append({"seed": seed, "detector": dn, "subset": "test-21",
                             **metrics(y_te, pp, lab_te, groups, hard)})
                for c in sorted(test_cats):
                    rows[-2][f"rec_{c}"] = pp[lab_te == c].mean()
        print(f"seed {seed}: " + "  ".join(f"{r['detector']} F1={r['f1']:.3f} nov={r['recall_novel']:.3f}"
                                             for r in rows if r["seed"] == seed and r["subset"] == "test+"), flush=True)

    keys = sorted({k for r in rows for k in r} - {"seed", "detector", "subset"})
    with open("results/nsl_detection_runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["seed", "detector", "subset"] + keys)
        w.writeheader()
        w.writerows(rows)

    dets = ["exact", "mlp", "rf", "gbt", "exact+mlp", "exact+rf", "exact+gbt", "exact_kdd99_sigs"]
    mk = ["accuracy", "precision", "recall", "f1", "macro_f1", "fpr", "FP",
          "recall_registered", "recall_other_known", "recall_novel"]
    summ = {"train": len(tr), "test": len(te), "test_21": int(hard.sum()),
            "train_normal": n_norm, "test_normal": int((lab_te == "normal").sum()),
            "groups": {g: {"categories": c, "n_test": int(np.isin(lab_te, c).sum()),
                           "n_test_21": int(np.isin(lab_te[hard], c).sum())} for g, c in groups.items()},
            "n_signatures": len(sigs), "signature_report": report,
            "kdd99_signatures_hits_on_nsl_train_normal": int(tr_hits99[lab_tr == "normal"].sum()),
            "detectors": {}}
    for sub in ("test+", "test-21"):
        summ["detectors"][sub] = {d: {k: dict(zip(("mean", "sd", "ci95"),
                                                   ci95([r[k] for r in rows if r["detector"] == d and r["subset"] == sub])))
                                      for k in mk} for d in dets}
    tests = {}
    for sub in ("test+", "test-21"):
        for base in ("mlp", "rf", "gbt"):
            for key in ("f1", "macro_f1"):
                a = np.array([r[key] for r in rows if r["detector"] == f"exact+{base}" and r["subset"] == sub])
                b = np.array([r[key] for r in rows if r["detector"] == base and r["subset"] == sub])
                d = a - b
                p = float(stats.wilcoxon(a, b).pvalue) if np.any(d != 0) else 1.0
                tests[f"{sub} exact+{base} vs {base} ({key})"] = {"median_diff": float(np.median(d)), "p": p,
                                                                  "wins": int((d > 0).sum()), "losses": int((d < 0).sum())}
    summ["wilcoxon"] = tests
    summ["runtime_s"] = round(time.time() - t0, 1)
    json.dump(summ, open("results/nsl_summary.json", "w"), indent=2)

    with open("results/nsl_per_category_recall.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["category", "group", "n_test"] + dets[:-1])
        for g, cats in groups.items():
            for c in cats:
                vals = []
                for d in dets[:-1]:
                    if d == "exact":
                        vals.append(exact[lab_te == c].mean())
                    else:
                        vals.append(np.mean([r[f"rec_{c}"] for r in rows if r["detector"] == d and r["subset"] == "test+"]))
                w.writerow([c, g, int((lab_te == c).sum())] + [f"{v:.4f}" for v in vals])

    for sub in ("test+", "test-21"):
        print(f"\n=== NSL-KDD {sub} ===")
        for d in dets:
            s = summ["detectors"][sub][d]
            print(f"{d:17s} F1={s['f1']['mean']:.3f}±{s['f1']['ci95']:.3f} mF1={s['macro_f1']['mean']:.3f} "
                  f"acc={s['accuracy']['mean']:.3f} prec={s['precision']['mean']:.3f} FPR={100*s['fpr']['mean']:.2f}% "
                  f"reg={s['recall_registered']['mean']:.3f} oth={s['recall_other_known']['mean']:.3f} "
                  f"nov={s['recall_novel']['mean']:.3f}±{s['recall_novel']['ci95']:.3f}")
    for k, v in tests.items():
        print(" ", k, v)
    print(json.dumps({k: summ[k] for k in ("train", "test", "test_21", "n_signatures", "groups",
                                           "kdd99_signatures_hits_on_nsl_train_normal")}, indent=1))
    for c, r in report.items():
        print(f"  {c:16s} {r}")
    print("runtime", summ["runtime_s"])


if __name__ == "__main__":
    main()
