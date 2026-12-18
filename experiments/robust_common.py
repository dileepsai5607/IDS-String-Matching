"""
experiments/robust_common.py -- shared loaders and training loop for the
robustness experiments (robust_cic.py, robust_tune.py, robust_evasion.py).

Datasets are loaded exactly as in run_detection.py (KDD Cup 99), run_nslkdd.py
(NSL-KDD, official split) and run_cicids.py (CICIDS2017, via the cache written
by cic_cache.py), with the same signatures, class cap and learner defaults.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from matchers.aho_corasick import AhoCorasick

CAP = 20000


def _sig(path):
    return [" " + s.strip() + " " for s in open(path, encoding="utf8") if s.strip()]


def load_ds(name):
    if name == "kdd":
        from experiments.data import FEATURES, REGISTERED, UNREGISTERED, load_raw, make_split
        from experiments.signatures import load_or_build_packets
        df = load_raw()
        labels = df["label"].to_numpy(dtype=str)
        sp = make_split(list(labels))
        return {"name": name, "frame": df[FEATURES].copy(), "labels": labels, "normal": "normal",
                "packets": load_or_build_packets(df), "train": np.array(sp["train"]), "test": np.array(sp["test"]),
                "registered": REGISTERED, "unknown": UNREGISTERED,
                "sigs": _sig("signatures/signatures_v2.txt"), "kind": "kdd"}
    if name == "nsl":
        import pandas as pd
        from experiments.data import FEATURES, REGISTERED, build_pseudo_packets
        from experiments.run_nslkdd import TEST, TRAIN, load
        tr, te = load(TRAIN), load(TEST)
        df = pd.concat([tr, te], ignore_index=True)
        labels = df["label"].to_numpy(dtype=str)
        train_cats = set(tr["label"]) - {"normal"}
        novel = sorted(set(te["label"]) - {"normal"} - train_cats)
        return {"name": name, "frame": df[FEATURES].copy(), "labels": labels, "normal": "normal",
                "packets": build_pseudo_packets(df), "train": np.arange(len(tr)),
                "test": np.arange(len(tr), len(df)), "registered": REGISTERED, "unknown": novel,
                "sigs": _sig("signatures/signatures_nsl.txt"), "kind": "kdd",
                "difficulty": df["difficulty"].to_numpy()}
    if name == "cic":
        from experiments.run_cicids import REGISTERED, UNREGISTERED, make_split
        labels = np.load("processed/cic_labels.npy")
        X = np.load("processed/cic_X.npy")
        with open("processed/cic_packets.txt", encoding="utf8") as f:
            packets = f.read().split("\n")[:len(labels)]
        train, test = make_split(list(labels))
        import json
        return {"name": name, "X": X, "feats": json.load(open("processed/cic_feats.json")), "labels": labels,
                "normal": "BENIGN", "packets": packets, "train": np.array(train), "test": np.array(test),
                "registered": REGISTERED, "unknown": UNREGISTERED,
                "sigs": _sig("signatures/signatures_cic.txt"), "kind": "cic"}
    raise ValueError(name)


def slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def make_transform(ds, fit_idx, inputs="std"):
    """Return f(indices or frame/array) -> model input, fitted on fit_idx."""
    if ds["kind"] == "kdd":
        from experiments.data import CATEGORICAL, FEATURES
        num = [c for c in FEATURES if c not in CATEGORICAL]
        numpipe = StandardScaler() if inputs == "std" else make_pipeline(FunctionTransformer(slog), StandardScaler())
        ct = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL), ("num", numpipe, num)])
        ct.fit(ds["frame"].iloc[fit_idx])
        return lambda frame: ct.transform(frame)
    # float32 throughout, exactly as in run_cicids.py (StandardScaler keeps float32)
    sc = StandardScaler()
    f = (lambda a: a) if inputs == "std" else (lambda a: slog(a).astype(np.float32))
    sc.fit(f(np.asarray(ds["X"][fit_idx], dtype=np.float32)))
    return lambda arr: sc.transform(f(np.asarray(arr, dtype=np.float32)))


def rows_of(ds, idx):
    return ds["frame"].iloc[idx] if ds["kind"] == "kdd" else ds["X"][idx]


def capped(labels_train, rng, cap=CAP):
    sub = []
    for c in np.unique(labels_train):
        ids = np.flatnonzero(labels_train == c)
        if len(ids) > cap:
            ids = rng.choice(ids, cap, replace=False)
        sub.append(ids)
    return np.sort(np.concatenate(sub))


DEFAULT = {"mlp": {"hidden": (64, 32), "alpha": 1e-4, "inputs": "std"},
           "rf": {"max_features": "sqrt", "min_samples_leaf": 1, "inputs": "std"},
           "gbt": {"learning_rate": 0.1, "max_leaf_nodes": 31, "inputs": "std"}}


def make_model(kind, cfg, seed):
    if kind == "mlp":
        return MLPClassifier(hidden_layer_sizes=cfg["hidden"], alpha=cfg["alpha"], activation="relu", solver="adam",
                             max_iter=200, early_stopping=True, n_iter_no_change=5, random_state=seed)
    if kind == "rf":
        return RandomForestClassifier(n_estimators=100, max_features=cfg["max_features"],
                                      min_samples_leaf=cfg["min_samples_leaf"], n_jobs=-1, random_state=seed)
    return HistGradientBoostingClassifier(learning_rate=cfg["learning_rate"], max_leaf_nodes=cfg["max_leaf_nodes"],
                                          random_state=seed)


def dense(kind, X):
    return X.toarray() if kind == "gbt" and hasattr(X, "toarray") else X


def exact_flags(sigs, texts):
    ac = AhoCorasick(sigs)
    return np.array([1 if ac.search(t) else 0 for t in texts])


def binmetrics(y, p, lab, groups):
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    m = {"f1": f1_score(y, p, zero_division=0), "macro_f1": f1_score(y, p, average="macro", zero_division=0),
         "fpr": fp / (fp + tn) if fp + tn else 0.0, "precision": tp / (tp + fp) if tp + fp else 0.0}
    for g, cats in groups.items():
        sel = np.isin(lab, cats)
        m[f"rec_{g}"] = float(p[sel].mean()) if sel.any() else float("nan")
    return m


def ci95(v):
    v = np.asarray(v, dtype=float)
    if len(v) < 2 or np.all(v == v[0]):
        return float(v.mean()), 0.0
    return float(v.mean()), float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v)))


def wilcoxon(a, b):
    a, b = np.asarray(a), np.asarray(b)
    d = a - b
    p = float(stats.wilcoxon(a, b).pvalue) if np.any(d != 0) else 1.0
    return {"median_diff": float(np.median(d)), "p": p, "wins": int((d > 0).sum()), "losses": int((d < 0).sum())}
