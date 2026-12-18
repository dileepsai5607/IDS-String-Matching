"""
ml_baseline.py

Adds a genuine soft-computing baseline (a feed-forward Artificial Neural
Network / multilayer perceptron) alongside the four classical string-matching
algorithms already benchmarked in benchmark.py, to directly test whether a
learned model can recover attacks that exact signature matching structurally
cannot (i.e. the 10 attack categories outside the 12-signature database).

Methodology, mirrored exactly from benchmark.py for direct comparability:
  - Same class-balanced evaluation sample (up to 300 records/class, seed=42)
    used for Table 3's Acc/Prec/Rec/F1 -- reconstructed here by index so the
    ANN is scored on the *identical* 3,374 held-out records.
  - Same uniform 20,000-record sample (seed=7) used for the throughput/
    latency/memory figures in Table 3.
  - Both evaluation samples are excluded from the ANN's training data (no
    leakage): the ANN is trained only on the remaining ~470k raw KDD rows.

Unlike the classical matchers, the ANN operates on the raw 41 numeric/
categorical KDD features (not the pseudo-packet text), since that is how a
soft-computing classifier is actually used in practice -- this is disclosed
explicitly in the paper text, not hidden.

Also evaluates the hybrid cascade of the paper (Algorithm 1): Aho-Corasick
exact matching on the pseudo-packet first, ANN fallback only on a non-match,
scored on the same test records.

Outputs: results/ml_baseline.json (metrics, incl. "hybrid_cascade") and a summary.
"""
from __future__ import annotations
import json
import random
import time
import tracemalloc
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

RAW_PATH = "KDD_Dataset/kddcup.data_10_percent/kddcup.data_10_percent"

COLUMN_NAMES = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins",
    "logged_in", "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label",
]

CATEGORICAL = ["protocol_type", "service", "flag"]

# The 12 signatures registered in the classical matchers' signature database
# (Section: Workflow Stages / Signature Database Construction).
REGISTERED = {
    "smurf", "neptune", "portsweep", "ipsweep", "nmap", "back", "teardrop",
    "satan", "warezmaster", "warezclient", "buffer_overflow", "guess_passwd",
}
# The 10 attack categories intentionally NOT in the signature database
# (Section 7.3's residual false negatives).
UNREGISTERED = {
    "pod", "land", "imap", "rootkit", "loadmodule", "ftp_write", "multihop",
    "phf", "perl", "spy",
}


def stratified_sample_indices(labels: List[str], per_class: int, seed: int = 42) -> List[int]:
    rng = random.Random(seed)
    by_label: Dict[str, List[int]] = {}
    for i, lab in enumerate(labels):
        by_label.setdefault(lab, []).append(i)
    idxs: List[int] = []
    for lab, ids in by_label.items():
        rng.shuffle(ids)
        idxs.extend(ids[:per_class])
    rng.shuffle(idxs)
    return idxs


def uniform_sample_indices(labels: List[str], n: int, seed: int = 7) -> List[int]:
    rng = random.Random(seed)
    idxs = list(range(len(labels)))
    rng.shuffle(idxs)
    return idxs[:n]


def main():
    t0 = time.time()
    print("Loading raw KDD Cup 99 10% dataset ...")
    df = pd.read_csv(RAW_PATH, header=None, names=COLUMN_NAMES)
    df["label"] = df["label"].str.rstrip(".")
    print(f"Loaded {len(df):,} rows in {time.time()-t0:.1f}s")

    labels = df["label"].tolist()
    binary_y = (df["label"] != "normal").astype(int).to_numpy()

    # Reconstruct the EXACT same evaluation samples used in benchmark.py.
    test_idx = stratified_sample_indices(labels, per_class=300, seed=42)
    timing_idx = uniform_sample_indices(labels, n=20000, seed=7)
    held_out = set(test_idx) | set(timing_idx)
    train_idx = [i for i in range(len(df)) if i not in held_out]
    print(f"Held out {len(test_idx)} (class-balanced test) + {len(timing_idx)} (timing) "
          f"= {len(held_out)} records; training on {len(train_idx):,} remaining rows.")

    feature_cols = [c for c in COLUMN_NAMES if c != "label"]
    X = df[feature_cols]

    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("num", StandardScaler(), [c for c in feature_cols if c not in CATEGORICAL]),
    ])

    X_train_raw = X.iloc[train_idx]
    y_train = binary_y[train_idx]
    X_test_raw = X.iloc[test_idx]
    y_test = binary_y[test_idx]
    labels_test = [labels[i] for i in test_idx]

    print("Fitting preprocessing (one-hot + scaling) on training data ...")
    pre.fit(X_train_raw)
    X_train = pre.transform(X_train_raw)
    X_test = pre.transform(X_test_raw)
    n_features = X_train.shape[1]
    print(f"Encoded feature dimension: {n_features}")

    print("Training MLP (64,32) ANN classifier ...")
    tracemalloc.start()
    t1 = time.time()
    clf = MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu",
                         solver="adam", max_iter=60, early_stopping=True,
                         n_iter_no_change=5, random_state=42)
    clf.fit(X_train, y_train)
    build_time_ms = (time.time() - t1) * 1000
    build_peak_mem = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    print(f"Trained in {build_time_ms/1000:.1f}s, {clf.n_iter_} iterations, "
          f"peak build memory {build_peak_mem/1e6:.2f} MB")

    # --- Accuracy on the class-balanced test set (matches Table 3 format) ---
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    # --- Recall broken out: registered vs. unregistered attack categories ---
    reg_mask = np.array([l in REGISTERED for l in labels_test])
    unreg_mask = np.array([l in UNREGISTERED for l in labels_test])
    reg_recall = recall_score(y_test[reg_mask], y_pred[reg_mask], zero_division=0) if reg_mask.sum() else float("nan")
    unreg_recall = recall_score(y_test[unreg_mask], y_pred[unreg_mask], zero_division=0) if unreg_mask.sum() else float("nan")
    n_unreg_caught = int(((y_pred == 1) & unreg_mask).sum())
    n_unreg_total = int(unreg_mask.sum())

    # --- Hybrid cascade: exact matching first, ANN fallback on a non-match ---
    # Uses the real Aho-Corasick matcher on the pseudo-packet text of the SAME
    # test records (processed/kdd_payloads.txt is line-aligned with the raw CSV).
    from matchers.aho_corasick import AhoCorasick
    signatures = [s.strip() for s in open("signatures/signatures.txt") if s.strip()]
    with open("processed/kdd_payloads.txt", encoding="utf8") as f:
        payloads = [line.rstrip("\n") for line in f]
    assert len(payloads) == len(df), "payload file not aligned with raw CSV"
    for i in test_idx:  # alignment sanity check on every test record
        lab = payloads[i].split()[-1].replace("label=", "").rstrip(".")
        assert lab == labels[i], f"label mismatch at row {i}"
    ac = AhoCorasick(signatures)
    exact_pred = np.array([1 if ac.search(payloads[i]) else 0 for i in test_idx])
    cascade_pred = np.where(exact_pred == 1, 1, y_pred)
    c_tn, c_fp, c_fn, c_tp = confusion_matrix(y_test, cascade_pred).ravel()
    exact_tn, exact_fp, exact_fn, exact_tp = confusion_matrix(y_test, exact_pred).ravel()
    cascade = {
        "accuracy": accuracy_score(y_test, cascade_pred),
        "precision": precision_score(y_test, cascade_pred, zero_division=0),
        "recall": recall_score(y_test, cascade_pred, zero_division=0),
        "f1": f1_score(y_test, cascade_pred, zero_division=0),
        "TP": int(c_tp), "FP": int(c_fp), "TN": int(c_tn), "FN": int(c_fn),
        "recall_registered_categories": recall_score(y_test[reg_mask], cascade_pred[reg_mask], zero_division=0),
        "recall_unregistered_categories": recall_score(y_test[unreg_mask], cascade_pred[unreg_mask], zero_division=0),
        "ann_invocations": int((exact_pred == 0).sum()),
        "exact_stage_confusion": {"TP": int(exact_tp), "FP": int(exact_fp), "TN": int(exact_tn), "FN": int(exact_fn)},
    }

    # --- Timing / throughput / memory on the SAME 20k uniform sample ---
    X_timing_raw = X.iloc[timing_idx]
    X_timing = pre.transform(X_timing_raw)
    t2 = time.time()
    tracemalloc.start()
    _ = clf.predict(X_timing)
    scan_peak_mem = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    scan_time_ms = (time.time() - t2) * 1000
    n_timing = len(timing_idx)
    throughput = n_timing / (scan_time_ms / 1000.0)
    latency_us = (scan_time_ms * 1000.0) / n_timing

    # Parameter memory (weights + biases), analogous to "structural memory"
    # reported for the classical matchers' automaton/hash tables.
    param_bytes = sum(w.nbytes for w in clf.coefs_) + sum(b.nbytes for b in clf.intercepts_)

    results = {
        "n_features": int(n_features),
        "n_train": len(train_idx),
        "n_test": len(test_idx),
        "n_timing": n_timing,
        "hidden_layer_sizes": [64, 32],
        "n_iter": int(clf.n_iter_),
        "accuracy": acc, "precision": prec, "recall": rec, "f1": f1,
        "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
        "recall_registered_categories": reg_recall,
        "recall_unregistered_categories": unreg_recall,
        "unregistered_attacks_caught": n_unreg_caught,
        "unregistered_attacks_total": n_unreg_total,
        "build_time_ms": build_time_ms,
        "build_peak_memory_bytes": build_peak_mem,
        "scan_time_ms": scan_time_ms,
        "avg_time_per_packet_us": latency_us,
        "throughput_pkt_s": throughput,
        "scan_peak_memory_bytes": scan_peak_mem,
        "param_memory_bytes": int(param_bytes),
        "hybrid_cascade": cascade,
    }

    with open("results/legacy/ml_baseline.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\n=== ANN (soft-computing) baseline results ===")
    for k, v in results.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
