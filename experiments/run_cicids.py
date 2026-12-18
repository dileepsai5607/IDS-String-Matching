"""
experiments/run_cicids.py -- third dataset: CICIDS2017 (MachineLearningCVE flows).

Same label-free protocol as the KDD Cup 99 study, applied to CICFlowMeter flows:
  * each flow is serialized into a pseudo-packet of 27 tokens built only from
    observable flow features (the Label column is never written);
  * REGISTERED categories: per category min(TEST_PER_REG, floor(n/2)) flows go
    to the test set, the rest to training; UNREGISTERED categories: all flows go
    to the test set, so neither the signature miner nor any learner sees them;
    BENIGN: TEST_BENIGN flows to the test set, the rest to training;
  * signatures are learned with experiments.signatures parameters; the FP budget
    is measured on a uniform sample of MINE_BENIGN training benign flows;
  * learners (MLP / RF / GBT) on the 77 numeric features, <= 20,000 flows per
    class, ten seeds; cascades = exact match first, learner otherwise.
Non-finite feature values (Flow Bytes/s, Flow Packets/s) are set to 0.

Outputs: signatures/signatures_cic.txt, results/cic_summary.json,
         results/cic_detection_runs.csv, results/cic_per_category_recall.csv
Usage: python3 -m experiments.run_cicids
"""
from __future__ import annotations

import csv
import glob
import json
import random
import time
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from experiments.run_detection import CAP_PER_CLASS, SEEDS, ci95
from experiments.signatures import CAND_SAMPLE, FP_BUDGET, MAX_SIGS_PER_CLASS, MIN_GAIN, TARGET, ngrams
from matchers.aho_corasick import AhoCorasick

DATA_GLOB = "CICIDS2017/*.pcap_ISCX.csv"
BENIGN = "BENIGN"
REGISTERED = ["DoS Hulk", "PortScan", "DDoS", "DoS GoldenEye", "FTP-Patator", "SSH-Patator",
              "Web Attack Brute Force"]
UNREGISTERED = ["DoS slowloris", "DoS Slowhttptest", "Bot", "Web Attack XSS",
                "Web Attack Sql Injection", "Infiltration", "Heartbleed"]
SPLIT_SEED = 42
TEST_PER_REG = 1000
TEST_BENIGN = 20000
MINE_BENIGN = 200000


def load():
    parts = []
    for f in sorted(glob.glob(DATA_GLOB)):
        d = pd.read_csv(f, low_memory=False, encoding="latin-1")
        d.columns = [c.strip() for c in d.columns]
        d["day_file"] = f.split("/")[-1]
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    df["Label"] = (df["Label"].astype(str).str.replace(r"[^\x20-\x7e]+", " ", regex=True)
                   .str.replace(r"\s+", " ", regex=True).str.strip())
    df = df.drop(columns=["Fwd Header Length.1"])
    return df


def _b(v):
    v = float(v)
    if not np.isfinite(v):
        return "inf"
    if v < 0:
        return "neg"
    return f"b{int(v).bit_length()}"


def pseudo_packet(r):
    toks = [
        f"dport={int(r['Destination Port'])}", f"dur={_b(r['Flow Duration'])}",
        f"fpk={_b(r['Total Fwd Packets'])}", f"bpk={_b(r['Total Backward Packets'])}",
        f"fby={int(r['Total Length of Fwd Packets'])}", f"bby={int(r['Total Length of Bwd Packets'])}",
        f"fmax={int(r['Fwd Packet Length Max'])}", f"fmin={int(r['Fwd Packet Length Min'])}",
        f"bmax={int(r['Bwd Packet Length Max'])}", f"bmin={int(r['Bwd Packet Length Min'])}",
        f"fin={int(r['FIN Flag Count'])}", f"syn={int(r['SYN Flag Count'])}",
        f"rst={int(r['RST Flag Count'])}", f"psh={int(r['PSH Flag Count'])}",
        f"ack={int(r['ACK Flag Count'])}", f"urg={int(r['URG Flag Count'])}",
        f"ece={int(r['ECE Flag Count'])}", f"down={int(r['Down/Up Ratio'])}",
        f"winf={int(r['Init_Win_bytes_forward'])}", f"winb={int(r['Init_Win_bytes_backward'])}",
        f"act={_b(r['act_data_pkt_fwd'])}", f"seg={int(r['min_seg_size_forward'])}",
        f"iat={_b(r['Flow IAT Mean'])}", f"fhdr={_b(r['Fwd Header Length'])}",
        f"bhdr={_b(r['Bwd Header Length'])}", f"act_t={_b(r['Active Max'])}", f"idle={_b(r['Idle Max'])}",
    ]
    return " " + " ".join(toks) + " "


def _bcol(x):
    x = np.asarray(x, dtype=np.float64)
    out = np.empty(len(x), dtype=object)
    fin = np.isfinite(x)
    neg = fin & (x < 0)
    pos = fin & ~neg
    bl = np.zeros(len(x), dtype=np.int64)
    v = x[pos].astype(np.int64)
    bl[pos] = np.where(v > 0, np.floor(np.log2(np.maximum(v, 1))).astype(np.int64) + 1, 0)
    out[pos] = np.char.add("b", bl[pos].astype(str))
    out[neg] = "neg"
    out[~fin] = "inf"
    return out


def build_packets(df):
    """Vectorized version of pseudo_packet() for the whole frame (identical output)."""
    I = lambda c: df[c].to_numpy(dtype=np.float64).astype(np.int64).astype(str)
    B = lambda c: _bcol(df[c].to_numpy())
    cols = [("dport=", lambda: I("Destination Port")), ("dur=", lambda: B("Flow Duration")),
            ("fpk=", lambda: B("Total Fwd Packets")), ("bpk=", lambda: B("Total Backward Packets")),
            ("fby=", lambda: I("Total Length of Fwd Packets")), ("bby=", lambda: I("Total Length of Bwd Packets")),
            ("fmax=", lambda: I("Fwd Packet Length Max")), ("fmin=", lambda: I("Fwd Packet Length Min")),
            ("bmax=", lambda: I("Bwd Packet Length Max")), ("bmin=", lambda: I("Bwd Packet Length Min")),
            ("fin=", lambda: I("FIN Flag Count")), ("syn=", lambda: I("SYN Flag Count")), ("rst=", lambda: I("RST Flag Count")),
            ("psh=", lambda: I("PSH Flag Count")), ("ack=", lambda: I("ACK Flag Count")), ("urg=", lambda: I("URG Flag Count")),
            ("ece=", lambda: I("ECE Flag Count")), ("down=", lambda: I("Down/Up Ratio")),
            ("winf=", lambda: I("Init_Win_bytes_forward")), ("winb=", lambda: I("Init_Win_bytes_backward")),
            ("act=", lambda: B("act_data_pkt_fwd")), ("seg=", lambda: I("min_seg_size_forward")),
            ("iat=", lambda: B("Flow IAT Mean")), ("fhdr=", lambda: B("Fwd Header Length")),
            ("bhdr=", lambda: B("Bwd Header Length")), ("act_t=", lambda: B("Active Max")), ("idle=", lambda: B("Idle Max"))]
    out = [" "] * len(df)
    for p, f in cols:
        out = [o + p + v + " " for o, v in zip(out, f().tolist())]
    return out


def make_split(labels):
    rng = random.Random(SPLIT_SEED)
    by = defaultdict(list)
    for i, lab in enumerate(labels):
        by[lab].append(i)
    test, train = [], []
    for lab in sorted(by):
        ids = by[lab][:]
        rng.shuffle(ids)
        if lab == BENIGN:
            k = TEST_BENIGN
        elif lab in REGISTERED:
            k = min(TEST_PER_REG, len(ids) // 2)
        elif lab in UNREGISTERED:
            k = len(ids)
        else:
            raise ValueError(lab)
        test += ids[:k]
        train += ids[k:]
    assert not set(test) & set(train) and len(test) + len(train) == len(labels)
    return sorted(train), sorted(test)


def mine(packets, labels, train_idx, cats):
    rng = random.Random(42)
    train_by = defaultdict(list)
    for i in train_idx:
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
    sigs, report = [], {}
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
        full = train_by[c]
        ac = AhoCorasick(chosen) if chosen else None
        hit = sum(1 for i in full if ac and ac.search(packets[i]))
        report[c] = {"train_records": len(full), "signatures": len(chosen),
                     "train_coverage": hit / len(full) if full else 0.0,
                     "benign_hits_max": max((hits[s] for s in chosen), default=0)}
        sigs += chosen
    seen, uniq = set(), []
    for s in sigs:
        if s not in seen:
            seen.add(s)
            uniq.append(s)
    return uniq, report, len(ben)


def metrics(y, pred, lab):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    m = {"accuracy": (tp + tn) / len(y), "precision": tp / (tp + fp) if tp + fp else 0.0,
         "recall": tp / (tp + fn), "f1": f1_score(y, pred, zero_division=0),
         "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
         "fpr": fp / (fp + tn), "FP": int(fp), "FN": int(fn), "TP": int(tp), "TN": int(tn),
         "recall_registered": pred[np.isin(lab, REGISTERED)].mean(),
         "recall_unregistered": pred[np.isin(lab, UNREGISTERED)].mean()}
    for c in REGISTERED + UNREGISTERED:
        if (lab == c).any():
            m[f"rec_{c}"] = pred[lab == c].mean()
    return m


def main():
    t0 = time.time()
    df = load()
    labels = df["Label"].tolist()
    present = sorted(set(labels))
    print("records", len(df), Counter(labels), flush=True)
    global REGISTERED, UNREGISTERED
    REGISTERED = [c for c in REGISTERED if c in present]
    UNREGISTERED = [c for c in UNREGISTERED if c in present]
    train, test = make_split(labels)
    pk = build_packets(df)
    print("packets built", round(time.time() - t0), "s", flush=True)
    sigs, report, n_ben = mine(pk, labels, train, REGISTERED)
    with open("signatures/signatures_cic.txt", "w", encoding="utf8") as f:
        f.write("".join(s.strip() + "\n" for s in sigs))
    print("signatures", len(sigs), "mined", round(time.time() - t0), "s", flush=True)
    for c, r in report.items():
        print("  ", c, r, flush=True)

    lab_all = np.array(labels)
    y_all = (lab_all != BENIGN).astype(int)
    te, tr = np.array(test), np.array(train)
    lab_te, y_te = lab_all[te], y_all[te]
    ac = AhoCorasick(sigs)
    exact = np.array([1 if ac.search(pk[i]) else 0 for i in te])
    # training benign FP rate of the signature set (on the mining sample population: all training benign)
    rng0 = np.random.default_rng(0)
    tr_ben = tr[lab_all[tr] == BENIGN]
    samp = rng0.choice(tr_ben, min(200000, len(tr_ben)), replace=False)
    train_fpr = float(np.mean([1 if ac.search(pk[i]) else 0 for i in samp]))

    feats = [c for c in df.columns if c not in ("Label", "day_file")]
    day_files = sorted(df["day_file"].unique().tolist())
    del pk
    import gc
    gc.collect()
    X = np.empty((len(df), len(feats)), dtype=np.float32)
    for j, c in enumerate(feats):
        col = df[c].to_numpy(dtype=np.float64, copy=True)
        col[~np.isfinite(col)] = 0.0
        X[:, j] = col
        df.drop(columns=[c], inplace=True)
    del df
    gc.collect()
    sc = StandardScaler().fit(X[tr])
    Xte = sc.transform(X[te])
    lab_tr = lab_all[tr]

    rows = [{"seed": "-", "detector": "exact", **metrics(y_te, exact, lab_te)}]
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        sub = []
        for c in np.unique(lab_tr):
            ids = np.flatnonzero(lab_tr == c)
            if len(ids) > CAP_PER_CLASS:
                ids = rng.choice(ids, CAP_PER_CLASS, replace=False)
            sub.append(ids)
        sub = tr[np.sort(np.concatenate(sub))]
        Xs, ys = sc.transform(X[sub]), y_all[sub]
        models = {
            "mlp": MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu", solver="adam", max_iter=200,
                                 early_stopping=True, n_iter_no_change=5, random_state=seed),
            "rf": RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=seed),
            "gbt": HistGradientBoostingClassifier(random_state=seed),
        }
        for name, model in models.items():
            model.fit(Xs, ys)
            p = model.predict(Xte).astype(int)
            casc = np.where(exact == 1, 1, p)
            rows.append({"seed": seed, "detector": name, "n_train": len(sub), **metrics(y_te, p, lab_te)})
            rows.append({"seed": seed, "detector": f"exact+{name}", "n_train": len(sub), **metrics(y_te, casc, lab_te)})
        print(f"seed {seed}: " + "  ".join(f"{r['detector']} F1={r['f1']:.4f} FP={r['FP']} unreg={r['recall_unregistered']:.3f}"
                                             for r in rows if r["seed"] == seed), flush=True)

    keys = sorted({k for r in rows for k in r} - {"seed", "detector"})
    with open("results/cic_detection_runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["seed", "detector"] + keys)
        w.writeheader()
        w.writerows(rows)
    dets = ["exact", "mlp", "rf", "gbt", "exact+mlp", "exact+rf", "exact+gbt"]
    mk = ["accuracy", "precision", "recall", "f1", "macro_f1", "fpr", "FP",
          "recall_registered", "recall_unregistered"]
    summ = {"records": len(labels), "day_files": day_files,
            "label_counts": dict(Counter(labels)), "registered": REGISTERED, "unregistered": UNREGISTERED,
            "train": len(tr), "test": len(te), "test_benign": int((lab_te == BENIGN).sum()),
            "test_registered": int(np.isin(lab_te, REGISTERED).sum()),
            "test_unregistered": int(np.isin(lab_te, UNREGISTERED).sum()),
            "mine_benign_sample": n_ben, "n_signatures": len(sigs),
            "distinct_lengths": len({len(s) for s in sigs}), "signature_report": report,
            "exact_fpr_train_benign_sample": train_fpr, "n_features": len(feats), "detectors": {}}
    for d in dets:
        summ["detectors"][d] = {k: dict(zip(("mean", "sd", "ci95"), ci95([r[k] for r in rows if r["detector"] == d])))
                                for k in mk}
    tests = {}
    for base in ("mlp", "rf", "gbt"):
        for key in ("f1", "recall_registered", "recall_unregistered"):
            a = np.array([r[key] for r in rows if r["detector"] == f"exact+{base}"])
            b = np.array([r[key] for r in rows if r["detector"] == base])
            dd = a - b
            p = float(stats.wilcoxon(a, b).pvalue) if np.any(dd != 0) else 1.0
            tests[f"exact+{base} vs {base} ({key})"] = {"median_diff": float(np.median(dd)), "p": p,
                                                        "wins": int((dd > 0).sum()), "losses": int((dd < 0).sum())}
    summ["wilcoxon"] = tests
    summ["runtime_s"] = round(time.time() - t0, 1)
    json.dump(summ, open("results/cic_summary.json", "w"), indent=2)
    with open("results/cic_per_category_recall.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["category", "registered", "n_test"] + dets)
        for c in REGISTERED + UNREGISTERED:
            w.writerow([c, c in REGISTERED, int((lab_te == c).sum())] +
                       [f"{np.mean([r[f'rec_{c}'] for r in rows if r['detector'] == d]):.4f}" for d in dets])
    for d in dets:
        s = summ["detectors"][d]
        print(f"{d:10s} F1={s['f1']['mean']:.4f}±{s['f1']['ci95']:.4f} mF1={s['macro_f1']['mean']:.4f} "
              f"prec={s['precision']['mean']:.4f} FPR={100*s['fpr']['mean']:.3f}% reg={s['recall_registered']['mean']:.4f} "
              f"unreg={s['recall_unregistered']['mean']:.4f}±{s['recall_unregistered']['ci95']:.4f}")
    for k, v in tests.items():
        print(" ", k, v)
    print("train benign FPR of signatures", train_fpr, "runtime", summ["runtime_s"])


if __name__ == "__main__":
    main()
