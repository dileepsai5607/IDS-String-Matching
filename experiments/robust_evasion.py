"""
experiments/robust_evasion.py -- signature evasion by padding (adversary A3).

An attacker who knows that exact byte counts appear in signatures pads each
attack flow with delta extra bytes in the client-to-server direction. For every
ATTACK record of the test set we add delta to the forward byte count (KDD /
NSL-KDD: src_bytes; CICIDS2017: Total Length of Fwd Packets, Subflow Fwd Bytes,
Fwd Packet Length Max, and delta / (forward packets) to Fwd Packet Length Mean
and Avg Fwd Segment Size), rewrite the corresponding pseudo-packet tokens, and
score the unchanged detectors (signatures and learners trained on clean data,
ten seeds). Benign records are never modified.

Output: results/robust_evasion_<dataset>.json
Usage: python3 -m experiments.robust_evasion kdd|nsl|cic
"""
import json
import re
import sys
import time

import numpy as np

from experiments.robust_common import (DEFAULT, binmetrics, capped, ci95, dense, exact_flags, load_ds,
                                       make_model, make_transform, rows_of)

SEEDS = list(range(42, 52))
DELTAS = [0, 1, 8, 64, 512]


def perturb(ds, idx, delta):
    """Return (model rows, texts) for records idx, attack records padded by delta bytes."""
    lab = ds["labels"][idx]
    att = lab != ds["normal"]
    texts = [ds["packets"][i] for i in idx]
    if ds["kind"] == "kdd":
        fr = ds["frame"].iloc[idx].copy()
        if delta:
            fr.loc[att, "src_bytes"] = fr.loc[att, "src_bytes"] + delta
            texts = [re.sub(r" src=(\d+) ", lambda m: f" src={int(m.group(1)) + delta} ", t) if a else t
                     for t, a in zip(texts, att)]
        return fr, texts
    X = ds["X"][idx].astype(np.float64)
    if delta:
        F = {f: j for j, f in enumerate(ds["feats"])}
        npk = np.maximum(X[:, F["Total Fwd Packets"]], 1)
        for f in ("Total Length of Fwd Packets", "Subflow Fwd Bytes", "Fwd Packet Length Max"):
            X[att, F[f]] += delta
        for f in ("Fwd Packet Length Mean", "Avg Fwd Segment Size"):
            X[att, F[f]] += delta / npk[att]
        def sub(t):
            t = re.sub(r" fby=(-?\d+) ", lambda m: f" fby={int(m.group(1)) + delta} ", t)
            return re.sub(r" fmax=(-?\d+) ", lambda m: f" fmax={int(m.group(1)) + delta} ", t)
        texts = [sub(t) if a else t for t, a in zip(texts, att)]
    return X.astype(np.float32), texts


def main():
    name = sys.argv[1]
    t0 = time.time()
    ds = load_ds(name)
    lab = ds["labels"]
    y = (lab != ds["normal"]).astype(int)
    tr, te = ds["train"], ds["test"]
    groups = {"registered": ds["registered"], "unknown": ds["unknown"]}
    tf = make_transform(ds, tr)
    views = {}
    for d in DELTAS:
        rows_d, texts = perturb(ds, te, d)
        views[d] = (tf(rows_d), exact_flags(ds["sigs"], texts))
    print("views built", round(time.time() - t0), "s", flush=True)
    rows = []
    for d in DELTAS:
        rows.append({"seed": "-", "delta": d, "det": "exact", **binmetrics(y[te], views[d][1], lab[te], groups)})
    for seed in SEEDS:
        s = tr[capped(lab[tr], np.random.default_rng(seed))]
        Xs = tf(rows_of(ds, s))
        for kind in ("mlp", "rf", "gbt"):
            m = make_model(kind, DEFAULT[kind], seed).fit(dense(kind, Xs), y[s])
            for d in DELTAS:
                Xt, ex = views[d]
                p = m.predict(dense(kind, Xt)).astype(int)
                for det, pp in ((kind, p), (f"exact+{kind}", np.where(ex == 1, 1, p))):
                    rows.append({"seed": seed, "delta": d, "det": det, **binmetrics(y[te], pp, lab[te], groups)})
        print("  seed", seed, round(time.time() - t0), "s", flush=True)
    summ = {}
    for d in DELTAS:
        summ[str(d)] = {}
        for det in sorted({r["det"] for r in rows}):
            rs = [r for r in rows if r["det"] == det and r["delta"] == d]
            summ[str(d)][det] = {k: dict(zip(("mean", "ci95"), ci95([r[k] for r in rs])))
                                 for k in ("f1", "rec_registered", "rec_unknown", "fpr")}
    json.dump({"dataset": name, "deltas": DELTAS, "summary": summ, "runtime_s": round(time.time() - t0, 1)},
              open(f"results/robust_evasion_{name}.json", "w"), indent=1)
    for d in DELTAS:
        print(f"delta={d}: " + "  ".join(f"{det}={summ[str(d)][det]['rec_registered']['mean']:.3f}"
                                         for det in ("exact", "mlp", "rf", "gbt", "exact+mlp", "exact+rf", "exact+gbt")))


if __name__ == "__main__":
    main()
