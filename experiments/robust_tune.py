"""
experiments/robust_tune.py -- do the conclusions survive hyperparameter tuning?

For one dataset: a validation split (20%, stratified by category) is drawn from
the seed-42 class-capped TRAINING subsample; every configuration of a small grid
is fitted on the other 80% and scored by validation macro-F1 (the test set is
never used). The best configuration of each learner is then trained with the
ten seeds exactly as in the main experiments and scored, alone and in a
cascade, on the test set.

Grid: MLP hidden (64,32)|(128,64) x alpha 1e-4|1e-3 x inputs standardized|
signed-log+standardized; RF max_features sqrt|0.3 x min_samples_leaf 1|3;
GBT learning_rate 0.1|0.2 x max_leaf_nodes 31|63.
Output: results/robust_tune_<dataset>.json
Usage: python3 -m experiments.robust_tune kdd|nsl|cic
"""
import itertools
import json
import sys
import time

import numpy as np
from sklearn.metrics import f1_score

from experiments.robust_common import (DEFAULT, binmetrics, capped, ci95, dense, exact_flags, load_ds,
                                       make_model, make_transform, rows_of, wilcoxon)

SEEDS = list(range(42, 52))
GRID = {
    "mlp": [{"hidden": h, "alpha": a, "inputs": i} for h, a, i in
            itertools.product([(64, 32), (128, 64)], [1e-4, 1e-3], ["std", "log"])],
    "rf": [{"max_features": m, "min_samples_leaf": l, "inputs": "std"} for m, l in
           itertools.product(["sqrt", 0.3], [1, 3])],
    "gbt": [{"learning_rate": r, "max_leaf_nodes": n, "inputs": "std"} for r, n in
            itertools.product([0.1, 0.2], [31, 63])],
}


def main():
    name = sys.argv[1]
    t0 = time.time()
    ds = load_ds(name)
    lab, normal = ds["labels"], ds["normal"]
    y = (lab != normal).astype(int)
    tr, te = ds["train"], ds["test"]
    groups = {"registered": ds["registered"], "unknown": ds["unknown"]}

    # ---- validation split from the seed-42 capped training subsample
    sub = tr[capped(lab[tr], np.random.default_rng(42))]
    rng = np.random.default_rng(0)
    val_mask = np.zeros(len(sub), bool)
    for c in np.unique(lab[sub]):
        ids = np.flatnonzero(lab[sub] == c)
        k = max(1, int(round(0.2 * len(ids)))) if len(ids) > 1 else 0
        val_mask[rng.choice(ids, k, replace=False)] = True
    fit, val = sub[~val_mask], sub[val_mask]
    tfs = {i: make_transform(ds, fit, i) for i in ("std", "log")}
    Xf = {i: tfs[i](rows_of(ds, fit)) for i in tfs}
    Xv = {i: tfs[i](rows_of(ds, val)) for i in tfs}
    chosen, val_scores = {}, {}
    for kind, grid in GRID.items():
        scores = []
        for cfg in grid:
            m = make_model(kind, cfg, 42).fit(dense(kind, Xf[cfg["inputs"]]), y[fit])
            p = m.predict(dense(kind, Xv[cfg["inputs"]]))
            scores.append(f1_score(y[val], p, average="macro"))
            print(f"  val {kind} {cfg} {scores[-1]:.5f}", flush=True)
        best = int(np.argmax(scores))
        chosen[kind] = grid[best]
        val_scores[kind] = [{"cfg": {k: (list(v) if isinstance(v, tuple) else v) for k, v in c.items()},
                             "val_macro_f1": s} for c, s in zip(grid, scores)]
    print("chosen", chosen, round(time.time() - t0), "s", flush=True)

    # ---- ten seeds with the chosen configurations
    ex = exact_flags(ds["sigs"], [ds["packets"][i] for i in te])
    tf_all = {i: make_transform(ds, tr, i) for i in ("std", "log")}
    Xte = {i: tf_all[i](rows_of(ds, te)) for i in tf_all}
    rows = []
    for seed in SEEDS:
        s = tr[capped(lab[tr], np.random.default_rng(seed))]
        for kind, cfg in chosen.items():
            Xs = tf_all[cfg["inputs"]](rows_of(ds, s))
            m = make_model(kind, cfg, seed).fit(dense(kind, Xs), y[s])
            p = m.predict(dense(kind, Xte[cfg["inputs"]])).astype(int)
            for det, pp in ((kind, p), (f"exact+{kind}", np.where(ex == 1, 1, p))):
                rows.append({"seed": seed, "det": det, **binmetrics(y[te], pp, lab[te], groups)})
        print("  seed", seed, round(time.time() - t0), "s", flush=True)
    summ = {}
    for d in sorted({r["det"] for r in rows}):
        rs = [r for r in rows if r["det"] == d]
        summ[d] = {k: dict(zip(("mean", "ci95"), ci95([r[k] for r in rs]))) for k in
                   ("f1", "macro_f1", "fpr", "precision", "rec_registered", "rec_unknown")}
    tests = {f"exact+{k} vs {k} (f1)": wilcoxon([r["f1"] for r in rows if r["det"] == f"exact+{k}"],
                                                 [r["f1"] for r in rows if r["det"] == k]) for k in chosen}
    out = {"dataset": name, "chosen": {k: {a: (list(b) if isinstance(b, tuple) else b) for a, b in v.items()}
                                       for k, v in chosen.items()},
           "validation": val_scores, "n_fit": int(len(fit)), "n_val": int(len(val)), "summary": summ,
           "wilcoxon": tests, "runtime_s": round(time.time() - t0, 1)}
    json.dump(out, open(f"results/robust_tune_{name}.json", "w"), indent=1)
    for d, v in summ.items():
        print(f"{d:10s} F1={v['f1']['mean']:.4f}±{v['f1']['ci95']:.4f} FPR={100*v['fpr']['mean']:.2f}% "
              f"reg={v['rec_registered']['mean']:.3f} unk={v['rec_unknown']['mean']:.3f}")
    print(tests)


if __name__ == "__main__":
    main()
