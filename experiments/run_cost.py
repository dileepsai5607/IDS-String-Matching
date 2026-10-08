"""
experiments/run_cost.py -- computational cost of the four matchers.

All four matchers run in all-matches mode (no early exit after the first hit;
the Bloom matcher screens every window of every signature length).

1. Agreement check: all four matchers must make identical decisions on the
   7,906-record test set with the learned signature database.
2. Cost at the learned database: construction time, structural memory (peak
   traced allocation during construction), throughput and per-record latency on
   the 20,000-record uniform timing sample.
3. Scalability: N = 12, 50, 100, 500, 1,000, 5,000, 10,000 signatures. Databases
   are the learned signatures extended with distinct token n-grams (n = 2..6)
   sampled from registered-category TRAINING pseudo-packets. Each (matcher, N)
   scans the same timing records for up to TIME_BUDGET seconds (at least
   MIN_RECORDS, at most MAX_RECORDS records). Usage with --scale-only reruns
   only this step (the cost table and agreement check are kept). Bloom filters use
   M = max(80,000, 20 N) bits and k = 7.

Outputs: results/cost_table.csv, results/scalability.csv, results/cost_summary.json
Usage: python3 -m experiments.run_cost
"""
from __future__ import annotations

import csv
import json
import random
import time
import tracemalloc

from experiments.data import REGISTERED, load_raw, make_split
from experiments.run_detection import load_signatures
from experiments.signatures import load_or_build_packets
from matchers.aho_corasick import AhoCorasick
from matchers.bloom_filter import BloomSignatureMatcher
from matchers.kmp import KMPMatcher
from matchers.rabin_karp import RabinKarpMatcher

SCALE_N = [12, 50, 100, 500, 1000, 5000, 10000]
TIME_BUDGET = 15.0
MIN_RECORDS, MAX_RECORDS = 5, 20000


# All matchers run in "all-matches" mode: every registered signature is checked
# for every record (no early exit after the first hit), as a rule engine that must
# report every matching rule does. Detection = at least one signature matched.
class KMPMulti:
    def __init__(self, sigs):
        self.e = [KMPMatcher(s) for s in sigs]

    def detect(self, t):
        return sum(e.search(t) for e in self.e) > 0


class RKMulti:
    def __init__(self, sigs):
        self.e = [RabinKarpMatcher(s) for s in sigs]

    def detect(self, t):
        return sum(e.search(t) for e in self.e) > 0


class ACOne:
    def __init__(self, sigs):
        self.e = AhoCorasick(sigs)

    def detect(self, t):
        return self.e.count_matches(t) > 0


class BloomOne:
    def __init__(self, sigs):
        self.e = BloomSignatureMatcher(sigs, size=max(80000, 20 * len(sigs)), hash_count=7)

    def detect(self, t):
        return self.e.match(t)


MATCHERS = {"KMP": KMPMulti, "Rabin-Karp": RKMulti, "Aho-Corasick": ACOne, "Bloom filter": BloomOne}


def build(cls, sigs):
    tracemalloc.start()
    t0 = time.perf_counter()
    m = cls(sigs)
    bt = time.perf_counter() - t0
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return m, bt, peak


def scan(m, texts, budget=None):
    t0 = time.perf_counter()
    n = 0
    for t in texts:
        m.detect(t)
        n += 1
        if budget is not None and n >= MIN_RECORDS and time.perf_counter() - t0 > budget:
            break
    el = time.perf_counter() - t0
    return n, el


def extended_db(base, packets, train_idx, labels, n_target, seed=0):
    if n_target <= len(base):
        return base[:n_target]
    rng = random.Random(seed)
    pool = [i for i in train_idx if labels[i] in REGISTERED]
    have, out = set(base), list(base)
    while len(out) < n_target:
        toks = packets[rng.choice(pool)].split()
        n = rng.randint(2, 6)
        i = rng.randint(0, len(toks) - n)
        g = " " + " ".join(toks[i:i + n]) + " "
        if g not in have:
            have.add(g)
            out.append(g)
    return out


def main():
    import sys
    scale_only = "--scale-only" in sys.argv
    df = load_raw()
    labels = df["label"].tolist()
    packets = load_or_build_packets(df)
    split = make_split(labels)
    sigs = load_signatures()
    test_texts = [packets[i] for i in split["test"]]
    timing_texts = [packets[i] for i in split["timing"]]

    if scale_only:
        return scalability(sigs, packets, split, labels, timing_texts)

    # 1. agreement
    decisions = {}
    for name, cls in MATCHERS.items():
        m = cls(sigs)
        decisions[name] = [m.detect(t) for t in test_texts]
    ref = decisions["Aho-Corasick"]
    agree = {k: sum(a == b for a, b in zip(v, ref)) for k, v in decisions.items()}
    assert all(v == len(ref) for v in agree.values()), agree
    print("agreement on test set:", agree, flush=True)

    # 2. cost at the learned database
    rows = []
    for name, cls in MATCHERS.items():
        m, bt, peak = build(cls, sigs)
        n, el = scan(m, timing_texts)
        rows.append({"matcher": name, "n_signatures": len(sigs), "build_ms": bt * 1e3,
                     "struct_memory_B": peak, "records": n, "scan_s": el,
                     "throughput_rps": n / el, "latency_us": el / n * 1e6})
        print(rows[-1], flush=True)
    with open("results/cost_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    scalability(sigs, packets, split, labels, timing_texts, rows, agree, ref)


def scalability(sigs, packets, split, labels, timing_texts, rows=None, agree=None, ref=None):
    srows = []
    for N in SCALE_N:
        db = extended_db(sigs, packets, split["train"], labels, N)
        lengths = len({len(s) for s in db})
        for name, cls in MATCHERS.items():
            m, bt, peak = build(cls, db)
            n, el = scan(m, timing_texts[:MAX_RECORDS], budget=TIME_BUDGET)
            srows.append({"N": N, "matcher": name, "distinct_lengths": lengths, "build_ms": bt * 1e3,
                          "struct_memory_B": peak, "records_timed": n,
                          "throughput_rps": n / el, "latency_us": el / n * 1e6})
            print(srows[-1], flush=True)
    with open("results/scalability.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(srows[0]))
        w.writeheader()
        w.writerows(srows)
    if rows is None:
        with open("results/cost_summary.json") as f:
            prev = json.load(f)
        rows, agree = prev["cost"], prev["agreement"]
        n_ref, n_det = prev["agreement_test_records"], prev["detected_on_test"]
    else:
        n_ref, n_det = len(ref), int(sum(ref))
    with open("results/cost_summary.json", "w") as f:
        json.dump({"agreement_test_records": n_ref, "agreement": agree,
                   "detected_on_test": n_det, "cost": rows, "scalability": srows,
                   "params": {"TIME_BUDGET_s": TIME_BUDGET, "MIN_RECORDS": MIN_RECORDS,
                              "MAX_RECORDS": MAX_RECORDS, "bloom_bits": "max(80000, 20N)", "k": 7}},
                  f, indent=2)


if __name__ == "__main__":
    main()
