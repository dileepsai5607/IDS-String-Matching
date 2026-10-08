"""
experiments/run_bloom.py -- Bloom-filter false-positive sweep on the learned
signature database.

The filter screens every window of every registered signature length of each
pseudo-packet. Windows are enumerated once for a fixed sample of 3,000 records
(seed 123); every configuration (hashing scheme x bit-array size) is then
evaluated on each DISTINCT window string, and per-query counts are obtained by
weighting with how often each window occurs. This is equivalent to querying
every window of every record, but much faster.

  distinct FP rate = false-positive distinct negative windows / distinct negative windows
  per-query FP rate = false-positive queries / negative queries
  theory           = (1 - e^{-kN/M})^k

Hashing schemes: crc32 (double hashing, CRC32 base), blake2b (double hashing,
BLAKE2b base), enhanced (enhanced double hashing, BLAKE2b base), independent
(k independent BLAKE2b-derived indexes).

Output: results/bloom_fp_sweep_v2.csv
Usage: python3 -m experiments.run_bloom
"""
from __future__ import annotations

import csv
import math
import random
from collections import Counter

from experiments.data import load_raw
from experiments.run_detection import load_signatures
from experiments.signatures import load_or_build_packets
from matchers.bloom_filter import BloomFilter

K = 7
SIZES = [100, 200, 400, 800, 1600, 3200, 6400, 12800, 25600, 51200]
SCHEMES = ["crc32", "blake2b", "enhanced", "independent"]
SAMPLE, SEED = 3000, 123


def main():
    df = load_raw()
    packets = load_or_build_packets(df)
    sigs = load_signatures()
    sig_set = set(sigs)
    lengths = sorted({len(s) for s in sigs})
    rng = random.Random(SEED)
    idx = list(range(len(packets)))
    rng.shuffle(idx)
    windows = Counter()
    for i in idx[:SAMPLE]:
        t = packets[i]
        for m in lengths:
            for j in range(len(t) - m + 1):
                windows[t[j:j + m]] += 1
    neg = {w: c for w, c in windows.items() if w not in sig_set}
    n_q = sum(windows.values())
    n_negq = sum(neg.values())
    print(f"N={len(sigs)} signatures, {len(lengths)} distinct lengths, {n_q:,} queries, "
          f"{n_negq:,} negative queries, {len(neg):,} distinct negative windows", flush=True)
    rows = []
    for scheme in SCHEMES:
        for M in SIZES:
            bf = BloomFilter(size=M, hash_count=K, hash_fn=scheme)
            for s in sigs:
                bf.add(s)
            fp_d = fp_q = 0
            for w, c in neg.items():
                if w in bf:
                    fp_d += 1
                    fp_q += c
            theory = (1 - math.exp(-K * len(sigs) / M)) ** K
            rows.append({"HashFn": scheme, "BitArraySize": M, "HashCount": K, "N": len(sigs),
                         "Queries": n_q, "NegativeQueries": n_negq, "FPQueries": fp_q,
                         "ObservedFPRate": fp_q / n_negq, "DistinctNegativeWindows": len(neg),
                         "DistinctFPWindows": fp_d, "DistinctFPRate": fp_d / len(neg),
                         "TheoreticalFPRate": theory, "ExpectedDistinctFP": theory * len(neg)})
            print(f"{scheme:11s} M={M:6d} distinctFP={fp_d:6d} (exp {theory*len(neg):10.2f})  "
                  f"dFPR={fp_d/len(neg):.3e} theory={theory:.3e}  queryFPR={fp_q/n_negq:.3e}", flush=True)
    with open("results/bloom_fp_sweep_v2.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
