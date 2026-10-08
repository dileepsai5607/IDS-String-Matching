"""
bloom_sweep.py

Re-runs ONLY the Bloom filter bit-array-size sweep (same 3,000-packet sample,
seed=123, k=7, N=12 signatures as benchmark.py) with the corrected
false-positive-rate denominator (negative queries, not filter-positive
windows). The accuracy/throughput/memory results in results_table.csv are
unaffected and are deliberately not re-timed.

Usage: python3 bloom_sweep.py
"""
import json

from legacy.benchmark import load_payloads, bloom_size_sweep, write_bloom_sweep_csv

SIZES = [100, 200, 400, 800, 1600, 6400, 25600, 80000]


def main():
    packets = load_payloads("processed/kdd_payloads.txt")
    signatures = [s.strip() for s in open("signatures/signatures.txt") if s.strip()]
    sweep = []
    for hash_fn in ("crc32", "blake2b", "independent"):
        sweep += bloom_size_sweep(signatures, packets, sizes=SIZES, hash_fn=hash_fn)
    write_bloom_sweep_csv(sweep)
    for r in sweep:
        print(f"{r['hash_fn']:11s} M={r['bits']:6d}  queries={r['queries']:,}  neg={r['negative_queries']:,}  "
              f"filter+={r['filter_positive_windows']}  FP={r['fp_windows']}  "
              f"expFP={r['expected_fp_windows']:.3f}  FPR={r['observed_fp_rate']:.3e}  "
              f"theory={r['theoretical_fp_rate']:.3e}  FDR={r['observed_fdr']:.4f}  "
              f"| distinct neg={r['distinct_negative_windows']:,} dFP={r['distinct_fp_windows']} "
              f"exp={r['expected_distinct_fp']:.2f} dFPR={r['distinct_fp_rate']:.3e}")
    try:
        with open("results/legacy/summary.json") as f:
            summary = json.load(f)
        summary["bloom_fp_sweep"] = sweep
        with open("results/legacy/summary.json", "w") as f:
            json.dump(summary, f, indent=2)
    except FileNotFoundError:
        pass


if __name__ == "__main__":
    main()
