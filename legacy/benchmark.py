"""
benchmark.py

Independent, per-algorithm benchmark of KMP / Rabin-Karp / Aho-Corasick /
Bloom Filter against the real, preprocessed KDD Cup 99 pseudo-packet corpus
(processed/kdd_payloads.txt, 494,021 payloads), used to populate Table I and
the Experimental Setup / Results section of the paper.

Two runs are performed, for two different purposes:

  1. STRATIFIED sample (capped at --per-class per label): used for the
     confusion-matrix metrics (accuracy/precision/recall/F1). The raw KDD
     10% distribution is extremely skewed (smurf 56.8%, neptune 21.7%,
     normal 19.7%, all 20 other attack types combined <2%), so evaluating on
     a uniform random sample would let a detector that only recognizes
     'smurf' and 'neptune' score >95% "accuracy" without detecting most
     attack types at all. Capping per class gives a fair read across attack
     diversity.

  2. UNIFORM random sample (--n-timing packets, natural class distribution):
     used purely for timing / throughput / memory, since real deployment
     traffic is not class-balanced.

A third, smaller sweep varies the Bloom filter's bit-array size to show the
empirical false-positive rate against the well-known theoretical Bloom
filter formula p ~= (1 - e^{-k n / m})^k, validating the soundness-analysis
claims in the paper with real numbers instead of assertion.

Outputs (into results/):
  results_table.csv        -- Table I data (one row per algorithm)
  bloom_fp_sweep.csv        -- empirical vs theoretical Bloom FP rate by size
  summary.json              -- full run metadata for the reproducibility notes
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import os
import random
import time
import tracemalloc
from typing import Dict, List, Tuple

from matchers.kmp import KMPMatcher
from matchers.rabin_karp import RabinKarpMatcher
from matchers.aho_corasick import AhoCorasick
from matchers.bloom_filter import BloomSignatureMatcher


def load_payloads(path: str) -> List[str]:
    with open(path, "r", encoding="utf8") as f:
        return [line.rstrip("\n") for line in f]


def extract_label(packet: str) -> str:
    lbl = packet.split()[-1].replace("label=", "")
    return lbl[:-1] if lbl.endswith(".") else lbl


def stratified_sample(packets: List[str], labels: List[str], per_class: int, seed: int = 42):
    rng = random.Random(seed)
    by_label: Dict[str, List[int]] = {}
    for i, lab in enumerate(labels):
        by_label.setdefault(lab, []).append(i)
    idxs: List[int] = []
    for lab, ids in by_label.items():
        rng.shuffle(ids)
        idxs.extend(ids[:per_class])
    rng.shuffle(idxs)
    return [packets[i] for i in idxs], [labels[i] for i in idxs]


def uniform_sample(packets: List[str], labels: List[str], n: int, seed: int = 7):
    rng = random.Random(seed)
    idxs = list(range(len(packets)))
    rng.shuffle(idxs)
    idxs = idxs[:n]
    return [packets[i] for i in idxs], [labels[i] for i in idxs]


class KMPMultiSignature:
    """Runs one KMPMatcher per registered signature (as ids_core.py does)."""
    def __init__(self, signatures):
        self.engines = [KMPMatcher(sig) for sig in signatures]

    def detect(self, text):
        return any(e.search(text) for e in self.engines)


class RabinKarpMultiSignature:
    def __init__(self, signatures):
        self.engines = [RabinKarpMatcher(sig) for sig in signatures]

    def detect(self, text):
        return any(e.search(text) for e in self.engines)


class AhoCorasickSingle:
    def __init__(self, signatures):
        self.engine = AhoCorasick(signatures)

    def detect(self, text):
        return self.engine.search(text)


class BloomSingle:
    def __init__(self, signatures, size=80000, hash_count=7):
        self.engine = BloomSignatureMatcher(signatures, size=size, hash_count=hash_count)

    def detect(self, text):
        return self.engine.match(text)


def run_confusion_benchmark(name, detector_factory, signatures, packets, labels) -> Dict:
    detector = detector_factory(signatures)

    tracemalloc.start()
    t0 = time.perf_counter()
    preds = [detector.detect(p) for p in packets]
    elapsed = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    tp = fp = tn = fn = 0
    for pred, lab in zip(preds, labels):
        actual = lab != "normal"
        if pred and actual:
            tp += 1
        elif pred and not actual:
            fp += 1
        elif not pred and not actual:
            tn += 1
        else:
            fn += 1

    n = len(packets)
    accuracy = (tp + tn) / n if n else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    result = {
        "algorithm": name, "n_packets": n,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1,
        "confusion_total_time_sec": elapsed,
        "confusion_peak_memory_bytes": peak,
    }
    if isinstance(detector, BloomSingle):
        result["bloom_tested_windows"] = detector.engine.tested_windows
        result["bloom_fp_windows"] = detector.engine.fp_windows
        result["bloom_window_fp_rate"] = (
            detector.engine.fp_windows / detector.engine.tested_windows
            if detector.engine.tested_windows else 0.0
        )
    return result


def run_timing_benchmark(name, detector_factory, signatures, packets) -> Dict:
    # Structural footprint: memory allocated while BUILDING the matcher over
    # the signature set (trie/fail-links for AC, per-signature LPS/hash
    # tables for KMP/RK, the bit array for Bloom) -- this is what Table I's
    # theoretical "Memory" column (Low/Medium-High/Configurable) refers to.
    tracemalloc.start()
    t0 = time.perf_counter()
    detector = detector_factory(signatures)
    build_time = time.perf_counter() - t0
    _, build_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Scanning-time cost: transient memory touched while scanning packets
    # (separate from the standing structure size above).
    tracemalloc.start()
    t0 = time.perf_counter()
    for p in packets:
        detector.detect(p)
    elapsed = time.perf_counter() - t0
    _, scan_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    n = len(packets)
    return {
        "algorithm": name,
        "build_time_sec": build_time,
        "build_peak_memory_bytes": build_peak,
        "scan_total_time_sec": elapsed,
        "avg_time_per_packet_us": (elapsed / n) * 1e6 if n else 0.0,
        "throughput_packets_per_sec": (n / elapsed) if elapsed > 0 else float("inf"),
        "timing_peak_memory_bytes": scan_peak,
        "n_packets_timed": n,
    }


def theoretical_bloom_fp(m: int, k: int, n_items: int) -> float:
    return (1 - math.exp(-k * n_items / m)) ** k


def bloom_size_sweep(signatures, packets, sizes, hash_count=7, max_packets=3000, seed=123,
                     hash_fn="crc32") -> List[Dict]:
    """Empirical Bloom filter false-positive rate vs. bit-array size.

    false-positive rate (FPR) = false-positive windows / NEGATIVE queries
        (windows that are not registered signatures) -- the quantity the
        classical formula (1 - e^{-kN/M})^k predicts.
    false-discovery rate (FDR) = false-positive windows / filter-positive windows
        -- the fraction of filter hits that are spurious and trigger a wasted
        exact verification.
    Both are reported per QUERY (traffic-weighted: a window string that recurs
    in many packets is counted every time) and per DISTINCT window string
    (each unique negative string counted once). The classical formula assumes
    independent queries, so the distinct-window rate is the one directly
    comparable to theory; the per-query rate is what a deployment experiences.
    (An earlier version of this function divided by filter-positive windows
    only and reported that ratio as the FPR; that was the FDR, not the FPR.)
    """
    rng = random.Random(seed)
    sample = packets[:]
    rng.shuffle(sample)
    sample = sample[:max_packets]
    sig_set = set(signatures)
    lengths = sorted(set(len(x) for x in signatures if x))
    distinct = set()
    for p in sample:
        for m in lengths:
            for i in range(len(p) - m + 1):
                distinct.add(p[i:i + m])
    distinct_neg = [w for w in distinct if w not in sig_set]
    rows = []
    for size in sizes:
        bsm = BloomSignatureMatcher(signatures, size=size, hash_count=hash_count, hash_fn=hash_fn)
        for p in sample:
            bsm.match(p)
        fpr = bsm.fp_windows / bsm.negative_queries if bsm.negative_queries else 0.0
        d_fp = sum(1 for w in distinct_neg if w in bsm.bloom)
        d_fpr = d_fp / len(distinct_neg) if distinct_neg else 0.0
        fdr = bsm.fp_windows / bsm.tested_windows if bsm.tested_windows else 0.0
        theoretical = theoretical_bloom_fp(size, hash_count, len(signatures))
        rows.append({
            "hash_fn": hash_fn, "bits": size, "hash_count": hash_count,
            "queries": bsm.queries, "negative_queries": bsm.negative_queries,
            "filter_positive_windows": bsm.tested_windows, "fp_windows": bsm.fp_windows,
            "observed_fp_rate": fpr, "observed_fdr": fdr,
            "theoretical_fp_rate": theoretical,
            "expected_fp_windows": theoretical * bsm.negative_queries,
            "distinct_negative_windows": len(distinct_neg),
            "distinct_fp_windows": d_fp,
            "distinct_fp_rate": d_fpr,
            "expected_distinct_fp": theoretical * len(distinct_neg),
        })
    return rows


def write_bloom_sweep_csv(sweep, path="results/legacy/bloom_fp_sweep.csv"):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["HashFn", "BitArraySize", "HashCount", "Queries", "NegativeQueries",
                    "FilterPositiveWindows", "FPWindows", "ExpectedFPWindows",
                    "ObservedFPRate", "TheoreticalFPRate", "ObservedFDR",
                    "DistinctNegativeWindows", "DistinctFPWindows",
                    "ExpectedDistinctFP", "DistinctFPRate"])
        for row in sweep:
            w.writerow([row["hash_fn"], row["bits"], row["hash_count"], row["queries"],
                        row["negative_queries"], row["filter_positive_windows"],
                        row["fp_windows"], f"{row['expected_fp_windows']:.4f}",
                        f"{row['observed_fp_rate']:.3e}", f"{row['theoretical_fp_rate']:.3e}",
                        f"{row['observed_fdr']:.6f}",
                        row["distinct_negative_windows"], row["distinct_fp_windows"],
                        f"{row['expected_distinct_fp']:.4f}", f"{row['distinct_fp_rate']:.3e}"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--payloads", default="processed/kdd_payloads.txt")
    ap.add_argument("--signatures", default="signatures/signatures.txt")
    ap.add_argument("--per-class", type=int, default=300)
    ap.add_argument("--n-timing", type=int, default=20000)
    args = ap.parse_args()

    print(f"Loading payloads from {args.payloads} ...")
    packets = load_payloads(args.payloads)
    labels = [extract_label(p) for p in packets]
    print(f"Loaded {len(packets)} payloads, {len(set(labels))} distinct labels.")

    signatures = [line.strip() for line in open(args.signatures) if line.strip()]
    print(f"Signature database ({len(signatures)}): {signatures}")

    strat_packets, strat_labels = stratified_sample(packets, labels, args.per_class)
    print(f"Stratified sample (<= {args.per_class}/class): {len(strat_packets)} packets")

    timing_packets, _ = uniform_sample(packets, labels, args.n_timing)
    print(f"Uniform timing sample: {len(timing_packets)} packets")

    factories = {
        "KMP": KMPMultiSignature,
        "Rabin-Karp": RabinKarpMultiSignature,
        "Aho-Corasick": AhoCorasickSingle,
        "Bloom Filter": BloomSingle,
    }

    confusion_results = {}
    timing_results = {}
    for name, factory in factories.items():
        print(f"\n[{name}] confusion-matrix run over {len(strat_packets)} packets ...")
        cres = run_confusion_benchmark(name, factory, signatures, strat_packets, strat_labels)
        confusion_results[name] = cres
        print(f"  acc={cres['accuracy']:.4f} prec={cres['precision']:.4f} "
              f"rec={cres['recall']:.4f} f1={cres['f1']:.4f}")

        print(f"[{name}] timing run over {len(timing_packets)} packets ...")
        tres = run_timing_benchmark(name, factory, signatures, timing_packets)
        timing_results[name] = tres
        print(f"  build={tres['build_time_sec']*1000:.2f}ms "
              f"scan={tres['scan_total_time_sec']*1000:.2f}ms "
              f"throughput={tres['throughput_packets_per_sec']:.1f} pkt/s "
              f"peak_mem={tres['timing_peak_memory_bytes']} bytes")

    print("\nRunning Bloom filter size sweep (empirical vs theoretical FP rate) ...")
    sweep = bloom_size_sweep(signatures, packets, sizes=[400, 1600, 6400, 25600, 80000])
    for row in sweep:
        print(f"  bits={row['bits']:6d}  observed_fp={row['observed_fp_rate']:.5f}  "
              f"theoretical_fp={row['theoretical_fp_rate']:.5f}  "
              f"fp_windows={row['fp_windows']}/{row['negative_queries']}")

    os.makedirs("results", exist_ok=True)
    with open("results/legacy/results_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Algorithm", "Accuracy", "Precision", "Recall", "F1",
                    "BuildTime(ms)", "BuildPeakMemory(bytes)",
                    "ScanTime(ms)", "AvgTime/Packet(us)",
                    "Throughput(pkt/s)", "ScanPeakMemory(bytes)",
                    "TP", "FP", "TN", "FN", "N_confusion", "N_timing"])
        for name in factories:
            c, t = confusion_results[name], timing_results[name]
            w.writerow([
                name, f"{c['accuracy']:.4f}", f"{c['precision']:.4f}",
                f"{c['recall']:.4f}", f"{c['f1']:.4f}",
                f"{t['build_time_sec']*1000:.3f}", t["build_peak_memory_bytes"],
                f"{t['scan_total_time_sec']*1000:.3f}",
                f"{t['avg_time_per_packet_us']:.3f}", f"{t['throughput_packets_per_sec']:.1f}",
                t["timing_peak_memory_bytes"],
                c["tp"], c["fp"], c["tn"], c["fn"],
                c["n_packets"], t["n_packets_timed"],
            ])

    write_bloom_sweep_csv(sweep)

    with open("results/legacy/summary.json", "w") as f:
        json.dump({
            "n_raw_payloads": len(packets),
            "n_stratified_sample": len(strat_packets),
            "per_class_cap": args.per_class,
            "n_timing_sample": len(timing_packets),
            "signatures": signatures,
            "confusion_results": confusion_results,
            "timing_results": timing_results,
            "bloom_fp_sweep": sweep,
        }, f, indent=2, default=str)

    print("\nWrote results/results_table.csv, results/bloom_fp_sweep.csv, results/summary.json")


if __name__ == "__main__":
    main()
