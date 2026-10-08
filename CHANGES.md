# Changes made to this project

## Robustness checks and compiled matchers
New scripts address the main threats to validity: `experiments/robust_cic.py` (deduplicated
test set, contiguous per-category hold-out, leave-one-family-out on CICIDS2017, using the cache
from `experiments/cic_cache.py`), `experiments/robust_tune.py` (validation-grid tuning on the
training data only, all three datasets), `experiments/robust_evasion.py` (padding evasion of
attack records). `cbench/` holds a C implementation of the four matchers with identical
decisions and a payload-length benchmark. `make_figures.py` also writes the combined
three-panel `figures/cost_bloom.pdf` used in the paper.

## CICIDS2017 replication (third dataset)
`experiments/run_cicids.py` applies the label-free protocol to the 2,830,743 CICIDS2017
MachineLearningCVE flows: 27-token flow pseudo-packets, signatures for 7 registered
categories (FP budget on 200,000 training benign flows), 7 withheld categories as unknown
attacks, MLP/RF/GBT and cascades over seeds 42-51. `experiments/run_cic_agreement.py`
checks that the four matchers agree on all 40,734 test flows. Data go in `CICIDS2017/`
(not committed). Figures were re-rendered with slightly shorter panels.

## NSL-KDD replication (second dataset)
`experiments/run_nslkdd.py` repeats the label-free detection study on NSL-KDD with its
official split: signatures (same parameters) and learners (same cap, seeds 42-51) are
trained on KDDTrain+ and evaluated on KDDTest+ and KDDTest-21; the 17 attack types found
only in KDDTest+ are reported as novel attacks, and the KDD Cup 99 signatures are also
applied unchanged (transfer). `experiments/run_nsl_agreement.py` checks that the four
matchers agree on all 22,544 KDDTest+ records. Data go in `NSL_KDD/` (not committed).

## Bug fix: matchers/bloom_filter.py
The original `BloomSignatureMatcher.match()` tested whether each KNOWN
SIGNATURE string was present in the bloom filter (`sig in self.bloom`),
which is always true since every signature was inserted at construction
time -- it was not actually a function of the input packet. It then fell
back to an exact Python substring check (`sig in text`), so the "Bloom
Filter" engine behaved as a plain exact multi-pattern scan and could never
exhibit the false positives that are Bloom filters' defining trade-off.

Fixed version: the filter is now queried about candidate substrings drawn
from the packet itself (sliding windows at each registered signature
length), which is how a Bloom filter is actually used as a pre-filter. This
also removes the mmh3/bitarray third-party dependencies (replaced with a
stdlib zlib.crc32-based double-hashing scheme), since pip installs could
not reach PyPI in the sandbox this fix was developed in -- verify these
still aren't needed on your machine, or reinstall them if you prefer.

## New: benchmark.py
Runs all four algorithms independently (not just the cascaded pipeline in
main.py/ids_core.py) over the real 494,021-record dataset, using:
- a class-balanced sample (up to 300 records/class) for fair accuracy/
  precision/recall/F1 across all 23 traffic classes, and
- an independent uniform 20,000-packet sample (natural class distribution)
  for timing/throughput/memory.
It also sweeps the Bloom filter's bit-array size to measure the empirical
false-positive rate against the classical theoretical bound.
Run with: `python3 benchmark.py --per-class 300 --n-timing 20000`

## New: make_figures.py
Generates figures/throughput.pdf and figures/bloom_fp_sweep.pdf from
results/results_table.csv and results/bloom_fp_sweep.csv.

## results/
Contains the actual output of the benchmark run used in the paper:
results_table.csv, bloom_fp_sweep.csv, summary.json.

Note: KDD_Dataset/ and processed/kdd_payloads.txt are not included here
(you already have them) -- benchmark.py reads processed/kdd_payloads.txt
by default; regenerate it with preprocess_kdd.py if needed.

## Update (2026-09-25)
- Regenerated `figures/throughput.pdf` from the final `results/results_table.csv` — the
  previously-shipped figure had been rendered from an earlier benchmark run and no longer
  matched the numbers in `results_table.csv` (a real figure/table inconsistency, now fixed).
- Relabeled the Bloom filter false-positive-rate axes/legend in `make_figures.py` to use
  `M` (bit-array size) and `N` (signature count) instead of the overloaded `m`/`n`, matching
  the notation table added to the paper.

## Update (2026-09-25, part 2): Hybrid soft-computing extension
- Added `ml_baseline.py`: trains a feed-forward ANN (MLPClassifier, 64/32 units)
  on the raw 41 KDD Cup 99 features, reconstructing the *exact* class-balanced
  test set and 20k timing set used in benchmark.py (same seeds, same indices)
  so results are directly comparable to Table 3/results_table.csv, with no
  train/test leakage (both evaluation samples excluded from the ~470k-row
  training pool).
- Result: the ANN recovers 252 of the 340 records classical exact matching
  structurally cannot detect (attack categories outside the 12-signature
  database) -- 74.12% recall on those categories, vs. 0% for KMP/RK/AC/Bloom
  -- at a small cost to known-signature recall (94.95% vs. 100%). Saved to
  `results/ml_baseline.json`. This motivated adding a "Hybrid Soft-Computing
  Extension" section to the paper (Table 4), addressing SoCTA's expectation
  that Network Security submissions engage a soft-computing technique.

## Update (2026-09-26): corrections found during the final research rewrite
- **Bloom false-positive rate denominator (bug fix).** `bloom_size_sweep()` previously
  divided false-positive windows by *filter-positive* windows. That ratio is the false
  discovery rate, not the false-positive rate, and it made the filter appear to exceed
  the theoretical bound by ~3 orders of magnitude at 400 bits. The sweep now divides by
  negative queries, and additionally reports rates over *distinct* negative windows
  (the quantity the classical formula predicts). Re-run with `python3 bloom_sweep.py`
  (sweep only; Table 3 timings are not re-measured).
- **Hash independence.** `BloomFilter` gained `hash_fn=` with `"crc32"` (default, used for
  all timing/accuracy results), `"blake2b"` (double hashing over two independent halves)
  and `"independent"` (k independent indexes). Finding: only independent hashing tracks
  (1-e^{-kN/M})^k; double hashing exceeds it at small M, and CRC32 double hashing is worse
  because CRC32 is affine over GF(2): crc32("1:"+x) XOR crc32("2:"+x) is constant for all
  x of equal length, so the two "independent" hashes are coupled. All schemes show zero
  false positives from 6,400 bits upward, incl. the 80,000-bit configuration in Table 3.
- **Hybrid cascade evaluated, not just proposed.** `ml_baseline.py` now scores the cascade
  (exact match first, ANN fallback) on the identical 3,374-record test set:
  accuracy 0.9739, precision 1.000, recall 0.9714, F1 0.9855, FN 88; ANN invoked on
  640/3,374 records. Label alignment between the raw CSV and the pseudo-packets is
  asserted for every test record.
- `make_figures.py` redrawn: Fig. 2 as a single-hue dot plot, Fig. 3 as distinct-window FP
  rate for the three hashing schemes vs. theory (vector PDF + 300-dpi PNG).
- Note on the pseudo-packet design: the pseudo-packet embeds the KDD category token
  (`label=...`) and the signatures are category names, so the exact-matching stage is an
  idealized signature engine whose detection figures are fixed by database coverage. The
  ANN never sees this field. The paper states this explicitly (Sections 4.2 and 7).

## Update (2026-09-28): multi-seed MLP evaluation
- Added `ml_multiseed.py`: repeats the MLP and hybrid-cascade evaluation over five MLP
  training seeds (42-46) with the data split, preprocessing and stage-1 matching held
  fixed. Results in `results/ml_multiseed.csv/.json` (per seed + mean/sd):
  cascade accuracy 0.9770 +- 0.0034, F1 0.9872 +- 0.0019, unregistered recall
  0.7729 +- 0.0345, false positives 0.4 +- 0.5 (of 300 benign), FN 77.2 +- 11.7.
- Correction: the single seed-42 run had zero false positives, but seeds 44 and 46 each
  produced one. The paper no longer claims "without a single false positive".
- Wilson 95% interval for the seed-42 unregistered recall (252/340): [0.692, 0.785].

## Update (2026-09-29): label-free protocol (addresses the main review concern)
- **Label leakage removed.** New `experiments/` pipeline builds pseudo-packets only from observable
  traffic features (`experiments/data.py`); the KDD label is never written into the text.
- **Signatures learned from traffic** (`experiments/signatures.py`): token n-grams from training
  records only, each allowed to hit at most 0.01% of training normal records, selected by greedy set
  cover -> 35 signatures for 12 registered categories.
- **Clean split with exact accounting:** test 7,906 (5,000 normal, 2,566 registered, 340 unregistered)
  + train 486,115 = 494,021. Unregistered categories never appear in training. (The v1 paper called its
  two samples "disjoint"; they actually shared 139 records, which is why v1 trained on 470,786.)
- **Detection** (`run_detection.py`): exact matching, MLP, random forest, gradient-boosted trees and
  the three cascades; 10 seeds; 95% CIs; Wilcoxon signed-rank tests; per-category recall.
- **Cost** (`run_cost.py`): all-matches mode for all four matchers (no early exit), agreement check,
  scalability from 12 to 10,000 signatures.
- **Aho-Corasick construction fixed:** the old implementation rescanned every trie edge for every
  state (quadratic); now linear, which makes 10,000-signature databases feasible.
- **Bloom sweep** (`run_bloom.py`): adds enhanced double hashing (Dillinger & Manolios 2004).
- Previous scripts and results moved to `legacy/`, `results/legacy/`, `figures/legacy/`.
