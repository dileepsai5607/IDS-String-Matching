# Towards Efficient and Open-Set Intrusion Detection

**Classical string matching, soft computing and benign-only novelty detection, evaluated on KDD Cup 99, NSL-KDD and CICIDS2017**

Code, learned signatures, raw results and figures for the paper *Towards Efficient and Open-Set Intrusion
Detection: Combining Classical String Matching, Soft Computing and Novelty Detection* (under review).

The study asks three questions:

1. Does theoretical complexity predict the real speed of Knuth–Morris–Pratt, Rabin–Karp, Aho–Corasick and a
   Bloom-filter matcher inside a signature-based IDS?
2. How many of the attacks that exact signature matching misses can a machine-learning classifier recover?
3. Can a third stage that learns **only from benign traffic** catch attack families that neither signatures
   nor the classifier have seen, without giving up a low false-alarm rate?

## Main findings

| Question | Result |
|---|---|
| Matcher speed | All four matchers make identical decisions. Aho–Corasick is the fastest in every test: above 50,000 records/s in Python with 10,000 signatures, 1.67 million records/s in C (about 2.3 Gbit/s on 1,500-byte texts). KMP and Rabin–Karp slow down in proportion to the number of signatures. |
| Bloom filter | The textbook false-positive formula holds only with independent hash functions; double hashing (especially with CRC32) exceeds it in small filters. |
| Two-stage cascade | Signatures first, classifier second beats every classifier alone in all ten seeds on every dataset: best F1 0.987 (KDD Cup 99), 0.825 (NSL-KDD), 0.895 (CICIDS2017). |
| Benign-only third stage | On seven CICIDS2017 categories never seen in training, a kNN novelty score with a 1% false-alarm budget raises recall from 0.724 to 0.781 at 0.40% false positives (confidence-routed) or to 0.799 at 1.34% (unrouted). With whole families withheld it roughly doubles recall on DoS. The unrouted version resists a feature-space mimicry attack that more than halves the cascade's recall. Port scans and botnet traffic remain hard. |

## Detector

```
flow record ──► Stage 1: signature matching on label-free flow text ──match──► ATTACK
                    │ no match
                    ▼
                Stage 2: classifier p(attack|x)  (MLP / RF / GBT) ──p > 0.5──► ATTACK
                    │ p ≤ 0.5
                    ▼  (routed variant: only if p ≥ 0.01)
                Stage 3: benign-only novelty score s(x)  (kNN / autoencoder / isolation forest)
                         threshold = (1-β) quantile on held-out benign flows ──s > τβ──► ATTACK
                    │
                    ▼
                  BENIGN
```

## Repository layout

| Path | Contents |
|---|---|
| `matchers/` | KMP, Rabin–Karp, Aho–Corasick and windowed Bloom-filter matchers (Python). |
| `cbench/` | C versions of the four matchers and their benchmark. |
| `experiments/` | All experiments: signature learning, detection, robustness, the third stage, statistics, tables and figures. |
| `signatures/` | The learned signatures used in the paper (`signatures_v2.txt` KDD Cup 99: 35, `signatures_nsl.txt`: 66, `signatures_cic.txt`: 43). |
| `results/` | Every result file reported in the paper (JSON/CSV). `results/archive_previous_env/` keeps the earlier run made with an older scikit-learn; see *Environment*. |
| `figures/` | Paper figures (`cost_bloom.pdf`, `open_set.pdf`, TikZ source of the architecture diagram) and earlier single-panel figures. |
| `ids/`, `main.py`, `utils/` | A small demo IDS and helpers from the original course project. |
| `legacy/` | The first version of the study, kept for transparency (its pseudo-packets contained the label; replaced by the label-free protocol). |

## Data (not included)

Download the datasets yourself and place them as follows (the paths are git-ignored):

| Dataset | Source | Expected path |
|---|---|---|
| KDD Cup 99 (10% file, 494,021 records) | `kddcup.data_10_percent.gz` from the [UCI KDD Archive](https://kdd.ics.uci.edu/databases/kddcup99/kddcup99.html) | `KDD_Dataset/kddcup.data_10_percent/kddcup.data_10_percent` |
| NSL-KDD (`KDDTrain+.txt`, `KDDTest+.txt`, `KDDTest-21.txt`) | [UNB CIC NSL-KDD page](https://www.unb.ca/cic/datasets/nsl.html) | `NSL_KDD/` |
| CICIDS2017 (`MachineLearningCSV.zip`, 8 CSV files) | [UNB CIC IDS 2017 page](https://www.unb.ca/cic/datasets/ids-2017.html) | `CICIDS2017/*.pcap_ISCX.csv` |

## Reproducing the paper

Install the pinned versions (`pip install -r requirements.txt`) and run from the repository root with
`PYTHONHASHSEED=0` (ties in the greedy signature selection are broken by set iteration order; the released
signature files are the ones used in the paper).

| Step | Command | Paper |
|---|---|---|
| KDD Cup 99 pseudo-packets and signatures | `python -m experiments.signatures` | Sect. 4.3 |
| Matcher cost and scalability (Python) | `python -m experiments.run_cost` | Table 1, Fig. 2a–b |
| Bloom-filter false-positive sweep | `python -m experiments.run_bloom` | Fig. 2c |
| C matchers | `gcc -O2 -o cbench/matchers cbench/matchers.c && python -m cbench.prep && python cbench/run_bench.py` | Table 1 |
| Two-stage detection, KDD Cup 99 | `python -m experiments.run_detection` | Table 2 |
| Two-stage detection, NSL-KDD | `python -m experiments.run_nslkdd` | Table 2 |
| Two-stage detection, CICIDS2017 | `python -m experiments.run_cicids` | Table 2 |
| Matcher agreement | `python -m experiments.run_nsl_agreement`, `python -m experiments.run_cic_agreement` | Sect. 5 |
| CICIDS2017 array cache (needed below) | `python -m experiments.cic_cache` | – |
| Duplicates removed / file-order split | `python -m experiments.robust_cic dedup block` | Table 3a |
| Tuned classifiers | `python -m experiments.robust_tune kdd` (also `nsl`, `cic`) | Table 3b |
| Padding attack | `python -m experiments.robust_evasion kdd` (also `nsl`, `cic`) | Table 3c |
| Third stage, unseen categories (10 seeds) | `python -m experiments.open_set main` | Table 4, Fig. 3a |
| Third stage, per category and routing statistics | `python -m experiments.open_set_percat` | Sect. 6.5 |
| Third stage, leave-one-family-out (5 seeds) | `python -m experiments.open_set lofo` | Table 5 |
| Mimicry attack | `python -m experiments.open_set_evasion donor` and `... median` | Fig. 3b |
| Wilcoxon tests, tables, figures | `python -m experiments.open_set_stats`, `open_set_tables`, `open_set_figures`, `make_figures` | – |

## Environment and reproducibility notes

* All detection results in `results/` were produced with Python 3.13 and scikit-learn 1.9.1. Re-running
  with older scikit-learn versions changes gradient-boosting and MLP results slightly (up to two F1 points on
  CICIDS2017); the earlier run is kept in `results/archive_previous_env/` for transparency.
* Matcher speeds (`cost_*`, `scalability.csv`, `cbench.json`) were measured once, single-threaded, on a Linux
  container with two Intel Xeon virtual CPUs and Python 3.11; absolute numbers depend on hardware.
* Seeds: 42–51 for the main experiments, 42–46 for leave-one-family-out.

## Limitations

Signatures describe flow features, not payload bytes. NSL-KDD shares KDD Cup 99's 1998 traffic, and CICIDS2017
is synthetic with known labelling errors. The third stage was evaluated on CICIDS2017 only, and the mimicry
attack assumes the attacker controls only its own (forward) direction.

See `CHANGES.md` for the history of the project.
