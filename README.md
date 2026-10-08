# 📌 Classical String Matching Meets Soft Computing

### *A Controlled Empirical Study of Hybrid Intrusion Detection on KDD Cup 99, NSL-KDD and CICIDS2017*

Code, learned signatures, raw results and figures for the paper of the same title (under review).
The study asks two questions:

1. Does theoretical complexity predict the real speed of KMP, Rabin–Karp, Aho–Corasick and a Bloom-filter matcher inside an IDS?
2. How many of the attacks that exact signature matching misses can a machine-learning classifier recover?

**Main findings.** All four matchers make identical decisions; Aho–Corasick is the fastest in every test
(above 50,000 records/s in Python and 1.67 million records/s in C), while KMP and Rabin–Karp slow down as
signatures are added. The textbook Bloom-filter false-positive formula holds only with independent hashes.
A two-stage cascade (exact matching, then MLP / random forest / gradient boosting) beats every classifier alone
in all ten seeds, reaching F1 0.987 (KDD Cup 99), 0.825 (NSL-KDD) and 0.913 (CICIDS2017), but completely new
attack families such as Bot and Infiltration are still mostly missed.

➡ Jump to **[Reproducing the Paper Results](#-reproducing-the-paper-results)**. The sections below first describe
the original course project this study grew out of.

---

## 📖 **Overview**

Intrusion Detection Systems (IDS) rely heavily on **pattern matching** to detect malicious activity inside network traffic. This project implements four classical string-matching algorithms:

* **Knuth–Morris–Pratt (KMP)**
* **Rabin–Karp (RK)**
* **Aho–Corasick (AC)**
* **Bloom Filter Matcher**

These algorithms are used to detect malicious *signatures* embedded inside network packet payloads.
The dataset used for evaluation is **KDD Cup 99**, a classic benchmark for intrusion detection research.

This project compares:

* Detection Accuracy
* True/False Positives
* Algorithm Throughput
* Algorithmic Complexity (Theory vs Reality)

---

# 🎯 **Project Goals**

### ✔ Implement multiple string-matching algorithms

### ✔ Preprocess KDD data into packet-like payloads

### ✔ Detect known attack signatures

### ✔ Measure performance

### ✔ Compare classical algorithms inside an IDS context

---

# 📂 **Dataset: KDD Cup 99**

The dataset contains **41 network features + attack labels**.

We convert each row into a simplified, textual “pseudo-packet”:

```
tcp http SF len=215 bytes=350-400 login_failed=0 compromised=0 rerror=0.0 user=0 label=normal
```

These payloads are fed into the matching engines.

---

# 🧪 **Signatures Used (KDD-Inspired Attack Patterns)**

> These are the original category-name signatures (`signatures/signatures.txt`), used by the `main.py` demo and the legacy study. The paper's signatures are learned from traffic features and listed in `signatures/signatures_v2.txt`.

These signatures correspond to **actual attacks present in the KDD dataset**.

Below is a clear explanation for your README.

---

## ⚠ **1. smurf**

A type of **DDoS attack** where attackers send ICMP echo requests to a broadcast address, causing many hosts to reply to the victim.

**KDD label:** `smurf`

---

## ⚠ **2. neptune**

A classic **TCP SYN flood attack** where many half-open TCP connections overwhelm the victim.

**KDD label:** `neptune`

---

## ⚠ **3. portsweep**

An attacker checks many ports on a host to find open services.

**KDD label:** `portsweep`

---

## ⚠ **4. ipsweep**

An attacker scans many IP addresses in a network to discover active machines.

**KDD label:** `ipsweep`

---

## ⚠ **5. nmap**

Nmap is a legitimate network scanning tool but commonly used to probe vulnerabilities.

**KDD label:** `nmap`

---

## ⚠ **6. back**

A classic attack exploiting **backdoor vulnerability** in web servers (especially Apache).

**KDD label:** `back`

---

## ⚠ **7. teardrop**

A **fragmentation-based denial-of-service attack** sending overlapping IP fragments which crash older OS kernels.

**KDD label:** `teardrop`

---

## ⚠ **8. satan**

Security Auditing Tool for Analyzing Networks (SATAN).
Used to scan systems for vulnerabilities.

**KDD label:** `satan`

---

## ⚠ **9. warezmaster**

An attacker tries to upload pirated software to an FTP server.

**KDD label:** `warezmaster`

---

## ⚠ **10. warezclient**

A client attempt to download illegal or unauthorized warez files via FTP.

**KDD label:** `warezclient`

---

## ⚠ **11. buffer_overflow**

A classic exploitation technique where attackers overwrite memory to gain root shell.

**KDD label:** `buffer_overflow`

---

## ⚠ **12. guess_passwd**

A brute-force attack trying multiple passwords to guess a valid login credential.

**KDD label:** `guess_passwd`

---

# 🧩 **Why These Signatures?**

These signatures are **directly taken from KDD attack labels**.
They appear inside:

* the `label` column,
* sometimes service names,
* or generated pseudo-packet fields.

Unlike raw web signatures (e.g., `/etc/passwd`), these **actually appear inside KDD rows**, making them perfect for an IDS using string matching.

---

# 🏗 **System Architecture**

```
             ┌──────────────────────────────┐
             │      KDD Dataset (CSV)       │
             └───────────┬──────────────────┘
                         │
                         ▼
       ┌─────────────────────────────────────────┐
       │  Preprocessing: Convert rows → Payloads │
       └───────────────────┬─────────────────────┘
                           │
                           ▼
           ┌────────────────────────────────┐
           │   String Matching Algorithms   │
           │  (KMP / RK / AC / Bloom Filter)│
           └─────────────────┬──────────────┘
                             │
                             ▼
               ┌────────────────────────┐
               │     IDS Detection      │
               └────────────┬───────────┘
                            │
                            ▼
               ┌────────────────────────┐
               │  Metrics & Evaluation  │
               └────────────────────────┘
```

---

# ⚙️ **How Preprocessing Works**

We convert KDD rows into compact textual packets:

```python
payload = (
    f"{row['protocol_type']} "
    f"{row['service']} "
    f"{row['flag']} "
    f"len={row['duration']} "
    f"bytes={row['src_bytes']}-{row['dst_bytes']} "
    f"login_failed={row['num_failed_logins']} "
    f"compromised={row['num_compromised']} "
    f"rerror={row['rerror_rate']} "
    f"user={row['is_guest_login']} "
    f"label={row['label']}"
)
```

These strings are scanned for attack patterns.

---

# 🧮 **Algorithms Used**

## 🔹 **1. Knuth–Morris–Pratt (KMP)**

* Linear-time pattern matching
* Precomputes longest-prefix tables
* Excellent for repeated scans

---

## 🔹 **2. Rabin–Karp**

* Uses rolling hash
* Faster for multiple patterns
* Collision-resistant when tuned

---

## 🔹 **3. Aho–Corasick**

* Best algorithm for IDS
* Builds a DFA from all signatures
* Detects ALL patterns in ONE pass

---

## 🔹 **4. Bloom Filter Matching**

* Space-efficient probabilistic structure
* No false negatives
* May produce false positives; here every filter hit is confirmed by an exact lookup, so false positives cost time but never raise false alarms
* Supports three hashing schemes (`hash_fn="crc32"`, `"blake2b"`, `"independent"`) to study how hashing affects the false-positive rate

---

# 🚀 **Running the Project**

### **0. Get the data**

Download the KDD Cup 99 **10% training partition** (`kddcup.data_10_percent`) from the
[UCI KDD archive](https://kdd.ics.uci.edu/databases/kddcup99/kddcup99.html) and place it at

```
KDD_Dataset/kddcup.data_10_percent/kddcup.data_10_percent
```

For the NSL-KDD replication, download `KDDTrain+.txt` and `KDDTest+.txt` from the
[UNB NSL-KDD page](https://www.unb.ca/cic/datasets/nsl.html) and place them in `NSL_KDD/`
(expected sizes: 125,973 and 22,544 lines).

For the CICIDS2017 replication, download `MachineLearningCSV.zip` from the
[UNB CIC-IDS2017 page](https://www.unb.ca/cic/datasets/ids-2017.html) and put its eight
`*.pcap_ISCX.csv` files in `CICIDS2017/` (2,830,743 flows in total).

The datasets and the generated `processed/` folder are not committed (see `.gitignore`).

### **1. Install dependencies and preprocess**

```
pip install -r requirements.txt
python preprocess_kdd.py          # writes processed/kdd_payloads.txt (494,021 pseudo-packets)
```

### **2. Run the demo IDS**

```
python main.py
```

Shows, for each packet, whether it was detected and by which matcher, e.g.

```
[43067] Detected=True | Packet=icmp eco_i SF len=0 bytes=8-0 ...
```

---

# 📊 **Reproducing the Paper Results**

These scripts produce every number, table and figure in the paper
*Classical String Matching Meets Soft Computing: A Controlled Empirical Study of Hybrid
Intrusion Detection* (under review). Run them from the repository root, in order:

| Step | Command | Output |
| ---- | ------- | ------ |
| Label-free pseudo-packets + signature learning | `python -m experiments.signatures` | `processed/kdd_payloads_v2.txt`, `signatures/signatures_v2.txt`, `results/signature_mining.json` |
| Detection: exact matching, MLP/RF/GBT, cascades, 10 seeds, Wilcoxon tests | `python -m experiments.run_detection` | `results/detection_runs.csv`, `results/detection_summary.json`, `results/per_category_recall.csv` |
| Matcher cost + scalability (12 → 10,000 signatures) | `python -m experiments.run_cost` | `results/cost_table.csv`, `results/scalability.csv`, `results/cost_summary.json` |
| Bloom-filter false-positive sweep (4 hashing schemes) | `python -m experiments.run_bloom` | `results/bloom_fp_sweep_v2.csv` |
| NSL-KDD replication (official split, 10 seeds, KDDTest+ and KDDTest-21, KDD 99 signature transfer) | `python -m experiments.run_nslkdd` | `signatures/signatures_nsl.txt`, `results/nsl_summary.json`, `results/nsl_detection_runs.csv`, `results/nsl_per_category_recall.csv` |
| NSL-KDD matcher agreement (all four matchers, 22,544 records) | `python -m experiments.run_nsl_agreement` | `results/nsl_agreement.json` |
| CICIDS2017 replication (7 registered / 7 withheld categories, 10 seeds) | `python -m experiments.run_cicids` | `signatures/signatures_cic.txt`, `results/cic_summary.json`, `results/cic_detection_runs.csv`, `results/cic_per_category_recall.csv` |
| CICIDS2017 matcher agreement (all four matchers, 40,734 flows) | `python -m experiments.run_cic_agreement` | `results/cic_agreement.json` |
| Robustness, CICIDS2017: deduplicated test, contiguous hold-out, leave-one-family-out (needs `python -m experiments.cic_cache` first) | `python -m experiments.robust_cic` | `results/robust_cic.json` |
| Robustness: tuned learners (validation grid on training data) | `python -m experiments.robust_tune kdd` (also `nsl`, `cic`) | `results/robust_tune_*.json` |
| Robustness: padding evasion of attack records (delta = 0, 1, 8, 64, 512 bytes) | `python -m experiments.robust_evasion kdd` (also `nsl`, `cic`) | `results/robust_evasion_*.json` |
| Compiled C matchers (agreement + throughput, incl. 1,500-byte texts) | `gcc -O2 -o cbench/matchers cbench/matchers.c && python -m cbench.prep && python cbench/run_bench.py` | `results/cbench.json` |
| Figures | `python -m experiments.make_figures` | `figures/cost_bloom.pdf` (paper Fig. 2), `figures/scalability.pdf`, `figures/bloom_fp_sweep.pdf` (+ 300-dpi PNGs) |

The committed files in `results/` are the exact outputs reported in the paper.

**Protocol (no label leakage).**

* Pseudo-packets are built only from observable traffic features; the KDD label is never written into the text.
* 35 string signatures for 12 registered attack categories are learned from training traffic only.
* The other 10 attack categories are withheld entirely from training and serve as unknown attacks.
* Split (fixed seed): test = 7,906 records (5,000 normal, 2,566 registered, 340 unregistered); train = 486,115 records; total 494,021.
* A separate uniform sample of 20,000 records is used only for cost measurements.

**Headline results (learned detectors: mean over 10 seeds).**

| Detector | F1 | FPR | Recall, registered | Recall, unregistered |
|---|---|---|---|---|
| Exact matching (any matcher) | 0.937 | 0.04% | 0.992 | 0.044 |
| MLP | 0.982 | 0.28% | 0.989 | 0.822 |
| Random forest | 0.956 | 0.04% | 0.997 | 0.305 |
| Exact + MLP cascade | 0.987 | 0.30% | 0.999 | 0.836 |

Unregistered recall is dominated by the `pod` category (264 of 340 records); see
`results/per_category_recall.csv` for the per-category breakdown.

| Matcher (35 signatures, all-matches mode) | Throughput (records/s) |
|---|---|
| KMP | 988 |
| Rabin-Karp | 615 |
| Aho-Corasick | 79,744 |
| Bloom filter | 176 |

**NSL-KDD replication (KDDTest+, mean over 10 seeds).** 66 signatures learned from KDDTrain+;
17 attack types (3,750 records) occur only in KDDTest+ and are novel to every detector.

| Detector | F1 | FPR | Recall, registered | Recall, novel | F1 on KDDTest-21 |
|---|---|---|---|---|---|
| Exact matching | 0.728 | 2.34% | 0.731 | 0.239 | 0.609 |
| GBT | 0.813 | 2.99% | 0.793 | 0.481 | 0.740 |
| Exact + GBT cascade | 0.825 | 3.06% | 0.815 | 0.491 | 0.757 |
| Exact, KDD 99 signatures unchanged | 0.713 | 2.41% | 0.696 | 0.261 | 0.597 |

Every cascade beats its learner in all 10 seeds on both test sets (Wilcoxon p = 0.002).

**CICIDS2017 replication (40,734 test flows, mean over 10 seeds).** 43 signatures for 7 registered
categories; 7 categories (13,981 flows) are withheld: slow-rate DoS and XSS/SQL-injection variants,
plus the new families Bot, Infiltration and Heartbleed.

| Detector | F1 | FPR | Recall, registered | Recall, unregistered |
|---|---|---|---|---|
| Exact matching | 0.479 | 0.21% | 0.849 | 0.058 |
| GBT | 0.910 | 0.16% | 0.999 | 0.757 |
| Exact + GBT cascade | 0.913 | 0.33% | 1.000 | 0.767 |

The GBT cascade detects 93% of slowloris, 85% of Slowhttptest and 98% of XSS flows but none of the
Bot, Infiltration or Heartbleed flows.

**Robustness checks (paper Table III).** Removing CICIDS2017 test flows with an exact training duplicate
(3,942 flows) or using a contiguous hold-out keeps every cascade ahead of its learner in 10/10 seeds;
tuned learners change the best cascade F1 by under one point; 64-byte padding drops exact-matching
registered recall to 0.42 / 0.60 / 0.62 while the cascades keep most attacks; leave-one-family-out
on CICIDS2017 detects 92% (web) to 0% (Bot) of a withheld family. The compiled C matchers agree with
the Python ones on every test record.

Signature files in `signatures/` are stored without the surrounding spaces; the loaders
(`load_signatures()` and friends) add a leading and trailing space so that matches align to whole tokens.

**Earlier version.** `legacy/` contains the first version of the study, in which the pseudo-packet
included the label field and the signatures were attack-category names. That design made the
exact-matching stage an idealized label lookup; it was replaced by the label-free pipeline above.
Its outputs are kept in `results/legacy/` and `figures/legacy/` for transparency
(run with e.g. `python -m legacy.benchmark`).

See `CHANGES.md` for the full history of fixes.

---

# 📈 **Evaluation Metrics**

The IDS evaluates:

| Metric                 | Meaning                            |
| ---------------------- | ---------------------------------- |
| **True Positive Rate** | Correct detection of attacks       |
| **False Positives**    | Benign packets incorrectly flagged |
| **Throughput**         | Packets processed per second       |
| **Latency**            | Time per match                     |
| **Memory Usage**       | Algorithm space cost               |

---

# ⚠️ **Scope and Limitations**

The pseudo-packets are serialized flow features, not packet payloads, so the learned signatures are
traffic-feature patterns rather than byte-level exploit signatures. Evasion by fragmentation or
obfuscation and adversarial manipulation of features are not evaluated. Results cover KDD Cup 99,
NSL-KDD (same 1998 capture) and CICIDS2017 (recent but synthetic, with documented labelling issues);
operational traffic is future work. The Python throughputs are meaningful relative to each other;
the compiled C matchers in `cbench/` give single-core absolute speeds, but neither is a tuned production engine.

The `main.py` demo still uses the original category-name signatures in `signatures/signatures.txt`,
which match the label field of the v1 pseudo-packets; it illustrates the matchers, not the paper's protocol.

---

# 📜 **Conclusion**

This project shows, under a leakage-free protocol, that:

* All four matchers make identical decisions but differ in cost by more than two orders of magnitude; Aho–Corasick stays above 50,000 records/s up to 10,000 signatures, while KMP and Rabin–Karp slow down in proportion to the signature count.
* The windowed Bloom filter's cost depends on the number of distinct signature lengths, not on the number of signatures.
* The classical Bloom false-positive bound holds only under independent hashing; enhanced double hashing narrows the gap, while plain and CRC32-based double hashing exceed it at small filter sizes.
* Hybrid cascades (exact matching first, learned fallback) improve F1 over every learner alone in all ten seeds. Which unknown attacks are caught depends strongly on the learner.
