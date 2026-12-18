"""
experiments/signatures.py -- learn string signatures from traffic features.

For each registered attack category, candidate signatures are contiguous token
n-grams (n = 1..MAX_N) of its TRAINING pseudo-packets. A candidate is admissible
only if it occurs in at most FP_BUDGET of the TRAINING normal records. From the
admissible candidates a greedy set cover picks, one at a time, the n-gram that
covers the most not-yet-covered training records of the category (ties broken
by fewer tokens, i.e. more general signatures), until coverage reaches TARGET or
the next signature would add less than MIN_GAIN of the category.

No test record and no unregistered category is ever used. The label is not in
the pseudo-packet. Output: signatures/signatures_v2.txt (one signature per line,
leading/trailing space included so matches align to whole tokens) and
results/signature_mining.json.

Usage (from the repository root): python3 -m experiments.signatures
"""
from __future__ import annotations

import json
import os
import random
from collections import Counter, defaultdict

from experiments.data import (REGISTERED, build_pseudo_packets, load_raw, make_split,
                              split_summary)

MAX_N = 6
CAND_SAMPLE = 3000          # training records per category used to generate candidates
FP_BUDGET = 1e-4            # max fraction of training normal records a signature may hit
TARGET = 0.995
MIN_GAIN = 0.005
MAX_SIGS_PER_CLASS = 25
PAYLOAD_CACHE = "processed/kdd_payloads_v2.txt"


def ngrams(text: str):
    toks = text.split()
    out = set()
    for n in range(1, MAX_N + 1):
        for i in range(len(toks) - n + 1):
            out.add(" " + " ".join(toks[i:i + n]) + " ")
    return out


def load_or_build_packets(df):
    if os.path.exists(PAYLOAD_CACHE):
        with open(PAYLOAD_CACHE, encoding="utf8") as f:
            pk = [line.rstrip("\n") for line in f]
        if len(pk) == len(df):
            return pk
    pk = build_pseudo_packets(df)
    os.makedirs("processed", exist_ok=True)
    with open(PAYLOAD_CACHE, "w", encoding="utf8") as f:
        f.write("\n".join(pk) + "\n")
    return pk


def mine(packets, labels, train_idx):
    rng = random.Random(42)
    train_by = defaultdict(list)
    for i in train_idx:
        train_by[labels[i]].append(i)

    # 1. candidate generation per registered category
    cand_cover = {}
    for c in REGISTERED:
        ids = train_by[c][:]
        rng.shuffle(ids)
        ids = ids[:CAND_SAMPLE]
        cover = defaultdict(set)
        for j, i in enumerate(ids):
            for g in ngrams(packets[i]):
                cover[g].add(j)
        min_sup = 2 if len(ids) >= 4 else 1
        cand_cover[c] = ({g: s for g, s in cover.items() if len(s) >= min_sup}, len(ids))

    # 2. hits on TRAINING normal records for every candidate
    all_cands = set()
    for cov, _ in cand_cover.values():
        all_cands.update(cov)
    normal_ids = train_by["normal"]
    normal_hits = Counter()
    for i in normal_ids:
        for g in ngrams(packets[i]):
            if g in all_cands:
                normal_hits[g] += 1
    budget = FP_BUDGET * len(normal_ids)

    # 3. greedy set cover per category
    sigs, report = [], {}
    for c in REGISTERED:
        cov, n = cand_cover[c]
        adm = {g: s for g, s in cov.items() if normal_hits[g] <= budget}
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
        # coverage on ALL training records of the category (not just the sample)
        full = train_by[c]
        hit = sum(1 for i in full if any(s in packets[i] for s in chosen))
        report[c] = {"train_records": len(full), "signatures": len(chosen),
                     "train_coverage": hit / len(full) if full else 0.0,
                     "normal_hits_max": max((normal_hits[s] for s in chosen), default=0)}
        sigs += chosen
    # dedupe while keeping order
    seen, uniq = set(), []
    for s in sigs:
        if s not in seen:
            seen.add(s)
            uniq.append(s)
    return uniq, report, len(normal_ids)


def main():
    df = load_raw()
    labels = df["label"].tolist()
    packets = load_or_build_packets(df)
    split = make_split(labels)
    sigs, report, n_norm = mine(packets, labels, split["train"])
    os.makedirs("signatures", exist_ok=True)
    with open("signatures/signatures_v2.txt", "w", encoding="utf8") as f:
        for s in sigs:
            f.write(s.strip() + "\n")   # stored without padding; matchers add it back
    summary = split_summary(labels, split)
    out = {"n_signatures": len(sigs), "params": {"MAX_N": MAX_N, "CAND_SAMPLE": CAND_SAMPLE,
           "FP_BUDGET": FP_BUDGET, "TARGET": TARGET, "MIN_GAIN": MIN_GAIN,
           "MAX_SIGS_PER_CLASS": MAX_SIGS_PER_CLASS, "train_normal_records": n_norm},
           "split": summary, "per_category": report,
           "lengths_chars": sorted({len(s) for s in sigs})}
    os.makedirs("results", exist_ok=True)
    with open("results/signature_mining.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({k: out[k] for k in ("n_signatures", "split")}, indent=1))
    for c, r in report.items():
        print(f"  {c:16s} train={r['train_records']:7d} sigs={r['signatures']:2d} "
              f"cov={r['train_coverage']:.4f} max_normal_hits={r['normal_hits_max']}")
    for s in sigs[:15]:
        print("   ", repr(s))


if __name__ == "__main__":
    main()
