"""cbench/prep.py -- write inputs for the compiled benchmark (run from repo root):
KDD test/timing texts, learned + extended signature DBs (same as run_cost.py),
payload-length texts, and Python Aho-Corasick decisions for the agreement check."""
import os
import random

from experiments.data import load_raw, make_split
from experiments.run_cost import SCALE_N, extended_db
from experiments.run_detection import load_signatures
from experiments.signatures import load_or_build_packets
from matchers.aho_corasick import AhoCorasick

D = "cbench/data"
os.makedirs(D, exist_ok=True)
df = load_raw()
labels = df["label"].tolist()
packets = load_or_build_packets(df)
split = make_split(labels)
sigs = load_signatures()
w = lambda name, lines: open(f"{D}/{name}", "w", encoding="latin-1").write("\n".join(lines) + "\n")
w("test.txt", [packets[i] for i in split["test"]])
w("timing.txt", [packets[i] for i in split["timing"]])
w("sigs_35.txt", sigs)
ac = AhoCorasick(sigs)
w("py_test_decisions.txt", ["".join("1" if ac.search(packets[i]) else "0" for i in split["test"])])
for N in SCALE_N:
    w(f"sigs_{N}.txt", extended_db(sigs, packets, split["train"], labels, N))
# payload-length texts: 2,000 records of n random printable bytes (no line breaks)
rng = random.Random(5)
alphabet = [chr(c) for c in range(32, 127)]
for n in (256, 1500, 9000):
    w(f"payload_{n}.txt", ["".join(rng.choice(alphabet) for _ in range(n)) for _ in range(2000)])
print("mean pseudo-packet length", sum(len(packets[i]) for i in split["timing"]) / len(split["timing"]))
