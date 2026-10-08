"""
experiments/run_nsl_agreement.py -- the four matchers on NSL-KDD.

Checks that KMP, Rabin-Karp, Aho-Corasick and the Bloom matcher (all-matches
mode, as in run_cost.py) make identical decisions on all 22,544 KDDTest+
records with the 66 signatures learned from KDDTrain+, and records throughput.
Output: results/nsl_agreement.json
Usage: python3 -m experiments.run_nsl_agreement
"""
import json
import time

from experiments.data import build_pseudo_packets
from experiments.run_cost import MATCHERS
from experiments.run_nslkdd import TEST, load


def main():
    te = load(TEST)
    texts = build_pseudo_packets(te)
    sigs = [" " + s.strip() + " " for s in open("signatures/signatures_nsl.txt", encoding="utf8") if s.strip()]
    out, dec = {"n_signatures": len(sigs), "n_records": len(texts), "matchers": {}}, {}
    for name, cls in MATCHERS.items():
        m = cls(sigs)
        t0 = time.perf_counter()
        dec[name] = [m.detect(t) for t in texts]
        el = time.perf_counter() - t0
        out["matchers"][name] = {"throughput_rps": len(texts) / el, "detected": int(sum(dec[name]))}
        print(name, out["matchers"][name], flush=True)
    ref = dec["Aho-Corasick"]
    out["agreement"] = {k: sum(a == b for a, b in zip(v, ref)) for k, v in dec.items()}
    out["all_identical"] = all(v == len(ref) for v in out["agreement"].values())
    json.dump(out, open("results/nsl_agreement.json", "w"), indent=2)
    print(out["agreement"], out["all_identical"])


if __name__ == "__main__":
    main()
