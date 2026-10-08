"""
experiments/run_cic_agreement.py -- the four matchers on CICIDS2017.

Checks that KMP, Rabin-Karp, Aho-Corasick and the Bloom matcher (all-matches
mode, as in run_cost.py) make identical decisions on the 40,734-flow
CICIDS2017 test set with the signatures learned by run_cicids.py, and records
throughput. Output: results/cic_agreement.json
Usage: python3 -m experiments.run_cic_agreement
"""
import json
import time

from experiments.run_cicids import build_packets, load, make_split
from experiments.run_cost import MATCHERS


def main():
    df = load()
    _, test = make_split(df["Label"].tolist())
    texts = build_packets(df.iloc[test])
    del df
    sigs = [" " + s.strip() + " " for s in open("signatures/signatures_cic.txt", encoding="utf8") if s.strip()]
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
    json.dump(out, open("results/cic_agreement.json", "w"), indent=2)
    print(out["agreement"], out["all_identical"])


if __name__ == "__main__":
    main()
