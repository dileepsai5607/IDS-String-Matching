"""cbench/run_bench.py -- time the compiled matchers (run from repo root after cbench/prep.py
and `gcc -O2 -o cbench/matchers cbench/matchers.c`). Output: results/cbench.json"""
import json
import subprocess

B = "cbench/matchers"
D = "cbench/data"


def run(algo, sigs, texts, rep=1):
    out = subprocess.run([B, algo, sigs, texts, "-", str(rep)], capture_output=True, text=True, check=True).stdout.split()
    return {"algo": out[0], "N": int(out[1]), "records": int(out[2]), "detected": int(out[3]),
            "seconds": float(out[4]), "rps": float(out[5]), "build_ms": float(out[6])}


res = {"learned_35": [], "scalability": [], "payload": []}
for a in ("kmp", "rk", "ac", "bloom"):
    res["learned_35"].append(run(a, f"{D}/sigs_35.txt", f"{D}/timing.txt", rep=3 if a == "ac" else 1))
    print(res["learned_35"][-1], flush=True)
for N in (12, 100, 1000, 10000):
    for a in ("kmp", "rk", "ac", "bloom"):
        texts = f"{D}/timing.txt"
        if N >= 1000 and a in ("kmp", "rk", "bloom"):
            # fewer records keep the run short; throughput is per record
            lines = open(texts, encoding="latin-1").read().split("\n")[:2000]
            open(f"{D}/timing_2000.txt", "w", encoding="latin-1").write("\n".join(lines) + "\n")
            texts = f"{D}/timing_2000.txt"
        res["scalability"].append(run(a, f"{D}/sigs_{N}.txt", texts))
        print(res["scalability"][-1], flush=True)
for n in (256, 1500, 9000):
    for N in (35, 1000):
        for a in ("kmp", "rk", "ac", "bloom"):
            res["payload"].append({"n": n, **run(a, f"{D}/sigs_{N}.txt", f"{D}/payload_{n}.txt")})
            print(res["payload"][-1], flush=True)
json.dump(res, open("results/cbench.json", "w"), indent=1)
