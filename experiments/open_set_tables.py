"""experiments/open_set_tables.py -- LaTeX tables for the SmartCom paper, generated from results/*.json."""
import json

M = json.load(open("results/open_set_main.json"))["summary"]
P = json.load(open("results/open_set_percat.json"))
L = json.load(open("results/open_set_lofo.json"))


def f(x, d=3):
    return f"{x:.{d}f}"


rows = [("Exact matching only", "exact"), ("kNN novelty only ($\\beta$=1\\%)", "nov:knn@0.01")]
for k, K in (("gbt", "GBT"), ("rf", "RF"), ("mlp", "MLP")):
    rows.append(None)
    rows += [(f"{K}", k), (f"Exact + {K} (baseline)", f"exact+{k}"), (f"Exact + {K}, signature features", f"sigfeat+{k}")]
    for nk, N in ((("iforest", "iForest"), ("ae", "AE"), ("knn", "kNN")) if k == "gbt" else (("knn", "kNN"),)):
        rows.append((f"Routed, {N}", f"routed:{k}+{nk}@0.01"))
    for nk, N in ((("iforest", "iForest"), ("ae", "AE"), ("knn", "kNN")) if k == "gbt" else (("knn", "kNN"),)):
        rows.append((f"Three-stage, {N}", f"3stage:{k}+{nk}@0.01"))
out = []
maxci = {"f1": 0, "rec_unknown": 0}
for r in rows:
    if r is None:
        out.append("\\hline")
        continue
    lab, d = r
    s = M[d]
    for k in maxci:
        maxci[k] = max(maxci[k], s[k]["ci95"])
    out.append(f"{lab} & {f(s['f1']['mean'])} & {f(100*s['fpr']['mean'],2)} & {f(s['rec_registered']['mean'])} & {f(s['rec_unknown']['mean'])} \\\\")
open("results/table_main.tex", "w").write("\n".join(out) + "\n")
print("max ci", maxci)

cats = P["unregistered"]
short = {"DoS slowloris": "DoS slowloris", "DoS Slowhttptest": "DoS Slowhttptest", "Bot": "Bot",
         "Web Attack XSS": "Web XSS", "Web Attack Sql Injection": "SQL injection", "Infiltration": "Infiltration",
         "Heartbleed": "Heartbleed"}
out = []
for c in cats:
    r = P["recall_mean"]
    out.append(f"{short[c]} & {P['n_test'][c]:,} & {f(r['exact'][c])} & {f(r['exact+gbt'][c])} & {f(r['knn'][c])} & {f(r['routed'][c])} & {f(r['3stage'][c])} \\\\".replace(",", "{,}"))
open("results/table_percat.tex", "w").write("\n".join(out) + "\n")

out = []
fpr = {d: [] for d in ("exact+gbt", "routed:gbt+knn@0.01", "3stage:gbt+knn@0.01", "3stage:gbt+knn@0.02")}
for fam, v in L.items():
    s = v["summary"]
    cells = []
    for d in fpr:
        cells.append(f(s[d]["rec_withheld"]["mean"]))
        fpr[d].append(s[d]["fpr"]["mean"])
    out.append(f"{fam} & {v['n_withheld']:,} & ".replace(",", "{,}") + " & ".join(cells) + " \\\\")
out.append("\\hline")
out.append("Mean FPR (\\%) & & " + " & ".join(f(100 * sum(x) / len(x), 2) for x in fpr.values()) + " \\\\")
open("results/table_lofo.tex", "w").write("\n".join(out) + "\n")
print(open("results/table_main.tex").read()); print(open("results/table_percat.tex").read()); print(open("results/table_lofo.tex").read())
