"""experiments/open_set_figures.py -- Fig. 2 of the SmartCom paper (budget trade-off, mimicry attack)."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "serif", "font.size": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42, "lines.linewidth": 2})
main = json.load(open("results/open_set_main.json"))["summary"]
don = json.load(open("results/open_set_evasion_donor.json"))["summary"]
B = [0.001, 0.005, 0.01, 0.02]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(4.8, 2.1))
base = main["exact+gbt"]
a1.plot([100 * base["fpr"]["mean"]], [base["rec_unknown"]["mean"]], "o", ms=5, color=BLUE, label="Exact + GBT", zorder=3)
for v, col, mk, lab in (("routed", ORANGE, "^", "Routed three-stage"), ("3stage", AQUA, "s", "Three-stage")):
    xs = [100 * main[f"{v}:gbt+knn@{b}"]["fpr"]["mean"] for b in B]
    ys = [main[f"{v}:gbt+knn@{b}"]["rec_unknown"]["mean"] for b in B]
    a1.plot(xs, ys, "-", marker=mk, ms=4.5, color=col, label=lab, mec="white", mew=0.8)
for b, x, y in zip(B, [100 * main[f"3stage:gbt+knn@{b}"]["fpr"]["mean"] for b in B],
                   [main[f"3stage:gbt+knn@{b}"]["rec_unknown"]["mean"] for b in B]):
    a1.annotate(f"$\\beta$={100*b:g}%", (x, y), textcoords="offset points", xytext=(5, 1) if b == 0.001 else (4, -9), fontsize=6, color=MUTED)
a1.set_xlabel("FPR on benign test flows (%)")
a1.set_ylabel("Recall on unknown categories")
a1.set_title("(a) Novelty budget (GBT, kNN)", fontsize=7, loc="left")
a1.grid(color=GRID, lw=0.5)
a1.legend(fontsize=6, frameon=False, loc="upper left", bbox_to_anchor=(0.14, 1.0))
A = ["0.0", "0.25", "0.5", "0.75", "1.0"]
for d, col, mk, lab in (("exact+gbt", BLUE, "o", "Exact + GBT"), ("routed:gbt+knn@0.01", ORANGE, "^", "Routed three-stage"),
                        ("3stage:gbt+knn@0.01", AQUA, "s", "Three-stage")):
    m = [don[d][a]["recall"]["mean"] for a in A]
    c = [don[d][a]["recall"]["ci95"] for a in A]
    xs = [float(a) for a in A]
    a2.fill_between(xs, [u - e for u, e in zip(m, c)], [u + e for u, e in zip(m, c)], color=col, alpha=0.15, lw=0)
    a2.plot(xs, m, "-", marker=mk, ms=4.5, color=col, label=lab, mec="white", mew=0.8)
a2.set_xlabel(r"Mimicry strength $\alpha$")
a2.set_ylabel("Recall on all test attacks")
a2.set_ylim(0, 1.02)
a2.set_title("(b) Mimicry attack ($\\beta$=1%)", fontsize=7, loc="left")
a2.grid(color=GRID, lw=0.5)
a2.legend(fontsize=6, frameon=False, loc="lower left")
plt.tight_layout(w_pad=1.5)
plt.savefig("figures/open_set.pdf")
plt.savefig("figures/open_set.png", dpi=300)
print("ok")
