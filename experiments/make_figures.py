"""
experiments/make_figures.py -- figures for the label-free study.

  figures/scalability.pdf     throughput and structural memory vs. number of signatures
  figures/bloom_fp_sweep.pdf  Bloom false-positive rate vs. bit-array size, four hashing schemes

Colours: first four slots of a validated categorical palette; identity is also
carried by marker shape and legend.
Usage: python3 -m experiments.make_figures
"""
import csv
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID = "#2b2b2b", "#6b6b6b", "#e6e6e3"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})

MSTYLE = {"Aho-Corasick": (BLUE, "o"), "KMP": (ORANGE, "s"),
          "Rabin-Karp": (AQUA, "^"), "Bloom filter": (YELLOW, "D")}

# ---------------------------------------------------------------- scalability
data = defaultdict(list)
with open("results/scalability.csv") as f:
    for r in csv.DictReader(f):
        data[r["matcher"]].append((int(r["N"]), float(r["throughput_rps"]), int(r["struct_memory_B"])))
plt.rcParams.update({"font.size": 9.5})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.2, 2.1))
for name in ["Aho-Corasick", "KMP", "Rabin-Karp", "Bloom filter"]:
    pts = sorted(data[name])
    c, mk = MSTYLE[name]
    lab = name.replace("-", "–")
    a1.plot([p[0] for p in pts], [p[1] for p in pts], marker=mk, color=c, lw=1.6, ms=4, label=lab)
    a2.plot([p[0] for p in pts], [p[2] / 1024 for p in pts], marker=mk, color=c, lw=1.6, ms=4, label=lab)
for ax, yl in ((a1, "Throughput (records/s)"), (a2, "Structural memory (KB)")):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Number of signatures $N$")
    ax.set_ylabel(yl)
    ax.grid(color=GRID, linewidth=0.5)
a2.legend(*a1.get_legend_handles_labels(), fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(-0.03, 1.06), labelspacing=0.2, handlelength=1.5)
plt.tight_layout(pad=0.3, w_pad=1.5)
plt.savefig("figures/scalability.pdf")
plt.savefig("figures/scalability.png", dpi=300)
plt.close(fig)

plt.rcParams.update({"font.size": 8})
# ---------------------------------------------------------------- Bloom sweep
series, theory = defaultdict(list), {}
with open("results/bloom_fp_sweep_v2.csv") as f:
    for r in csv.DictReader(f):
        M = int(r["BitArraySize"])
        series[r["HashFn"]].append((M, float(r["DistinctFPRate"])))
        theory[M] = float(r["TheoreticalFPRate"])
FLOOR = 3e-7
style = {"independent": ("$k$ independent hashes", AQUA, "o"),
         "enhanced": ("enhanced double hashing", YELLOW, "D"),
         "blake2b": ("double hashing, BLAKE2b", BLUE, "s"),
         "crc32": ("double hashing, CRC32", ORANGE, "^")}
fig, ax = plt.subplots(figsize=(4.0, 2.05))
Ms = sorted(theory)
tx = [m for m in Ms if theory[m] >= FLOOR * 3]
ax.plot(tx, [theory[m] for m in tx], ls="--", color=MUTED, lw=1.2, label=r"theory $(1-e^{-kN/M})^k$", zorder=2)
for key in ("independent", "enhanced", "blake2b", "crc32"):
    lab, c, mk = style[key]
    pts = sorted(series[key])
    z = [m for m, v in pts if v == 0]
    # draw nonzero points as separate runs so no line bridges a zero (unplottable) size
    runs, cur = [], []
    for m, v in pts:
        if v > 0:
            cur.append((m, v))
        elif cur:
            runs.append(cur); cur = []
    if cur:
        runs.append(cur)
    for j, run in enumerate(runs):
        ax.plot([m for m, _ in run], [v for _, v in run], marker=mk, color=c, lw=1.5, ms=4.5,
                label=lab if j == 0 else None, zorder=3)
    ax.scatter(z, [FLOOR] * len(z), marker=mk, facecolors="white", edgecolors=c, s=22, lw=1.0, zorder=3)
ax.axhline(FLOOR * 2.0, color=GRID, lw=0.8, zorder=1)
ax.scatter([], [], marker="o", facecolors="white", edgecolors=MUTED, s=18, lw=1.0, label="hollow: no false positive")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_ylim(FLOOR / 2, 0.6)
N = None
with open("results/bloom_fp_sweep_v2.csv") as f:
    N = next(csv.DictReader(f))["N"]
ax.set_xlabel(f"Bit-array size $M$ (bits), $k=7$, $N={N}$")
ax.set_ylabel("False-positive rate\n(distinct negative windows)")
ax.grid(color=GRID, lw=0.5)
ax.legend(fontsize=6.2, frameon=False, loc="upper right", handlelength=1.6, labelspacing=0.25)
plt.tight_layout(pad=0.3)
plt.savefig("figures/bloom_fp_sweep.pdf")
plt.savefig("figures/bloom_fp_sweep.png", dpi=300)
plt.close(fig)
print("wrote figures/scalability.pdf and figures/bloom_fp_sweep.pdf")

# ---------------------------------------------------------------- combined 3-panel figure
plt.rcParams.update({"font.size": 8.5})
fig, (b1, b2, b3) = plt.subplots(1, 3, figsize=(7.0, 2.05), gridspec_kw={"width_ratios": [1, 1, 1.15]})
for name in ["Aho-Corasick", "KMP", "Rabin-Karp", "Bloom filter"]:
    pts = sorted(data[name])
    c, mk = MSTYLE[name]
    lab = name.replace("-", "–")
    b1.plot([p[0] for p in pts], [p[1] for p in pts], marker=mk, color=c, lw=1.4, ms=3.5, label=lab)
    b2.plot([p[0] for p in pts], [p[2] / 1024 for p in pts], marker=mk, color=c, lw=1.4, ms=3.5, label=lab)
for ax, yl, t in ((b1, "Throughput (records/s)", "(a)"), (b2, "Structural memory (KB)", "(b)")):
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Signatures $N$"); ax.set_ylabel(yl)
    ax.grid(color=GRID, linewidth=0.5)
    ax.set_title(t, fontsize=8.5, loc="left")
b2.legend(fontsize=6.5, frameon=False, loc="upper left", bbox_to_anchor=(-0.03, 1.04), labelspacing=0.15, handlelength=1.4)
b3.plot(tx, [theory[m] for m in tx], ls="--", color=MUTED, lw=1.1, label=r"theory", zorder=2)
for key, short in (("independent", "independent"), ("enhanced", "enhanced d.h."), ("blake2b", "d.h. BLAKE2b"), ("crc32", "d.h. CRC32")):
    _, c, mk = style[key]
    pts = sorted(series[key])
    z = [m for m, v in pts if v == 0]
    runs, cur = [], []
    for m, v in pts:
        if v > 0:
            cur.append((m, v))
        elif cur:
            runs.append(cur); cur = []
    if cur:
        runs.append(cur)
    for j, run in enumerate(runs):
        b3.plot([m for m, _ in run], [v for _, v in run], marker=mk, color=c, lw=1.3, ms=3.5,
                label=short if j == 0 else None, zorder=3)
    b3.scatter(z, [FLOOR] * len(z), marker=mk, facecolors="white", edgecolors=c, s=16, lw=0.9, zorder=3)
b3.scatter([], [], marker="o", facecolors="white", edgecolors=MUTED, s=14, lw=0.9, label="hollow: none")
b3.axhline(FLOOR * 2.0, color=GRID, lw=0.8, zorder=1)
b3.set_xscale("log"); b3.set_yscale("log"); b3.set_ylim(FLOOR / 2, 0.6)
b3.set_xlabel(f"Bloom bits $M$ ($k=7$, $N={N}$)"); b3.set_ylabel("False-positive rate")
b3.grid(color=GRID, lw=0.5); b3.set_title("(c)", fontsize=8.5, loc="left")
b3.legend(fontsize=6.2, frameon=False, loc="upper right", labelspacing=0.15, handlelength=1.4)
plt.tight_layout(pad=0.25, w_pad=0.8)
plt.savefig("figures/cost_bloom.pdf")
plt.savefig("figures/cost_bloom.png", dpi=300)
plt.close(fig)
print("wrote figures/cost_bloom.pdf")
