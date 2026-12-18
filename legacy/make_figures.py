"""
make_figures.py -- regenerates the two result figures of the paper from the
CSV files written by benchmark.py and bloom_sweep.py.

  figures/throughput.pdf      Fig. 2  scan throughput per matcher (dot plot, log x)
  figures/bloom_fp_sweep.pdf  Fig. 3  Bloom false-positive rate vs. bit-array size

Colours: first three slots of a validated categorical palette (CVD-checked);
identity is always carried redundantly by marker shape + legend.
"""
import csv
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK = "#2b2b2b"
MUTED = "#6b6b6b"
GRID = "#e6e6e3"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
})

# ---------------------------------------------------------------- Fig. 2
names, thr = [], []
with open("results/legacy/results_table.csv") as f:
    for row in csv.DictReader(f):
        names.append(row["Algorithm"].replace("-", "–"))
        thr.append(float(row["Throughput(pkt/s)"]))
order = sorted(range(len(thr)), key=lambda i: thr[i])
names = [names[i] for i in order]
thr = [thr[i] for i in order]

fig, ax = plt.subplots(figsize=(4.6, 1.55))
y = list(range(len(names)))
ax.hlines(y, 100, thr, color=GRID, linewidth=2, zorder=1)
ax.scatter(thr, y, s=34, color=BLUE, zorder=3)
for yi, v in zip(y, thr):
    ax.text(v * 1.18, yi, f"{v:,.0f}", va="center", ha="left", fontsize=7.5, color=INK)
ax.set_yticks(y)
ax.set_yticklabels(names)
ax.set_xscale("log")
ax.set_xlim(100, 2e5)
ax.set_xlabel("Throughput (records/s, log scale)")
ax.grid(axis="x", color=GRID, linewidth=0.6, which="major")
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
plt.tight_layout(pad=0.3)
plt.savefig("figures/legacy/throughput.pdf")
plt.savefig("figures/legacy/throughput.png", dpi=300)
plt.close(fig)

# ---------------------------------------------------------------- Fig. 3
series = {}
theory = {}
with open("results/legacy/bloom_fp_sweep.csv") as f:
    for row in csv.DictReader(f):
        M = int(row["BitArraySize"])
        series.setdefault(row["HashFn"], []).append((M, float(row["DistinctFPRate"])))
        theory[M] = float(row["TheoreticalFPRate"])

FLOOR = 3e-6
style = {
    "independent": ("k independent hashes", AQUA, "o"),
    "blake2b": ("double hashing, BLAKE2b", BLUE, "s"),
    "crc32": ("double hashing, CRC32", ORANGE, "^"),
}
fig, ax = plt.subplots(figsize=(4.6, 2.1))
Ms = sorted(theory)
tx = [m for m in Ms if theory[m] >= 1e-7]
ax.plot(tx, [theory[m] for m in tx], linestyle="--", color=MUTED, linewidth=1.2,
        label=r"theory $(1-e^{-kN/M})^k$", zorder=2)
for key in ("independent", "blake2b", "crc32"):
    label, color, marker = style[key]
    pts = sorted(series[key])
    nz = [(m, v) for m, v in pts if v > 0]
    z = [m for m, v in pts if v == 0]
    ax.plot([m for m, _ in nz], [v for _, v in nz], marker=marker, color=color,
            linewidth=1.6, markersize=5, label=label, zorder=3)
    ax.scatter(z, [FLOOR] * len(z), marker=marker, facecolors="white",
               edgecolors=color, s=26, linewidths=1.1, zorder=3)
ax.axhline(FLOOR * 1.9, color=GRID, linewidth=0.8, zorder=1)
ax.text(2000, FLOOR * 2.25, "hollow markers: no false positive observed", fontsize=6.5, color=MUTED)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_ylim(FLOOR / 2, 0.1)
ax.set_xlabel("Bit-array size $M$ (bits), $k=7$, $N=12$")
ax.set_ylabel("False-positive rate\n(distinct negative windows)")
ax.grid(color=GRID, linewidth=0.5, which="major")
ax.legend(fontsize=6.8, frameon=False, loc="upper right")
plt.tight_layout(pad=0.3)
plt.savefig("figures/legacy/bloom_fp_sweep.pdf")
plt.savefig("figures/legacy/bloom_fp_sweep.png", dpi=300)
plt.close(fig)

print("Wrote figures/throughput.pdf and figures/bloom_fp_sweep.pdf (+300-dpi PNGs)")
