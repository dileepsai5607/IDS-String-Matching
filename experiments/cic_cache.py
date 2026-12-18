"""
experiments/cic_cache.py -- cache CICIDS2017 as compact arrays for the robustness
experiments (same parsing as run_cicids.py).

Writes processed/cic_labels.npy, processed/cic_X.npy (float32, non-finite -> 0),
processed/cic_packets.txt, processed/cic_feats.json, processed/cic_file.npy
Usage: python3 -m experiments.cic_cache
"""
import gc
import json

import numpy as np

from experiments.run_cicids import build_packets, load


def main():
    df = load()
    np.save("processed/cic_labels.npy", df["Label"].to_numpy(dtype=str))
    np.save("processed/cic_file.npy", df["day_file"].to_numpy(dtype=str))
    pk = build_packets(df)
    with open("processed/cic_packets.txt", "w", encoding="utf8") as f:
        f.write("\n".join(pk) + "\n")
    del pk
    gc.collect()
    feats = [c for c in df.columns if c not in ("Label", "day_file")]
    X = np.empty((len(df), len(feats)), dtype=np.float32)
    for j, c in enumerate(feats):
        col = df[c].to_numpy(dtype=np.float64, copy=True)
        col[~np.isfinite(col)] = 0.0
        X[:, j] = col
    np.save("processed/cic_X.npy", X)
    json.dump(feats, open("processed/cic_feats.json", "w"))
    print(len(df), X.shape)


if __name__ == "__main__":
    main()
