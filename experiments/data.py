"""
experiments/data.py -- data loading, label-free pseudo-packets, and the split.

Pseudo-packets (v2) are built ONLY from observable traffic features. The KDD
label is never written into the text, so string signatures must be learned
from traffic characteristics (see signatures.py).

Split (fixed seed 42, exact accounting; see split_summary()):
  * registered categories (12): per category, min(300, floor(n/2)) records go
    to the test set, the rest to training;
  * unregistered categories (10): ALL records go to the test set, so neither
    the signature miner nor any classifier ever sees them;
  * normal: 5,000 records to the test set, the rest to training.
  test + train = 494,021 exactly. A separate uniform sample of 20,000 records
  from the whole corpus is used ONLY for cost measurements (no learning).
"""
from __future__ import annotations

import random
from typing import Dict, List

import numpy as np
import pandas as pd

RAW_PATH = "KDD_Dataset/kddcup.data_10_percent/kddcup.data_10_percent"

COLUMN_NAMES = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins",
    "logged_in", "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label",
]
CATEGORICAL = ["protocol_type", "service", "flag"]
FEATURES = [c for c in COLUMN_NAMES if c != "label"]

REGISTERED = ["smurf", "neptune", "back", "satan", "ipsweep", "portsweep",
              "warezclient", "teardrop", "nmap", "guess_passwd",
              "buffer_overflow", "warezmaster"]
UNREGISTERED = ["pod", "land", "imap", "rootkit", "loadmodule", "ftp_write",
                "multihop", "phf", "perl", "spy"]

SPLIT_SEED = 42
TEST_PER_REGISTERED = 300
TEST_NORMAL = 5000
TIMING_N = 20000
TIMING_SEED = 7


def load_raw(path: str = RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, header=None, names=COLUMN_NAMES)
    df["label"] = df["label"].str.rstrip(".")
    return df


def _b(v) -> str:
    """Logarithmic bucket of a non-negative count: 0, 1, 2-3, 4-7, ... -> b0, b1, b2, b3, ..."""
    return f"b{int(v).bit_length()}"


def _r(v) -> str:
    return f"{float(v):.2f}"


def pseudo_packet(row) -> str:
    """Label-free textual serialization of one record (space-delimited tokens,
    padded with a leading and trailing space so signatures match whole tokens)."""
    toks = [
        row.protocol_type, row.service, row.flag,
        f"src={int(row.src_bytes)}", f"dst={int(row.dst_bytes)}",
        f"dur={_b(row.duration)}", f"land={int(row.land)}", f"frag={int(row.wrong_fragment)}",
        f"urg={int(row.urgent)}", f"hot={int(row.hot)}", f"fail={int(row.num_failed_logins)}",
        f"login={int(row.logged_in)}", f"comp={int(row.num_compromised)}",
        f"root={int(row.root_shell)}", f"su={int(row.su_attempted)}",
        f"files={int(row.num_file_creations)}", f"shells={int(row.num_shells)}",
        f"acc={int(row.num_access_files)}", f"guest={int(row.is_guest_login)}",
        f"cnt={_b(row.count)}", f"srv={_b(row.srv_count)}",
        f"serr={_r(row.serror_rate)}", f"rerr={_r(row.rerror_rate)}",
        f"same={_r(row.same_srv_rate)}", f"diff={_r(row.diff_srv_rate)}",
        f"dhc={_b(row.dst_host_count)}", f"dhs={_b(row.dst_host_srv_count)}",
    ]
    return " " + " ".join(str(t) for t in toks) + " "


def build_pseudo_packets(df: pd.DataFrame) -> List[str]:
    return [pseudo_packet(r) for r in df.itertuples(index=False)]


def make_split(labels: List[str]) -> Dict[str, List[int]]:
    rng = random.Random(SPLIT_SEED)
    by: Dict[str, List[int]] = {}
    for i, lab in enumerate(labels):
        by.setdefault(lab, []).append(i)
    test, train = [], []
    for lab in sorted(by):
        ids = by[lab][:]
        rng.shuffle(ids)
        if lab == "normal":
            k = TEST_NORMAL
        elif lab in REGISTERED:
            k = min(TEST_PER_REGISTERED, len(ids) // 2)
        elif lab in UNREGISTERED:
            k = len(ids)
        else:
            raise ValueError(lab)
        test += ids[:k]
        train += ids[k:]
    test.sort()
    train.sort()
    t_rng = random.Random(TIMING_SEED)
    allidx = list(range(len(labels)))
    t_rng.shuffle(allidx)
    timing = sorted(allidx[:TIMING_N])
    assert len(set(test) & set(train)) == 0 and len(test) + len(train) == len(labels)
    return {"train": train, "test": test, "timing": timing}


def split_summary(labels: List[str], split: Dict[str, List[int]]) -> Dict:
    lab = np.array(labels)
    out = {"total": len(labels), "train": len(split["train"]), "test": len(split["test"]),
           "timing_cost_only": len(split["timing"])}
    for name in ("train", "test"):
        l = lab[split[name]]
        out[f"{name}_normal"] = int((l == "normal").sum())
        out[f"{name}_registered"] = int(np.isin(l, REGISTERED).sum())
        out[f"{name}_unregistered"] = int(np.isin(l, UNREGISTERED).sum())
    return out
