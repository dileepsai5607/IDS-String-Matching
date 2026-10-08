import pandas as pd
import sys

COLUMN_NAMES_42 = [
    "duration","protocol_type","service","flag","src_bytes","dst_bytes",
    "land","wrong_fragment","urgent","hot","num_failed_logins",
    "logged_in","num_compromised","root_shell","su_attempted","num_root",
    "num_file_creations","num_shells","num_access_files","num_outbound_cmds",
    "is_host_login","is_guest_login","count","srv_count","serror_rate",
    "srv_serror_rate","rerror_rate","srv_rerror_rate","same_srv_rate",
    "diff_srv_rate","srv_diff_host_rate","dst_host_count",
    "dst_host_srv_count","dst_host_same_srv_rate","dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate","dst_host_srv_diff_host_rate",
    "dst_host_serror_rate","dst_host_srv_serror_rate","dst_host_rerror_rate",
    "dst_host_srv_rerror_rate","label"
]

def preprocess_kdd_to_payloads(input_path, output_path):
    print("Loading file:", input_path)
    df = pd.read_csv(input_path, header=None)

    print("Columns detected:", df.shape[1])

    if len(df.columns) == 42:
        print("Detected 42-column KDD dataset → applying correct names.")
        df.columns = COLUMN_NAMES_42
    else:
        print("ERROR: CSV columns =", len(df.columns))
        sys.exit(1)

    payloads = []

    for _, row in df.iterrows():
        # Build realistic packet-like payload
        payload = (
            f"{row['protocol_type']} "
            f"{row['service']} "
            f"{row['flag']} "
            f"len={row['duration']} "
            f"bytes={row['src_bytes']}-{row['dst_bytes']} "
            f"login_failed={row['num_failed_logins']} "
            f"compromised={row['num_compromised']} "
            f"rerror={row['rerror_rate']} "
            f"user={row['is_guest_login']} "
            f"label={row['label']}"
        )

        payloads.append(payload)

    # Save processed payloads
    with open(output_path, "w") as f:
        for p in payloads:
            f.write(p + "\n")

    print(f"[✓] Saved processed payloads to {output_path}")

if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "KDD_Dataset/kddcup.data_10_percent/kddcup.data_10_percent"
    preprocess_kdd_to_payloads(path, "processed/kdd_payloads.txt")
