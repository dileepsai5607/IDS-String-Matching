from ids.ids_core import IDS
from utils.dataset_loader import load_packet_dataset
from utils.evaluation import compute_metrics

def extract_label(packet):
    lbl = packet.split()[-1].replace("label=", "")
    if lbl.endswith("."):  
        lbl = lbl[:-1]
    return 0 if lbl == "normal" else 1

if __name__ == "__main__":
    print("Loading signatures...")

    signatures = [line.strip() for line in open("signatures/signatures.txt")]

    ids = IDS(signatures)

    print("Loading KDD dataset payloads...")
    packets = load_packet_dataset("processed/kdd_payloads.txt")

    print("Extracting ground-truth labels...")
    true_labels = [extract_label(p) for p in packets]

    print("Running IDS...")
    results = ids.run(packets)

    pred_labels = [detected for (_, detected) in results]

    print("\n=== IDS Results ===")
    for i, (packet, detected) in enumerate(results):
        print(f"[{i}] Detected={detected} | Packet={packet[:80]}")

    print("\n=== Evaluation Metrics ===")
    metrics = compute_metrics(true_labels, pred_labels)

    for k, v in metrics.items():
        print(f"{k}: {v}")
