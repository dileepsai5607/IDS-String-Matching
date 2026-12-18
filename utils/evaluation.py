def compute_metrics(true_labels, pred_labels):
    tp = sum(1 for t, p in zip(true_labels, pred_labels) if t == 1 and p is True)
    fp = sum(1 for t, p in zip(true_labels, pred_labels) if t == 0 and p is True)
    tn = sum(1 for t, p in zip(true_labels, pred_labels) if t == 0 and p is False)
    fn = sum(1 for t, p in zip(true_labels, pred_labels) if t == 1 and p is False)

    accuracy = (tp + tn) / len(true_labels)
    precision = tp / (tp + fp + 1e-9)
    recall = tp / (tp + fn + 1e-9)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)

    return {
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }
