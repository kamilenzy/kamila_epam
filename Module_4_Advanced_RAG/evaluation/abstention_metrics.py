def calculate_metrics(records):

    tp = fp = fn = tn = 0

    for record in records:

        actual = not record["answerable"]
        predicted = record["abstained"]

        if actual and predicted:
            tp += 1

        elif not actual and predicted:
            fp += 1

        elif actual and not predicted:
            fn += 1

        else:
            tn += 1

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    total = tp + fp + fn + tn

    accuracy = (tp + tn) / total if total else 0.0

    false_refusal_rate = (
        fp / (fp + tn) if fp + tn else 0.0
    )

    unsupported_answer_rate = (
        fn / (fn + tp) if fn + tp else 0.0
    )

    return {
        "total": total,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "false_refusal_rate": false_refusal_rate,
        "unsupported_answer_rate": unsupported_answer_rate
    }


def relative_improvement(baseline, advanced):

    if baseline == 0:
        return None

    return 100 * (advanced - baseline) / baseline


if __name__ == "__main__":

    records = [
        {"answerable": False, "abstained": True},
        {"answerable": False, "abstained": True},
        {"answerable": False, "abstained": False},
        {"answerable": True, "abstained": True},
        {"answerable": True, "abstained": False},
        {"answerable": True, "abstained": False}
    ]

    result = calculate_metrics(records)

    assert result["tp"] == 2
    assert result["fp"] == 1
    assert result["fn"] == 1
    assert result["tn"] == 2

    assert abs(result["f1"] - 2 / 3) < 1e-9
    assert abs(result["accuracy"] - 2 / 3) < 1e-9

    assert relative_improvement(0.5, 0.75) == 50.0
    assert relative_improvement(0, 0.75) is None

    print("All abstention metric tests passed.")
    print(result)