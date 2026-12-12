
import math
from statistics import mean, stdev


def recall_at_k(retrieved_ids, relevant_ids, k=5):
    relevant = set(relevant_ids)

    if not relevant:
        return None

    retrieved = set(retrieved_ids[:k])

    return len(retrieved & relevant) / len(relevant)


def reciprocal_rank_at_k(retrieved_ids, relevant_ids, k=5):
    relevant = set(relevant_ids)

    if not relevant:
        return None

    for rank, chunk_id in enumerate(retrieved_ids[:k], start=1):
        if chunk_id in relevant:
            return 1.0 / rank

    return 0.0


def summarize(values):
    values = [v for v in values if v is not None]

    if not values:
        return None

    ordered = sorted(values)

    return {
        "count": len(values),
        "mean": mean(values),
        "std": stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
        "median": (
            ordered[len(ordered) // 2]
            if len(ordered) % 2
            else (
                ordered[len(ordered) // 2 - 1]
                + ordered[len(ordered) // 2]
            ) / 2
        ),
        "p95": ordered[math.ceil(0.95 * len(ordered)) - 1]
    }


def relative_improvement(baseline, improved):
    if baseline == 0:
        return None

    return (improved - baseline) / baseline * 100


if __name__ == "__main__":
    assert recall_at_k(["a", "b", "c"], ["a", "d"]) == 0.5
    assert recall_at_k(["a", "b"], ["a", "b"]) == 1.0
    assert recall_at_k(["a"], ["b"]) == 0.0

    assert reciprocal_rank_at_k(["a", "b"], ["a"]) == 1.0
    assert reciprocal_rank_at_k(["a", "b"], ["b"]) == 0.5
    assert reciprocal_rank_at_k(["a"], ["b"]) == 0.0

    assert recall_at_k(["a"], []) is None
    assert reciprocal_rank_at_k(["a"], []) is None

    assert math.isclose(
        relative_improvement(0.5, 0.65), 30.0
    )

    print("All 9 metric tests passed!")
