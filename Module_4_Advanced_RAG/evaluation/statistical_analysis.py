
import json
import random
import statistics
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"

BOOTSTRAP_ITERATIONS = 10000
RANDOM_SEED = 42


def load_questions(filename):
    path = RESULTS_DIR / filename

    with open(path, encoding="utf-8") as file:
        data = json.load(file)

    return {
        q["question_id"]: q
        for q in data["runs"][0]["questions"]
        if q["answerable"]
    }


def percentile(values, probability):
    values = sorted(values)

    position = (len(values) - 1) * probability

    lower = int(position)
    upper = min(lower + 1, len(values) - 1)

    fraction = position - lower

    return (
        values[lower] * (1 - fraction)
        + values[upper] * fraction
    )


def paired_bootstrap(baseline, advanced):
    rng = random.Random(RANDOM_SEED)

    differences = [
        a - b
        for b, a in zip(baseline, advanced)
    ]

    n = len(differences)

    samples = []
    relative_samples = []

    for _ in range(BOOTSTRAP_ITERATIONS):

        indices = [
            rng.randrange(n)
            for _ in range(n)
        ]

        baseline_mean = statistics.mean(
            baseline[i] for i in indices
        )

        advanced_mean = statistics.mean(
            advanced[i] for i in indices
        )

        difference = advanced_mean - baseline_mean

        samples.append(difference)

        if baseline_mean > 0:
            relative_samples.append(
                100 * difference / baseline_mean
            )

    baseline_mean = statistics.mean(baseline)
    advanced_mean = statistics.mean(advanced)

    lower = percentile(samples, 0.025)
    upper = percentile(samples, 0.975)

    return {
        "questions": n,
        "baseline_mean": baseline_mean,
        "advanced_mean": advanced_mean,
        "absolute_improvement": (
            advanced_mean - baseline_mean
        ),
        "relative_improvement_percent": (
            100 * (advanced_mean - baseline_mean)
            / baseline_mean
            if baseline_mean > 0 else None
        ),
        "absolute_improvement_ci95": [
            lower,
            upper
        ],
        "relative_improvement_ci95_percent": [
            percentile(relative_samples, 0.025),
            percentile(relative_samples, 0.975)
        ],
        "positive_improvement_supported": lower > 0,
        "improved_questions": sum(
            d > 0 for d in differences
        ),
        "unchanged_questions": sum(
            d == 0 for d in differences
        ),
        "degraded_questions": sum(
            d < 0 for d in differences
        )
    }


def analyze_split(split):

    baseline = load_questions(
        f"baseline_{split}_k5_results.json"
    )

    advanced = load_questions(
        f"weighted_reranked_{split}_k5_results.json"
    )

    if baseline.keys() != advanced.keys():
        raise ValueError("Question IDs do not match.")

    ids = sorted(baseline)

    results = {}

    for name, field in [
        ("Recall@5", "recall"),
        ("MRR@5", "reciprocal_rank")
    ]:

        baseline_values = [
            baseline[qid][field]
            for qid in ids
        ]

        advanced_values = [
            advanced[qid][field]
            for qid in ids
        ]

        results[name] = paired_bootstrap(
            baseline_values,
            advanced_values
        )

    return results


def main():

    results = {
        "method": "Paired percentile bootstrap",
        "iterations": BOOTSTRAP_ITERATIONS,
        "random_seed": RANDOM_SEED,
        "confidence_level": 0.95,
        "development": analyze_split("development"),
        "test": analyze_split("test")
    }

    print(json.dumps(results, indent=2))

    output_path = (
        RESULTS_DIR / "statistical_analysis.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(results, file, indent=2)

    print("\nResults saved to:", output_path)


if __name__ == "__main__":
    main()
