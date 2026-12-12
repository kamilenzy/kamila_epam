import json
import random
import statistics
import math
import sys
import time
import io

from pathlib import Path
from contextlib import redirect_stdout


BASE_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(BASE_DIR / "src"))

from retriever import Retriever
from cached_retriever import CachedRetriever

from metrics import recall_at_k
from metrics import reciprocal_rank_at_k


DATASET_PATH = (
    BASE_DIR / "datasets" / "evaluation_dataset.json"
)

RESULTS_DIR = BASE_DIR / "results"

TOP_K = 5
RUNS = 5
WORKLOAD_SIZE = 100
CACHE_SIZE = 128
SEED = 42

SCENARIOS = {
    "W0": 100,
    "W1": 80,
    "W2": 50,
    "W3": 20
}


def load_query_pool():

    with open(DATASET_PATH, encoding="utf-8") as file:
        dataset = json.load(file)

    pool = {}

    for item in dataset:

        question = item["question"]

        pool[question] = {
            "question": question,
            "question_id": item["question_id"],
            "answerable": item["answerable"],
            "relevant_chunk_ids": item["relevant_chunk_ids"],
            "variant": False
        }

    # Additional fixed query variants
    for item in dataset:

        question = (
            "According to SDU regulations, "
            + item["question"][0].lower()
            + item["question"][1:]
        )

        pool[question] = {
            "question": question,
            "question_id": item["question_id"] + "_variant",
            "answerable": item["answerable"],
            "relevant_chunk_ids": item["relevant_chunk_ids"],
            "variant": True
        }

    return list(pool.values())


def build_workload(pool, unique_count, seed):

    rng = random.Random(seed)

    unique_queries = rng.sample(pool, unique_count)

    repeated_count = WORKLOAD_SIZE - unique_count

    repeated_queries = rng.choices(
        unique_queries,
        k=repeated_count
    )

    workload = unique_queries + repeated_queries

    rng.shuffle(workload)

    assert len(workload) == WORKLOAD_SIZE

    assert len({
        item["question"] for item in workload
    }) == unique_count

    return workload


def percentile_95(values):

    ordered = sorted(values)

    index = math.ceil(0.95 * len(ordered)) - 1

    return ordered[index]


def execute_workload(retriever, workload):

    records = []

    # Suppress console output equally for both methods
    with redirect_stdout(io.StringIO()):

        for index, item in enumerate(workload, start=1):

            start = time.perf_counter_ns()

            chunks = retriever.retrieve(
                item["question"],
                top_k=TOP_K
            )

            elapsed_ms = (
                time.perf_counter_ns() - start
            ) / 1_000_000

            retrieved_ids = [
                chunk["chunk_id"]
                for chunk in chunks
            ]

            recall = None
            mrr = None

            if item["answerable"]:

                recall = recall_at_k(
                    retrieved_ids,
                    item["relevant_chunk_ids"],
                    TOP_K
                )

                mrr = reciprocal_rank_at_k(
                    retrieved_ids,
                    item["relevant_chunk_ids"],
                    TOP_K
                )

            records.append({
                "request_id": index,
                "question_id": item["question_id"],
                "question": item["question"],
                "variant": item["variant"],
                "answerable": item["answerable"],
                "retrieved_chunk_ids": retrieved_ids,
                "recall": recall,
                "mrr": mrr,
                "latency_ms": elapsed_ms
            })

    return records


def summarize_records(records):

    latencies = [
        item["latency_ms"] for item in records
    ]

    recall_values = [
        item["recall"] for item in records
        if item["recall"] is not None
    ]

    mrr_values = [
        item["mrr"] for item in records
        if item["mrr"] is not None
    ]

    return {
        "requests": len(records),
        "mean_latency_ms": statistics.mean(latencies),
        "median_latency_ms": statistics.median(latencies),
        "p95_latency_ms": percentile_95(latencies),
        "std_latency_ms": statistics.stdev(latencies),
        "throughput_requests_per_second": (
            len(records) / (sum(latencies) / 1000)
        ),
        "recall_at_5": statistics.mean(recall_values),
        "mrr_at_5": statistics.mean(mrr_values)
    }


def compare_records(baseline, advanced):

    mismatches = []

    for first, second in zip(baseline, advanced):

        assert first["question"] == second["question"]

        if (
            first["retrieved_chunk_ids"]
            != second["retrieved_chunk_ids"]
        ):

            mismatches.append(first["request_id"])

    return {
        "identical_rankings": len(mismatches) == 0,
        "mismatch_count": len(mismatches),
        "mismatched_requests": mismatches,
        "ranking_consistency": (
            1 - len(mismatches) / len(baseline)
        )
    }


def latency_reduction(baseline, advanced):

    return 100 * (baseline - advanced) / baseline


def summarize_runs(runs):

    result = {}

    for method in ["baseline", "advanced"]:

        result[method] = {}

        metric_names = runs[0][method]["metrics"].keys()

        for name in metric_names:

            values = [
                run[method]["metrics"][name]
                for run in runs
            ]

            result[method][name] = {
                "mean": statistics.mean(values),
                "std": statistics.stdev(values),
                "min": min(values),
                "max": max(values)
            }

    baseline_mean = result["baseline"][
        "mean_latency_ms"
    ]["mean"]

    advanced_mean = result["advanced"][
        "mean_latency_ms"
    ]["mean"]

    reductions = [
        run["latency_reduction_percent"]
        for run in runs
    ]

    result["relative_latency_reduction_percent"] = (
        latency_reduction(baseline_mean, advanced_mean)
    )

    result["per_run_reduction"] = {
        "mean": statistics.mean(reductions),
        "std": statistics.stdev(reductions),
        "min": min(reductions),
        "max": max(reductions)
    }

    result["speedup"] = baseline_mean / advanced_mean

    result["mean_cache_hit_rate"] = statistics.mean(
        run["cache_statistics"]["hit_rate"]
        for run in runs
    )

    result["ranking_consistency"] = statistics.mean(
        run["comparison"]["ranking_consistency"]
        for run in runs
    )

    result["all_rankings_identical"] = all(
        run["comparison"]["identical_rankings"]
        for run in runs
    )

    return result


def save_results(results):

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    output_path = RESULTS_DIR / "e6_cache_results.json"

    with open(output_path, "w", encoding="utf-8") as file:

        json.dump(
            results,
            file,
            indent=2,
            ensure_ascii=False
        )

    return output_path


def main():

    pool = load_query_pool()

    assert len(pool) >= 100

    print("=" * 60)
    print("E6: RETRIEVAL CACHING BENCHMARK")
    print("=" * 60)

    print("Query pool:", len(pool))
    print("Requests per workload:", WORKLOAD_SIZE)
    print("Runs per scenario:", RUNS)
    print("Cache capacity:", CACHE_SIZE)

    baseline = Retriever()

    advanced = CachedRetriever(
        cache_size=CACHE_SIZE
    )

    # Warm-up outside measurement
    with redirect_stdout(io.StringIO()):

        for retriever in [baseline, advanced]:

            for item in pool[:5]:

                retriever.retrieve(
                    item["question"],
                    top_k=TOP_K
                )

    advanced.clear_cache()

    results = {
        "experiment": "E6",
        "primary_scenario": "W2",
        "top_k": TOP_K,
        "runs_per_scenario": RUNS,
        "workload_size": WORKLOAD_SIZE,
        "cache_size": CACHE_SIZE,
        "query_pool_size": len(pool),
        "seed": SEED,
        "status": "in_progress",
        "scenarios": {}
    }

    for scenario_index, (
        scenario, unique_count
    ) in enumerate(SCENARIOS.items()):

        print("\n" + "=" * 60)
        print("SCENARIO:", scenario)
        print("Unique requests:", unique_count)
        print(
            "Repeated requests:",
            WORKLOAD_SIZE - unique_count
        )
        print("=" * 60)

        scenario_data = {
            "unique_requests": unique_count,
            "repeated_requests": (
                WORKLOAD_SIZE - unique_count
            ),
            "runs": []
        }

        results["scenarios"][scenario] = scenario_data

        for run_index in range(1, RUNS + 1):

            workload_seed = (
                SEED + scenario_index * 100 + run_index
            )

            workload = build_workload(
                pool,
                unique_count,
                workload_seed
            )

            advanced.clear_cache()

            # Alternate execution order to reduce order bias
            if run_index % 2 == 1:

                baseline_records = execute_workload(
                    baseline, workload
                )

                advanced_records = execute_workload(
                    advanced, workload
                )

                execution_order = "baseline_first"

            else:

                advanced_records = execute_workload(
                    advanced, workload
                )

                baseline_records = execute_workload(
                    baseline, workload
                )

                execution_order = "advanced_first"

            baseline_metrics = summarize_records(
                baseline_records
            )

            advanced_metrics = summarize_records(
                advanced_records
            )

            comparison = compare_records(
                baseline_records,
                advanced_records
            )

            cache_stats = advanced.get_cache_statistics()

            assert cache_stats["misses"] == unique_count

            assert cache_stats["hits"] == (
                WORKLOAD_SIZE - unique_count
            )

            reduction = latency_reduction(
                baseline_metrics["mean_latency_ms"],
                advanced_metrics["mean_latency_ms"]
            )

            run_data = {
                "run": run_index,
                "seed": workload_seed,
                "execution_order": execution_order,
                "baseline": {
                    "metrics": baseline_metrics,
                    "requests": baseline_records
                },
                "advanced": {
                    "metrics": advanced_metrics,
                    "requests": advanced_records
                },
                "cache_statistics": cache_stats,
                "comparison": comparison,
                "latency_reduction_percent": reduction
            }

            scenario_data["runs"].append(run_data)

            save_results(results)

            print(
                f"Run {run_index}/{RUNS} | "
                f"Baseline: "
                f"{baseline_metrics['mean_latency_ms']:.3f} ms | "
                f"Advanced: "
                f"{advanced_metrics['mean_latency_ms']:.3f} ms | "
                f"Reduction: {reduction:.2f}% | "
                f"Hit rate: {cache_stats['hit_rate']:.0%} | "
                f"Identical: {comparison['identical_rankings']}"
            )

        scenario_data["aggregate"] = summarize_runs(
            scenario_data["runs"]
        )

        save_results(results)

    results["status"] = "completed"

    output_path = save_results(results)

    print("\n" + "=" * 90)
    print("FINAL RESULTS")
    print("=" * 90)

    for scenario, data in results["scenarios"].items():

        agg = data["aggregate"]

        b = agg["baseline"]["mean_latency_ms"]["mean"]

        a = agg["advanced"]["mean_latency_ms"]["mean"]

        reduction = agg[
            "relative_latency_reduction_percent"
        ]

        print(
            f"{scenario} | "
            f"Baseline: {b:.3f} ms | "
            f"Advanced: {a:.3f} ms | "
            f"Reduction: {reduction:.2f}% | "
            f"Hit rate: {agg['mean_cache_hit_rate']:.0%} | "
            f"Ranking consistency: "
            f"{agg['ranking_consistency']:.0%}"
        )

    primary = results["scenarios"]["W2"]["aggregate"]

    print("\nPRIMARY WORKLOAD: W2")

    print(json.dumps(primary, indent=2))

    print("\nResults saved to:", output_path)


if __name__ == "__main__":
    main()