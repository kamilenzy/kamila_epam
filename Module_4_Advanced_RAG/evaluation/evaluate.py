
import argparse
import contextlib
import io
import json
import sys
import time
from pathlib import Path
from statistics import mean
from datetime import datetime, timezone

from metrics import (
    recall_at_k,
    reciprocal_rank_at_k,
    summarize
)

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "src"))

DATASET_PATH = BASE_DIR / "datasets" / "evaluation_dataset.json"
RESULTS_DIR = BASE_DIR / "results"


def load_dataset(split):
    with open(DATASET_PATH, encoding="utf-8") as f:
        dataset = json.load(f)

    if split != "all":
        dataset = [
            q for q in dataset
            if q["split"] == split
        ]

    return dataset


def create_retriever(method):
    if method == "baseline":
        from retriever import Retriever
        return Retriever()

    if method == "hybrid":
        from advanced_retriever import AdvancedRetriever
        return AdvancedRetriever()

    if method == "reranked":
        from reranker import RerankedRetriever
        return RerankedRetriever()

    if method == "multi_query":
        from multi_query_retriever import MultiQueryRetriever
        return MultiQueryRetriever()

    if method == "weighted_reranked":
        from weighted_reranker import WeightedRerankedRetriever
        return WeightedRerankedRetriever()

    raise ValueError(f"Unknown method: {method}")


def evaluate_question(retriever, question, top_k):
    start = time.perf_counter()

    with contextlib.redirect_stdout(io.StringIO()):
        results = retriever.retrieve(
            question["question"],
            top_k=top_k
        )

    latency_ms = (time.perf_counter() - start) * 1000

    retrieved_ids = [
        item["chunk_id"] for item in results
    ]

    relevant_ids = question["relevant_chunk_ids"]

    recall = None
    rr = None

    if question["answerable"]:
        recall = recall_at_k(
            retrieved_ids, relevant_ids, top_k
        )

        rr = reciprocal_rank_at_k(
            retrieved_ids, relevant_ids, top_k
        )

    return {
        "question_id": question["question_id"],
        "question": question["question"],
        "category": question["category"],
        "difficulty": question["difficulty"],
        "split": question["split"],
        "answerable": question["answerable"],
        "expected_answer": question["expected_answer"],
        "relevant_chunk_ids": relevant_ids,
        "retrieved_chunk_ids": retrieved_ids,
        "retrieved_count": len(retrieved_ids),
        "recall": recall,
        "reciprocal_rank": rr,
        "latency_ms": latency_ms
    }


def calculate_metrics(records):
    answerable = [
        r for r in records if r["answerable"]
    ]

    unanswerable = [
        r for r in records if not r["answerable"]
    ]

    return {
        "total_questions": len(records),
        "answerable_questions": len(answerable),
        "unanswerable_questions": len(unanswerable),
        "recall": summarize([
            r["recall"] for r in answerable
        ]),
        "mrr": summarize([
            r["reciprocal_rank"] for r in answerable
        ]),
        "latency_ms": summarize([
            r["latency_ms"] for r in records
        ]),
        "zero_recall_questions": sum(
            r["recall"] == 0 for r in answerable
        ),
        "unanswerable_retrieval_count": sum(
            r["retrieved_count"] > 0
            for r in unanswerable
        )
    }


def calculate_category_metrics(records):
    categories = sorted({
        r["category"] for r in records
    })

    return {
        category: calculate_metrics([
            r for r in records
            if r["category"] == category
        ])
        for category in categories
    }


def print_summary(metrics, top_k):
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)

    print(
        f"Total questions: "
        f"{metrics['total_questions']}"
    )

    print(
        f"Answerable questions: "
        f"{metrics['answerable_questions']}"
    )

    if metrics["recall"] is not None:
        print(
            f"Recall@{top_k}: "
            f"{metrics['recall']['mean']:.4f}"
        )

    if metrics["mrr"] is not None:
        print(
            f"MRR@{top_k}: "
            f"{metrics['mrr']['mean']:.4f}"
        )

    print(
        f"Mean retrieval latency: "
        f"{metrics['latency_ms']['mean']:.2f} ms"
    )

    print(
        f"P95 retrieval latency: "
        f"{metrics['latency_ms']['p95']:.2f} ms"
    )

    print(
        f"Zero-recall questions: "
        f"{metrics['zero_recall_questions']}"
    )


def run_evaluation(method, split, top_k, runs):
    dataset = load_dataset(split)

    if not dataset:
        raise ValueError("Dataset is empty.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("SDU AI ACADEMIC ADVISOR")
    print("Automated Retrieval Evaluation")
    print("=" * 60)

    print(f"Method: {method}")
    print(f"Split: {split}")
    print(f"Top K: {top_k}")
    print(f"Questions: {len(dataset)}")
    print(f"Repeated runs: {runs}")

    print("\nInitializing retriever...")
    retriever = create_retriever(method)

    print("Warming up retriever...")

    with contextlib.redirect_stdout(io.StringIO()):
        retriever.retrieve(
            "What is the academic policy?",
            top_k=top_k
        )

    all_runs = []

    for run_number in range(1, runs + 1):
        print(f"\nRUN {run_number}/{runs}")

        records = []

        for index, question in enumerate(dataset, start=1):
            record = evaluate_question(
                retriever, question, top_k
            )

            records.append(record)

            recall = record["recall"]
            rr = record["reciprocal_rank"]

            recall_text = (
                f"{recall:.3f}"
                if recall is not None else "N/A"
            )

            rr_text = (
                f"{rr:.3f}"
                if rr is not None else "N/A"
            )

            print(
                f"[{index:02d}/{len(dataset)}] "
                f"{record['question_id']} | "
                f"Recall={recall_text} | "
                f"RR={rr_text} | "
                f"{record['latency_ms']:.1f} ms"
            )

        run_metrics = calculate_metrics(records)

        all_runs.append({
            "run_number": run_number,
            "metrics": run_metrics,
            "category_metrics": (
                calculate_category_metrics(records)
            ),
            "questions": records
        })

        print_summary(run_metrics, top_k)

    recall_values = [
        r["metrics"]["recall"]["mean"]
        for r in all_runs
        if r["metrics"]["recall"] is not None
    ]

    mrr_values = [
        r["metrics"]["mrr"]["mean"]
        for r in all_runs
        if r["metrics"]["mrr"] is not None
    ]

    latency_values = [
        q["latency_ms"]
        for run in all_runs
        for q in run["questions"]
    ]

    aggregate = {
        "recall": summarize(recall_values),
        "mrr": summarize(mrr_values),
        "latency_ms": summarize(latency_values)
    }

    output = {
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "method": method,
        "split": split,
        "top_k": top_k,
        "number_of_runs": runs,
        "dataset_size": len(dataset),
        "aggregate_metrics": aggregate,
        "runs": all_runs
    }

    output_path = (
        RESULTS_DIR /
        f"{method}_{split}_k{top_k}_results.json"
    )

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(
            output, f,
            ensure_ascii=False,
            indent=2
        )

    print("\n" + "=" * 60)
    print("FINAL AGGREGATED RESULTS")
    print("=" * 60)

    if aggregate["recall"] is not None:
        print(
            f"Mean Recall@{top_k}: "
            f"{aggregate['recall']['mean']:.4f}"
        )

        print(
            f"Recall std across runs: "
            f"{aggregate['recall']['std']:.6f}"
        )

    if aggregate["mrr"] is not None:
        print(
            f"Mean MRR@{top_k}: "
            f"{aggregate['mrr']['mean']:.4f}"
        )

        print(
            f"MRR std across runs: "
            f"{aggregate['mrr']['std']:.6f}"
        )

    print(
        f"Mean latency: "
        f"{aggregate['latency_ms']['mean']:.2f} ms"
    )

    print(
        f"P95 latency: "
        f"{aggregate['latency_ms']['p95']:.2f} ms"
    )

    print(f"\nResults saved to:\n{output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Automated RAG retrieval evaluation"
    )

    parser.add_argument(
        "--method",
        choices=[ "baseline","hybrid","reranked","multi_query", "weighted_reranked"],
        default="baseline"
    )

    parser.add_argument(
        "--split",
        choices=["development", "test", "all"],
        default="development"
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5
    )

    parser.add_argument(
        "--runs",
        type=int,
        default=5
    )

    args = parser.parse_args()

    if args.top_k < 1 or args.runs < 1:
        parser.error(
            "--top-k and --runs must be positive."
        )

    run_evaluation(
        method=args.method,
        split=args.split,
        top_k=args.top_k,
        runs=args.runs
    )
